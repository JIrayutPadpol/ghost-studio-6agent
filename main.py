import base64
import io
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException, Response
from PIL import Image

from config import (
    API_KEY,
    MAX_SIDE,
    JOBS_DIR,
    MAX_PARALLEL_JOBS,
    TEXT_API_MAX_CONCURRENT,
    USE_DYNAMIC_4K_FOR_MICROTEXT,
    MAX_TRIES_4K,
    EDIT_MODEL,
    IMAGE_SIZE,
    SPECIALIST_FAST_MODELS,
    PRO_VISION_MODELS,
    SHUTTING_DOWN,
)
from schemas import is_hard_pass
from core.genai_client import Meter
from core.image_ops import load_image_srgb
from core.storage import (
    read_meta,
    write_meta,
    register_active_job,
    get_active_job_id,
    unregister_active_job,
    shutdown_io,
)
from pipeline import run_6agent_pipeline

app = FastAPI(title="Ghost Studio 6-Agent Fashion Pipeline")
executor = ThreadPoolExecutor(max_workers=MAX_PARALLEL_JOBS)


def check_key(x_api_key: str):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")


def safe_id(job_id: str):
    if not job_id.isalnum() or len(job_id) > 32:
        raise HTTPException(status_code=400, detail="Invalid Job ID")


def run_job(job_id: str):
    if SHUTTING_DOWN.is_set():
        return
    jdir = JOBS_DIR / job_id
    meta = read_meta(job_id)
    if not meta:
        return

    meta["status"] = "running"
    meta["step"] = "preparing_image"
    meta["started"] = time.time()
    write_meta(job_id, meta)

    meter = Meter()
    attempts = []
    try:
        # แปลงสี sRGB + ย่อภาพในเธรดงานเบื้องหลัง (ไม่บล็อก POST /jobs ให้ GAS รอ)
        in_png = jdir / "input.png"
        raw_up = jdir / "upload.raw"
        if (not in_png.exists()) and raw_up.exists():
            img = load_image_srgb(raw_up.read_bytes())
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            img.save(in_png, format="PNG", compress_level=1)
            raw_up.unlink(missing_ok=True)

        raw_img = Image.open(in_png).convert("RGB")
        view_type = meta["view_type"]

        best_img, best_v, best_score, attempts = run_6agent_pipeline(
            raw_img, view_type, meter, jdir=jdir, job_id=job_id, meta=meta
        )

        if best_img is None:
            raise Exception("no image produced: " + "; ".join(a.get("error", "") for a in attempts))

        best_img.save(jdir / "result.png", format="PNG", compress_level=1)
        meta.update({
            "status": "done",
            "step": "completed",
            "passed_qa": bool(best_v and is_hard_pass(best_v)),
            "score": best_score if best_v else None,
            "problems": best_v.problems if best_v else "verify unavailable",
        })
    except Exception as e:
        err_msg = str(e)
        if SHUTTING_DOWN.is_set() or "server_shutting_down" in err_msg or "cannot schedule new futures after shutdown" in err_msg:
            print(f"⏸️ [job {job_id}] หยุดชั่วคราวตอนเซิร์ฟเวอร์รีโหลด -> คืนสถานะ queued")
            meta.update({"status": "queued", "step": "interrupted_requeue"})
            write_meta(job_id, meta)
            return
        print(f"[job {job_id}] failed:", e)
        meta.update({"status": "failed", "step": "error", "error": err_msg[:500]})

    meta["finished"] = time.time()
    meta["attempts"] = attempts
    meta["cost"] = meter.summary()
    write_meta(job_id, meta)
    unregister_active_job(meta)


@app.on_event("startup")
def requeue_unfinished():
    pending = []
    for d in JOBS_DIR.iterdir():
        if not d.is_dir():
            continue
        m = read_meta(d.name)
        if m and m.get("status") in ("queued", "running"):
            pending.append((m.get("created", 0), d.name, m))
    pending.sort(key=lambda x: x[0])
    print(
        f"🔁 [Startup 6-Agent] คิวค้าง {len(pending)} งาน | ParallelJobs={MAX_PARALLEL_JOBS} | MaxTextAPI={TEXT_API_MAX_CONCURRENT} | "
        f"Dynamic4K={USE_DYNAMIC_4K_FOR_MICROTEXT} (max={MAX_TRIES_4K}) | Edit={EDIT_MODEL} ({IMAGE_SIZE}) | "
        f"Fast={SPECIALIST_FAST_MODELS[0]} | Pro={PRO_VISION_MODELS[0]}"
    )
    for _, job_id, m in pending:
        m["status"] = "queued"
        write_meta(job_id, m)
        register_active_job(m.get("filename"), m.get("view_type"), job_id)
        executor.submit(run_job, job_id)


@app.on_event("shutdown")
def graceful_shutdown():
    SHUTTING_DOWN.set()
    executor.shutdown(wait=False, cancel_futures=True)
    shutdown_io()


@app.post("/jobs")
def create_job(
    file: UploadFile = File(...),
    view_type: str = Form("front"),
    x_api_key: str = Header(None),
):
    check_key(x_api_key)
    v_type = view_type.lower().strip()
    if v_type not in ["front", "back"]:
        v_type = "front"

    existing_id = get_active_job_id(file.filename, v_type)
    if existing_id:
        m = read_meta(existing_id)
        if m and m.get("status") in ("queued", "running"):
            print(f"♻️ พบงานซ้ำในคิว ({file.filename}) -> คืน Job ID เดิม: {m['job_id']}")
            return {"job_id": m["job_id"], "status": m["status"], "folder": f"Input_{v_type.capitalize()}"}

    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="empty image")

    job_id = uuid.uuid4().hex[:12]
    jdir = JOBS_DIR / job_id
    jdir.mkdir()
    (jdir / "upload.raw").write_bytes(raw_bytes)

    write_meta(job_id, {
        "job_id": job_id,
        "status": "queued",
        "view_type": v_type,
        "folder_source": f"Input_{v_type.capitalize()}",
        "filename": file.filename,
        "created": time.time(),
    })
    register_active_job(file.filename, v_type, job_id)

    print(f"📥 รับงานใหม่จากโฟลเดอร์ Input_{v_type.capitalize()}: {file.filename} -> Job ID: {job_id}")
    executor.submit(run_job, job_id)
    return {"job_id": job_id, "status": "queued", "folder": f"Input_{v_type.capitalize()}"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str, x_api_key: str = Header(None)):
    check_key(x_api_key)
    safe_id(job_id)
    meta = read_meta(job_id)
    if not meta:
        raise HTTPException(status_code=404, detail="job not found")
    return meta


@app.get("/jobs/{job_id}/result")
def get_result(job_id: str, x_api_key: str = Header(None)):
    check_key(x_api_key)
    safe_id(job_id)
    p = JOBS_DIR / job_id / "result.png"
    if not p.exists():
        raise HTTPException(status_code=409, detail="result not ready")
    return Response(content=p.read_bytes(), media_type="image/png")


@app.get("/stats")
def stats(x_api_key: str = Header(None)):
    check_key(x_api_key)
    metas = [read_meta(d.name) for d in JOBS_DIR.iterdir() if d.is_dir()]
    metas = [m for m in metas if m]
    done = [m for m in metas if m.get("status") == "done"]
    passed = [m for m in done if m.get("passed_qa")]
    cost = [m["cost"]["thb"] for m in done if m.get("cost")]
    return {
        "jobs": len(metas),
        "done": len(done),
        "failed": sum(1 for m in metas if m.get("status") == "failed"),
        "pass_rate": round(len(passed) / len(done), 3) if done else None,
        "avg_cost_thb": round(sum(cost) / len(cost), 2) if cost else None,
        "total_cost_thb": round(sum(cost), 2),
    }


@app.post("/prepare-image")
def prepare_image_sync(
    file: UploadFile = File(...),
    view_type: str = Form("front"),
    x_api_key: str = Header(None),
):
    check_key(x_api_key)
    try:
        img = load_image_srgb(file.file.read())
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

    meter = Meter()
    try:
        best_img, best_v, best_score, _ = run_6agent_pipeline(img, view_type.lower(), meter)
        if best_img is None:
            raise Exception("no image produced")
    except Exception as e:
        print("GenAI Error:", e)
        raise HTTPException(status_code=502, detail=f"image generation failed: {str(e)}")

    buf = io.BytesIO()
    best_img.save(buf, format="PNG", compress_level=1)
    return {
        "status": "success",
        "passed_qa": bool(best_v and is_hard_pass(best_v)),
        "score": best_score if best_v else None,
        "problems": best_v.problems if best_v else "",
        "final_image_base64": base64.b64encode(buf.getvalue()).decode(),
        "cost": meter.summary(),
    }