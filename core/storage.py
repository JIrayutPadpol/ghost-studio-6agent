import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

from config import JOBS_DIR, SAVE_DEBUG_IMAGES, SHUTTING_DOWN, META_LOCK, ACTIVE_JOBS_LOCK

io_executor = ThreadPoolExecutor(max_workers=2)
ACTIVE_JOBS = {}  # {(filename, view_type): job_id}


def meta_path(job_id: str) -> Path:
    return JOBS_DIR / job_id / "meta.json"


def read_meta(job_id: str):
    p = meta_path(job_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_meta(job_id: str, meta: dict):
    p = meta_path(job_id)
    tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
    data = json.dumps(meta, ensure_ascii=False, indent=2)
    with META_LOCK:
        tmp.write_text(data, encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                time.sleep(0.05)
        os.replace(tmp, p)


def save_debug_async(img: Image.Image, path: Path):
    """เซฟภาพ debug เป็น JPEG ในเธรดแยก เพื่อไม่ให้บล็อกสายงานหลัก"""
    if (not SAVE_DEBUG_IMAGES) or SHUTTING_DOWN.is_set():
        return
    snap = img.copy()

    def _write():
        try:
            snap.convert("RGB").save(path.with_suffix(".jpg"), format="JPEG", quality=88)
        except Exception:
            pass

    try:
        io_executor.submit(_write)
    except RuntimeError:
        pass


def register_active_job(filename: str, view_type: str, job_id: str):
    with ACTIVE_JOBS_LOCK:
        ACTIVE_JOBS[(filename, view_type)] = job_id


def get_active_job_id(filename: str, view_type: str):
    with ACTIVE_JOBS_LOCK:
        return ACTIVE_JOBS.get((filename, view_type))


def unregister_active_job(meta: dict):
    if not meta:
        return
    key = (meta.get("filename"), meta.get("view_type"))
    with ACTIVE_JOBS_LOCK:
        if ACTIVE_JOBS.get(key) == meta.get("job_id"):
            ACTIVE_JOBS.pop(key, None)


def shutdown_io():
    io_executor.shutdown(wait=False, cancel_futures=True)