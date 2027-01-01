import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

from config import (
    EDIT_MODEL,
    IMAGE_SIZE,
    MICROTEXT_IMAGE_SIZE,
    USE_DYNAMIC_4K_FOR_MICROTEXT,
    USE_BIREFNET_PRE,
    MAX_TRIES_2K,
    MAX_TRIES_4K,
    SHUTTING_DOWN,
)
from schemas import (
    normalize_garment_category,
    normalize_view_type,
    raw_total,
    calc_score,
    is_hard_pass,
    is_strap_duplication_failure,
    has_reported_wrinkles,
    format_qa_ticket,
)
from core.genai_client import Meter, pack_contents_fast
from core.image_ops import (
    orient_and_deskew,
    clean_bg_birefnet,
    make_detail_strip,
    make_inspection_board,
)
from core.telemetry import measure_garment_color_drift, measure_wrinkle_telemetry
from core.storage import write_meta, save_debug_async

from agents.orient import run_orient
from agents.agent1_pattern import run_agent1_pattern
from agents.agent2_textile import run_agent2_textile
from agents.agent3_logo import run_agent3_logo
from agents.agent4_assembler import run_agent4_assembler
from agents.agent5_photographer import (
    create_photographer_chat,
    build_fresh_shot_prompt,
    build_refine_prompt,
    shoot_agent5_turn,
)
from agents.agent6_qa import run_agent6_qa
from agents.agent7_ironer import run_agent7_ironer


def _is_flat_sleeve_fail(v, g_cat: str) -> bool:
    if v is None or g_cat != "sleeved_top":
        return False
    import re
    parts = []
    for fld in ("zone_collar_neck_tag", "zone_straps_symmetry"):
        val = (getattr(v, fld, "") or "").strip()
        if val and not val.lower().startswith("pass"):
            parts.append(val)
    probs = (getattr(v, "problems", "") or "").strip()
    if probs:
        parts.append(probs)
    if not parts:
        return False

    blob = " | ".join(parts).lower()
    for pat in (r"\bsplayed\b", r"\bflat[- ]lay\b", r"\b40[-–]45\b", r"\b40[-–]50\b"):
        for m in re.finditer(pat, blob):
            clause_prefix = re.split(r"[.;:!?\n]", blob[max(0, m.start() - 32):m.start()])[-1]
            if not re.search(r"\b(?:no|not|without|zero|never|free\s+of)\s+(?:\w+\s+){0,2}$", clause_prefix):
                return True
    return False

def run_6agent_pipeline(
    raw_img: Image.Image,
    view_type: str,
    meter: Meter,
    jdir: Path = None,
    job_id: str = None,
    meta: dict = None,
):
    def set_step(step_name: str):
        if meta is not None and job_id is not None:
            meta["step"] = step_name
            write_meta(job_id, meta)

    v_type = normalize_view_type(view_type)
    is_back = (v_type == "back")
    folder_name = f"Input_{v_type.capitalize()}"
    agent_tag = "TEAM_BACK_6AGENT" if is_back else "TEAM_FRONT_6AGENT"
    job_label = f"{job_id} | {meta.get('filename', '')}" if meta else (job_id or "sync")

    print(f"📁 [{agent_tag} | {job_label}] เริ่มสายงาน Fashion Tech-Pack 6-Agent + Agent #7 Ironer ({EDIT_MODEL} | Direct-From-Raw) จาก {folder_name}")

    # ================================================================
    # STEP 0: ตรวจองศาหมุน + แยกหมวด 3 ประเภท + เช็กเทียบหน้า/หลังกับชื่อโฟลเดอร์
    # ================================================================
    t0 = time.time()
    set_step(f"{agent_tag}_step0_orienting")
    orient = run_orient(raw_img, meter)
    g_cat = normalize_garment_category(getattr(orient, "garment_category", "sleeveless_top"))
    detected_view = (getattr(orient, "detected_view", "uncertain") or "uncertain").lower().strip()
    view_conf = (getattr(orient, "view_confidence", "low") or "low").lower().strip()
    view_clue = (getattr(orient, "view_clue", "") or "").strip()

    upright_img = orient_and_deskew(raw_img, orient.coarse_rotation_clockwise, orient.fine_tilt_degrees)
    t_orient = time.time() - t0

    if orient.coarse_rotation_clockwise % 360 != 0 or abs(orient.fine_tilt_degrees) >= 0.5:
        print(f"🔄 [{job_label}] หมุนภาพตั้งตรงอัตโนมัติ: หมุน {orient.coarse_rotation_clockwise}° | ดัดเอียง {orient.fine_tilt_degrees}°")

    # ยึดโฟลเดอร์เป็นหลักเสมอ แต่แจ้งเตือนชัดเจนใน Log หาก AI เห็นว่าอาจวางรูปผิดโฟลเดอร์
    view_mismatch_warning = (detected_view in ("front", "back") and detected_view != v_type and view_conf in ("high", "medium"))
    if view_mismatch_warning:
        print(
            f"⚠️ [{job_label} | VIEW MISMATCH WARNING] ไฟล์อยู่ใน {folder_name} แต่ Step 0 เห็นว่าเป็นด้าน {detected_view.upper()} "
            f"(conf={view_conf}: {view_clue}) -> ยังยึดตาม {folder_name} เป็นหลัก (ถ้าวางผิดโฟลเดอร์ให้ย้ายรูปแล้วรันใหม่)"
        )

    if jdir:
        save_debug_async(upright_img, jdir / "input_oriented")

    src_img = clean_bg_birefnet(upright_img) if USE_BIREFNET_PRE else upright_img
    if USE_BIREFNET_PRE and jdir:
        save_debug_async(src_img, jdir / "input_clean_bg")

    detail_strip = make_detail_strip(src_img, target_panel_w=640)
    if jdir:
        save_debug_async(detail_strip, jdir / "input_detail_strip")

    # Pre-encode ภาพครั้งเดียว ใช้ร่วมกันทุกแผนก
    plan_img = src_img.copy()
    plan_img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    plan_part, detail_part_plan = pack_contents_fast([plan_img, detail_strip], jpeg_quality=95)
    raw_src_part, detail_part_raw = pack_contents_fast([src_img, detail_strip], jpeg_quality=98)

    # ================================================================
    # STAGE 1 (PARALLEL): แผนก 1 (Pattern) + แผนก 2 (Color/Textile) + แผนก 3 (Brand/Logo)
    # คุมโควต้าผ่าน TEXT_API_SEMAPHORE ไม่ให้ยิงชน 429
    # ================================================================
    t_dept = time.time()
    set_step(f"{agent_tag}_agents123_analyzing")
    with ThreadPoolExecutor(max_workers=3) as dept_pool:
        f_pattern = dept_pool.submit(run_agent1_pattern, plan_part, detail_part_plan, v_type, g_cat, meter)
        f_textile = dept_pool.submit(run_agent2_textile, plan_part, detail_part_plan, v_type, g_cat, meter)
        f_logo = dept_pool.submit(run_agent3_logo, plan_part, detail_part_plan, v_type, g_cat, meter)
        pattern = f_pattern.result()
        textile = f_textile.result()
        logo = f_logo.result()
    t_dept_sec = time.time() - t_dept

    # ================================================================
    # STAGE 2: แผนก 4 (Garment Tech-Pack Assembler — Text-Only ไม่เจนภาพซ้ำ!)
    # ================================================================
    t_asm = time.time()
    set_step(f"{agent_tag}_agent4_assembling")
    tech_pack = run_agent4_assembler(pattern, textile, logo, v_type, g_cat, meter)
    t_asm_sec = time.time() - t_asm

    use_4k = bool(USE_DYNAMIC_4K_FOR_MICROTEXT and logo.has_micro_text)
    target_img_size = MICROTEXT_IMAGE_SIZE if use_4k else IMAGE_SIZE
    max_attempts = MAX_TRIES_4K if use_4k else MAX_TRIES_2K

    print(
        f"🧵 [{job_label} | Tech-Pack Ready | {v_type.upper()} {g_cat.upper()} | {target_img_size} (max={max_attempts})] "
        f"orient={t_orient:.1f}s (ai_view={detected_view}/{view_conf}) | depts1-3={t_dept_sec:.1f}s | asm4={t_asm_sec:.1f}s\n"
        f"   ├─ แผนก 1 (Pattern) : {pattern.garment_type} | Asym={pattern.is_asymmetrical_cut} | Straps/Sleeves: {pattern.strap_or_sleeve_spec[:75]}\n"
        f"   ├─ แผนก 2 (Textile) : {textile.fabric_type} (White={textile.is_white_or_offwhite}) | {textile.base_color_spec[:75]}\n"
        f"   └─ แผนก 3 (Logo)    : HasLogo={logo.has_any_logo} | MicroText4K={logo.has_micro_text} | {logo.logo_entries[:80]}"
    )

    if meta is not None:
        meta.update({
            "garment_spec": tech_pack.garment_spec,
            "pattern_spec": pattern.model_dump(),
            "textile_spec": textile.model_dump(),
            "logo_inventory": logo.model_dump(),
            "is_asymmetrical_cut": pattern.is_asymmetrical_cut,
            "has_micro_text": logo.has_micro_text,
            "target_image_size": target_img_size,
            "garment_category": g_cat,
            "detected_view": detected_view,
            "view_confidence": view_conf,
            "view_mismatch_warning": view_mismatch_warning,
            "rotated_deg": orient.coarse_rotation_clockwise,
            "fine_tilt_deg": orient.fine_tilt_degrees,
            "folder_source": folder_name,
            "ai_team": agent_tag,
            "ai_pipeline": agent_tag,
        })

    # ================================================================
    # STAGE 3: ลูปถ่ายภาพ (Agent #5) <-> ตรวจงาน (Agent #6)
    # ยิงตรงจากภาพ Raw + แถบซูม Raw 640px เสมอ + ล็อกฝั่ง FRONT/BACK + ชี้พิกัดรอยยับเฉพาะจุด
    # ================================================================
    attempts = []
    best_img, best_v, best_score = None, None, -1.0
    best_wrinkle_info, best_color_info = None, None
    latest_v = None
    next_strategy = "RESET_FRESH"
    no_improve_streak = 0

    chat = create_photographer_chat(src_img, v_type, garment_category=g_cat, image_size=target_img_size)
    chat_has_context = False

    for n in range(1, max_attempts + 1):
        if SHUTTING_DOWN.is_set():
            raise RuntimeError("server_shutting_down")

        set_step(f"{agent_tag}_agent5_shooting_attempt_{n}")

        if n == 1 or next_strategy == "RESET_FRESH" or not chat_has_context:
            if n > 1:
                print(f"🔄 [{job_label} | Strategy: RESET_FRESH] ล้างห้องแชตถ่ายใหม่จากภาพ Raw ({v_type.upper()} | {target_img_size})")
                chat = create_photographer_chat(src_img, v_type, garment_category=g_cat, image_size=target_img_size)
                chat_has_context = False
            if latest_v is not None and not bool(getattr(latest_v, "view_side_match", True)):
                if is_back and g_cat == "sleeveless_top":
                    qa_fb = (
                        "CLEAN 3D BACK-VIEW RETRY DIRECTIVE: Sculpt a true 3D hollow ghost-mannequin REAR upper torso "
                        "(NEVER a flat 2D table cutout and NEVER protruding front bust cups!). "
                        "Erase 100% of any circular pressed-through front bra-pad impressions from IMAGE 1, pull the fabric drum-tight over a smooth convex 3D upper-back cylindrical shell, "
                        "curve both shoulder peaks smoothly over the shoulders in 3D at the exact same Y-height, and keep the bottom underband perfectly level with subtle 3D curvature."
                    )
                elif is_back:
                    qa_fb = (
                        f"CLEAN 3D BACK-VIEW RETRY DIRECTIVE: Render strictly the REAR / BACK view of this {g_cat} on a true 3D hollow ghost mannequin at 0° "
                        "(NEVER flip to front view, NEVER add front chest/bust cups or front fly contours, and NEVER output a flat 2D cutout)."
                    )
                else:
                    qa_fb = (
                        f"CLEAN 3D FRONT-VIEW RETRY DIRECTIVE: Render strictly the FRONT view of this {g_cat} on a true 3D hollow ghost mannequin at 0° "
                        "(NEVER flip to a back view and NEVER output a flat 2D cutout)."
                    )
            elif latest_v is not None and is_strap_duplication_failure(latest_v):
                qa_fb = (
                    "CLEAN RETRY DIRECTIVE: Draw EXACTLY ONE single continuous strap per front/back anchor point "
                    "(matching Dept 1 strap count), with BOTH shoulder peaks curving softly in 3D at the EXACT same horizontal Y-height. "
                    "Copy every brand logo/patch verbatim from IMAGE 2."
                )
            else:
                qa_fb = format_qa_ticket(latest_v, n - 1, view_type=v_type) if latest_v is not None else ""
            turn_prompt = build_fresh_shot_prompt(
                pattern, textile, logo, tech_pack, g_cat, view_type=v_type, qa_feedback=qa_fb
            )
            turn_contents = [raw_src_part, detail_part_raw, turn_prompt]

        elif next_strategy == "REFINE_FROM_BEST" and best_img is not None:
            print(f"🩹 [{job_label} | Strategy: REFINE_FROM_BEST] ดึงภาพรอบที่ดีที่สุด ({best_score}/10) มารีทัชเฉพาะจุด")
            chat = create_photographer_chat(src_img, v_type, garment_category=g_cat, image_size=target_img_size)
            chat_has_context = False
            best_part = pack_contents_fast([best_img], jpeg_quality=98)[0]
            turn_prompt = build_refine_prompt(
                pattern, logo, format_qa_ticket(best_v, n - 1, view_type=v_type),
                g_cat, best_v, view_type=v_type, from_best=True
            )
            turn_contents = [best_part, detail_part_raw, turn_prompt]

        else:
            print(f"🎯 [{job_label} | Strategy: REFINE_IN_CHAT] ล็อกทรง 3D ({v_type.upper()}) รอบก่อนหน้าแล้วรีทัชเฉพาะจุด")
            turn_prompt = build_refine_prompt(
                pattern, logo, format_qa_ticket(latest_v, n - 1, view_type=v_type),
                g_cat, latest_v, view_type=v_type, from_best=False
            )
            turn_contents = [turn_prompt]

        rec = {
            "n": n,
            "strategy": "INITIAL" if n == 1 else next_strategy,
            "image_size": target_img_size,
            "prompt": turn_prompt,
            "work_order_received": latest_v.surgical_fix_command if latest_v else "",
        }
        attempts.append(rec)

        # Agent #5 ถ่ายภาพสตูดิโอ 3D
        t_gen_start = time.time()
        try:
            cand = shoot_agent5_turn(chat, turn_contents, meter, v_type, image_size=target_img_size)
            chat_has_context = True
        except Exception as e:
            if SHUTTING_DOWN.is_set() or "server_shutting_down" in str(e):
                raise
            print(f"⚠️ [{job_label} | Attempt #{n}] Agent #5 ถ่ายภาพไม่สำเร็จ: {str(e)[:160]}")
            rec["error"] = f"generate: {e}"
            chat = create_photographer_chat(src_img, v_type, garment_category=g_cat, image_size=target_img_size)
            chat_has_context = False
            next_strategy = "RESET_FRESH"
            continue
        t_gen = time.time() - t_gen_start

        if jdir:
            save_debug_async(cand, jdir / f"attempt{n}")

        # Agent #6 ตรวจ QA เทียบภาพ Raw + เช็กลิสต์ 3 แผนก + ล็อกหน้า/หลัง + ชี้พิกัดรอยยับจริง
        set_step(f"{agent_tag}_agent6_qa_attempt_{n}")
        t_board_start = time.time()
        board_img = make_inspection_board(src_img, cand)
        board_part = pack_contents_fast([board_img], jpeg_quality=95)[0]
        color_info = measure_garment_color_drift(src_img, cand)
        wrinkle_info = measure_wrinkle_telemetry(
            cand, assume_white_bg=True, garment_category=g_cat,
            is_asymmetrical_cut=bool(pattern.is_asymmetrical_cut),
            is_asymmetrical_silhouette=bool(getattr(pattern, "is_asymmetrical_silhouette", False)),
            has_intentional_structure=bool(getattr(pattern, "has_intentional_structure", False)),
            is_busy_pattern_or_gloss=bool(getattr(textile, "is_busy_pattern_or_gloss", False)),
        )
        t_board = time.time() - t_board_start
        
        if jdir:
            save_debug_async(board_img, jdir / f"qa_board_attempt{n}")

        cv_wrinkled = bool(
            wrinkle_info.get("wrinkle_detected")
            or wrinkle_info.get("band_wrinkled")
            or wrinkle_info.get("crotch_wrinkled")
        )
        cv_twisted = bool(wrinkle_info.get("pose_twisted"))
        cv_flat_sleeve = bool(wrinkle_info.get("flat_sleeve_cv"))
        cv_severely_wrinkled = (
            cv_wrinkled
            and (wrinkle_info.get("p95", 0.0) >= 8.0 or wrinkle_info.get("wb_p95", 0.0) >= 8.0)
        )
        t_qa_start = time.time()
        try:
            v = run_agent6_qa(
                board_part, pattern, textile, logo, tech_pack,
                v_type, g_cat, color_info["summary"], wrinkle_info["summary"], meter,
            )
            t_qa = time.time() - t_qa_start

            # --- CV Structural Hard-Gate: จับกางเกงยืนบิด / ชายบราเอียง / เสื้อแขนกาง 2D ทันที (บังคับ RESET_FRESH) ---
            if cv_twisted:
                v.alignment_symmetry_pts = min(v.alignment_symmetry_pts, 10)
                v.critical_defect = True
                if g_cat == "bottom":
                    v.zone_straps_symmetry = (
                        f"FAIL: Twisted/hip-popped contrapposto pose detected by CV "
                        f"(SymIoU={wrinkle_info.get('pose_iou')}, HemDiff={wrinkle_info.get('hem_diff_pct')}%, WaistTilt={wrinkle_info.get('wb_tilt_pct')}%)."
                    )
                    v.problems = "Twisted hip-popped pose / uneven leg hems and tilted waistband."
                    v.surgical_fix_command = (
                        "REGENERATE STRAIGHT 0° SYMMETRICAL STANDING POSE: Both hips must have IDENTICAL left/right width, "
                        "waistband strictly horizontal (0° tilt), and both leg hems at the EXACT same Y-height — ZERO weight shift or contrapposto twist!"
                    )
                else:
                    v.zone_straps_symmetry = (
                        f"FAIL: Crooked/tilted bottom hem detected by CV (HemDiff={wrinkle_info.get('hem_diff_pct')}% > 1.6%)."
                    )
                    v.problems = "Tilted/uneven bottom underband hem (crooked 2D cutout alignment)."
                    v.surgical_fix_command = (
                        "REGENERATE STRAIGHT 0° SYMMETRICAL 3D STANDING POSE: Align both shoulder peaks at the EXACT same horizontal Y-height, "
                        "keep the bottom underband strictly horizontal and level left-to-right with gentle 3D curvature — ZERO crooked tilt or flat 2D cutout!"
                    )
            elif cv_flat_sleeve:
                v.anatomy_3d_depth_pts = min(v.anatomy_3d_depth_pts, 10)
                v.critical_defect = True
                v.zone_collar_neck_tag = (
                    f"FAIL: Sleeves splayed outward like a 2D flat-lay (CV W/H={wrinkle_info.get('top_wh_ratio')} >= 1.34)."
                )
                v.problems = "2D flat-lay splayed sleeves instead of 3D downward-draped sleeves."
                v.surgical_fix_command = (
                    "REGENERATE TRUE 3D GHOST MANNEQUIN: Drape BOTH sleeves steeply DOWNWARD (~10-20° close beside the torso) "
                    "with cylindrical arms and shaded hollow cuffs — NEVER splayed sideways in a wide 2D T-shape!"
                )
            elif cv_wrinkled:
                # ถ้ายับหนักระดับก๊อปภาพดิบ (p95 >= 8.0 หรือ wb_p95 >= 8.0) ให้กด <= 12 เพื่อบังคับ RESET_FRESH แทนการรีทัชภาพยับ
                if cv_severely_wrinkled and n < max_attempts:
                    v.anatomy_3d_depth_pts = min(v.anatomy_3d_depth_pts, 12)
                    v.critical_defect = True
                else:
                    # ถ้ายับระดับกลาง/น้อย กด <= 18 แต่ >= 14 เพื่อส่งไม้ต่อให้ Agent #7 รีดปิดจบได้แม้เป็นรอบสุดท้าย!
                    v.anatomy_3d_depth_pts = min(v.anatomy_3d_depth_pts, 18)
                extra_spots = []
                if wrinkle_info.get("band_wrinkled"):
                    if g_cat == "bottom":
                        v.zone_collar_neck_tag = "FAIL: Waistband ripples detected by CV — airbrush completely flat and smooth."
                        extra_spots.append("waistband (pull 100% drum-tight & flat, zero ripples)")
                    elif g_cat == "sleeved_top":
                        extra_spots.append("lower torso and bottom hemline (iron 100% smooth with subtle 3D curvature, zero hem ripples)")
                    else:
                        extra_spots.append("elastic underband and lower hem (pull 100% flat & taut, zero puckering)")
                if wrinkle_info.get("wrinkle_detected") or wrinkle_info.get("crotch_wrinkled"):
                    if g_cat == "bottom":
                        v.zone_straps_symmetry = "FAIL: Fabric tension creases detected by CV on seat/under-glutes/crotch/inner thighs — airbrush smooth."
                        if v_type == "back":
                            extra_spots.append("rear seat, under-glutes, vertical center seam, and inner-thigh/crotch area (repaint as ONE continuous taut surface with ZERO under-glute fold lines or diagonal crotch creases)")
                        else:
                            extra_spots.append("front hips, crotch vertex, and inner-thigh area (repaint as ONE continuous taut surface with ZERO V-shaped crotch creases)")
                    else:
                        extra_spots.append("torso/body surface and seam lines (iron 100% smooth, zero fold shadows)")
                spot_text = "; ".join(extra_spots)
                if not v.wrinkle_locations_seen or "NONE" in v.wrinkle_locations_seen.upper():
                    v.wrinkle_locations_seen = f"CV_DETECTED: {spot_text}"
                else:
                    v.wrinkle_locations_seen += f" | CV_DETECTED: {spot_text}"
                v.locked_elements_to_keep = "Garment silhouette, proportions, exact color, weave/rib grain, seams, pockets, trims, and logos ONLY."
                fix_cmd = f"IRON 100% SMOOTH (DRUM-TIGHT): Eliminate all remaining wrinkles/creases at {spot_text}. Keep exact original proportions, 3D silhouette, fabric weave grain, and trims locked."
                if color_info.get("drift_detected") and not color_info.get("is_neutral_white") and color_info.get("dL", 0) <= -10:
                    fix_cmd += f" Also brighten garment exposure back to match IMAGE 1 (currently dL={color_info['dL']:.1f} too dark)."
                v.surgical_fix_command = (
                    fix_cmd if (not v.surgical_fix_command or "approved" in v.surgical_fix_command.lower())
                    else f"{v.surgical_fix_command} | {fix_cmd}"
                )

            sc = calc_score(v)
            passed = is_hard_pass(v)
            latest_v = v

            print(
                f"\n📋 [{agent_tag} | {job_label} | QA #{n}/{max_attempts}] Score: {sc}/10 (Raw: {raw_total(v)}/100) | ViewMatch: {v.view_side_match} | Critical: {v.critical_defect} | Pass: {passed} | Cat: {v_type.upper()}/{g_cat} | Size: {target_img_size}\n"
                f"   ├─ ⏱️ เวลา      : gen={t_gen:.1f}s | board={t_board:.2f}s | qa={t_qa:.1f}s\n"
                f"   ├─ 🎨 วัดค่าสี   : {color_info['summary']}\n"
                f"   ├─ 📐 วัดความยับ : {wrinkle_info['summary']}\n"
                f"   ├─ 🔍 รอยยับที่เห็น: {v.wrinkle_locations_seen}\n"
                f"   ├─ คะแนนย่อย  : Pose0°={v.alignment_symmetry_pts}/25 | Taut3D={v.anatomy_3d_depth_pts}/25 | Logo/Color={v.pattern_logo_fidelity_pts}/25 | BG={v.clean_white_studio_pts}/25\n"
                f"   ├─ โซน A (ขอบเอว/สาย/แขน/คอ) : {v.zone_collar_neck_tag}\n"
                f"   ├─ โซน B (มุม 0°/หน้า-หลัง/3D): {v.zone_straps_symmetry}\n"
                f"   ├─ โซน C (โลโก้/สี/150MP ผ้า) : {v.zone_logo_typography}\n"
                f"   ├─ ล็อกส่วนที่ผ่านแล้ว        : {v.locked_elements_to_keep}\n"
                f"   └─ คำสั่งแก้                  : {v.surgical_fix_command}\n"
            )
        except Exception as e:
            if SHUTTING_DOWN.is_set() or "server_shutting_down" in str(e):
                raise
            print(f"⚠️ [{job_label} | Attempt #{n}] QA error: {str(e)[:200]}")
            rec["error"] = f"verify: {e}"
            if best_img is None:
                best_img = cand
                best_wrinkle_info, best_color_info = wrinkle_info, color_info
            continue

        rec["score"] = sc
        rec["timings"] = {"gen": round(t_gen, 2), "board": round(t_board, 2), "qa": round(t_qa, 2)}
        rec["color_metrics"] = {k: color_info[k] for k in ("origL", "genL", "dL", "da", "db", "dChroma", "is_neutral_white", "drift_detected")}
        rec["wrinkle_metrics"] = {
            k: wrinkle_info.get(k) for k in (
                "wei", "p95", "wb_p95", "crotch_p95", "crotch_p98", "dark_trough_p98",
                "pose_iou", "hem_diff_pct", "top_wh_ratio", "tex", "ratio",
                "wrinkle_detected", "band_wrinkled", "crotch_wrinkled", "pose_twisted", "flat_sleeve_cv", "status",
            )
        }
        rec["verdict"] = v.model_dump()
        rec["qa_ticket"] = format_qa_ticket(v, n, view_type=v_type)

        cand_w = -(wrinkle_info.get("p95", 99.0) + wrinkle_info.get("wb_p95", 99.0) + wrinkle_info.get("crotch_p98", 0.0))
        best_w = (
            -(best_wrinkle_info.get("p95", 99.0) + best_wrinkle_info.get("wb_p95", 99.0) + best_wrinkle_info.get("crotch_p98", 0.0))
            if best_wrinkle_info is not None else -999.0
        )
        cand_rank = (passed, bool(v.view_side_match), not v.critical_defect, raw_total(v), round(cand_w, 2))
        best_rank = (
            (is_hard_pass(best_v), bool(best_v.view_side_match), not best_v.critical_defect, raw_total(best_v), round(best_w, 2))
            if best_v is not None else (-1, -1, -1, -1, -999.0)
        )
        if best_v is None or cand_rank > best_rank:
            best_img, best_v, best_score = cand, v, sc
            best_wrinkle_info, best_color_info = wrinkle_info, color_info
            no_improve_streak = 0
        else:
            no_improve_streak += 1
            print(f"↩️ [{job_label} | Rollback] รอบที่ {n} ({sc}/10) ไม่ดีกว่ารอบที่ดีที่สุด ({best_score}/10)")

        if passed:
            break

        # ถ้าทรง 3D + โลโก้ + สีผ่านหมดแล้ว เหลือแค่รอยยับ (และไม่ได้ยับเละระดับ >= 8.0) -> ส่งไม้ต่อให้ Agent #7 รีดปิดจบเลย
        cur_flat_sleeve = _is_flat_sleeve_fail(v, g_cat)
        ready_for_agent7 = (
            bool(v.view_side_match)
            and v.alignment_symmetry_pts >= 21
            and v.anatomy_3d_depth_pts >= 14
            and v.pattern_logo_fidelity_pts >= 22
            and v.clean_white_studio_pts >= 20
            and not is_strap_duplication_failure(v)
            and not cur_flat_sleeve
            and not cv_flat_sleeve
            and not cv_twisted
            and not cv_severely_wrinkled
            and (cv_wrinkled or has_reported_wrinkles(v))
        )
        if ready_for_agent7:
            print(f"➡️ [{job_label}] โครง 3D + โลโก้ผ่านแล้ว (เหลือแค่รอยยับ) -> ส่งไม้ต่อให้ Agent #7 รีดผ้าทันที!")
            break

        if no_improve_streak >= 2 and best_img is not None:
            print(f"⏹️ [{job_label}] หยุดวนซ้ำอัตโนมัติ (ไม่ดีขึ้น 2 รอบติด) -> ส่งมอบรอบที่ดีที่สุด ({best_score}/10)")
            break

        # วางแผนกลยุทธ์รอบถัดไป (ถ้าพลิกด้านหน้า/หลัง กางเกงยืนบิด แขนกาง flat-lay หรือยับจัด >= 8.0 ให้บังคับ RESET_FRESH ทันที)
        if n < max_attempts:
            strap_dup = is_strap_duplication_failure(v)
            cur_structure_good = (
                bool(v.view_side_match)
                and v.alignment_symmetry_pts >= 21
                and v.anatomy_3d_depth_pts >= 14
                and v.clean_white_studio_pts >= 20
                and not strap_dup
                and not cur_flat_sleeve
                and not cv_flat_sleeve
                and not cv_twisted
                and not cv_severely_wrinkled
            )
            best_severely_wrinkled = (
                (best_wrinkle_info or {}).get("p95", 0.0) >= 8.0
                or (best_wrinkle_info or {}).get("wb_p95", 0.0) >= 8.0
            )
            best_structure_good = (
                best_v is not None
                and bool(best_v.view_side_match)
                and best_v.alignment_symmetry_pts >= 21
                and best_v.anatomy_3d_depth_pts >= 14
                and best_v.clean_white_studio_pts >= 20
                and not is_strap_duplication_failure(best_v)
                and not _is_flat_sleeve_fail(best_v, g_cat)
                and not (best_wrinkle_info or {}).get("flat_sleeve_cv")
                and not (best_wrinkle_info or {}).get("pose_twisted")
                and not best_severely_wrinkled
            )

            if cur_structure_good and no_improve_streak == 0:
                next_strategy = "REFINE_IN_CHAT"
            elif best_structure_good and no_improve_streak >= 1:
                next_strategy = "REFINE_FROM_BEST"
            else:
                next_strategy = "RESET_FRESH"

            rec["next_strategy"] = next_strategy

    # ================================================================
    # STAGE 4: Agent #7 (ช่างรีดผ้า + จัดขอบให้ตรง — รับเฉพาะภาพ 3D ล้วน ตัดภาพดิบออก 100%)
    # รันเฉพาะเมื่อทรง 3D + โลโก้ผ่านแล้ว แต่ยังมีรอยยับค้างอยู่ พร้อมตรวจ QA + Rollback อัตโนมัติ
    # ================================================================
    need_agent7 = (
        best_img is not None
        and best_v is not None
        and bool(best_v.view_side_match)
        and best_v.alignment_symmetry_pts >= 21
        and best_v.anatomy_3d_depth_pts >= 12
        and best_v.pattern_logo_fidelity_pts >= 20
        and best_v.clean_white_studio_pts >= 20
        and not is_strap_duplication_failure(best_v)
        and not _is_flat_sleeve_fail(best_v, g_cat)
        and not bool((best_wrinkle_info or {}).get("flat_sleeve_cv"))
        and not bool((best_wrinkle_info or {}).get("pose_twisted"))
        and (
            bool((best_wrinkle_info or {}).get("wrinkle_detected"))
            or bool((best_wrinkle_info or {}).get("band_wrinkled"))
            or bool((best_wrinkle_info or {}).get("crotch_wrinkled"))
            or has_reported_wrinkles(best_v)
            or not is_hard_pass(best_v)
        )
    )

    if need_agent7 and not SHUTTING_DOWN.is_set():
        set_step(f"{agent_tag}_agent7_ironing")
        print(f"🧺 [{job_label} | Agent #7 Ironer] รีดรอยยับและจัดขอบจากภาพ 3D ที่ดีที่สุด ({best_score}/10)...")
        t7_gen_start = time.time()
        try:
            iron_img, iron_prompt = run_agent7_ironer(
                best_img, best_v, best_wrinkle_info or {},
                v_type, g_cat, meter,
                image_size=target_img_size, color_info=best_color_info,
                logo_entries=logo.logo_entries if logo.has_any_logo else "",
            )
            t7_gen = time.time() - t7_gen_start
            if jdir:
                save_debug_async(iron_img, jdir / "agent7_ironed")

            set_step(f"{agent_tag}_agent7_qa")
            t7_board_start = time.time()
            board7 = make_inspection_board(src_img, iron_img)
            board7_part = pack_contents_fast([board7], jpeg_quality=95)[0]
            color7 = measure_garment_color_drift(src_img, iron_img)
            wrinkle7 = measure_wrinkle_telemetry(
                iron_img, assume_white_bg=True, garment_category=g_cat,
                is_asymmetrical_cut=bool(pattern.is_asymmetrical_cut),
                is_asymmetrical_silhouette=bool(getattr(pattern, "is_asymmetrical_silhouette", False)),
                has_intentional_structure=bool(getattr(pattern, "has_intentional_structure", False)),
                is_busy_pattern_or_gloss=bool(getattr(textile, "is_busy_pattern_or_gloss", False)),
            )
            t7_board = time.time() - t7_board_start
            if jdir:
                save_debug_async(board7, jdir / "qa_board_agent7")

            t7_qa_start = time.time()
            v7 = run_agent6_qa(
                board7_part, pattern, textile, logo, tech_pack,
                v_type, g_cat, color7["summary"], wrinkle7["summary"], meter,
            )
            t7_qa = time.time() - t7_qa_start
            sc7 = calc_score(v7)
            passed7 = is_hard_pass(v7)

            print(
                f"\n✨ [{agent_tag} | {job_label} | Agent #7 QA] Score: {sc7}/10 (Raw: {raw_total(v7)}/100) | Pass: {passed7} | Critical: {v7.critical_defect}\n"
                f"   ├─ ⏱️ เวลา      : iron={t7_gen:.1f}s | board={t7_board:.2f}s | qa={t7_qa:.1f}s\n"
                f"   ├─ 🎨 วัดค่าสี   : {color7['summary']}\n"
                f"   ├─ 📐 วัดความยับ : {wrinkle7['summary']}\n"
                f"   ├─ 🔍 รอยยับที่เห็น: {v7.wrinkle_locations_seen}\n"
                f"   └─ คะแนนย่อย  : Pose0°={v7.alignment_symmetry_pts}/25 | Taut3D={v7.anatomy_3d_depth_pts}/25 | Logo/Color={v7.pattern_logo_fidelity_pts}/25 | BG={v7.clean_white_studio_pts}/25\n"
            )

            rec7 = {
                "n": len(attempts) + 1,
                "strategy": "AGENT7_IRONER",
                "image_size": target_img_size,
                "prompt": iron_prompt,
                "work_order_received": best_v.surgical_fix_command,
                "score": sc7,
                "timings": {"gen": round(t7_gen, 2), "board": round(t7_board, 2), "qa": round(t7_qa, 2)},
                "color_metrics": {k: color7[k] for k in ("origL", "genL", "dL", "da", "db", "dChroma", "is_neutral_white", "drift_detected")},
                "wrinkle_metrics": {
                    k: wrinkle7.get(k) for k in (
                        "wei", "p95", "wb_p95", "crotch_p95", "crotch_p98", "dark_trough_p98",
                        "pose_iou", "hem_diff_pct", "top_wh_ratio", "tex", "ratio",
                        "wrinkle_detected", "band_wrinkled", "crotch_wrinkled", "pose_twisted", "flat_sleeve_cv", "status",
                    )
                },
                "verdict": v7.model_dump(),
                "qa_ticket": format_qa_ticket(v7, len(attempts) + 1, view_type=v_type),
            }

            # เช็กความปลอดภัย: ห้ามยอมรับถ้า Agent #7 ทำโลโก้/ทรง/มุม/แขนพัง หรือไม่เรียบขึ้นจริง
            safe_preserve = (
                bool(v7.view_side_match)
                and v7.alignment_symmetry_pts >= 21
                and v7.anatomy_3d_depth_pts >= min(14, best_v.anatomy_3d_depth_pts)
                and v7.pattern_logo_fidelity_pts >= min(22, best_v.pattern_logo_fidelity_pts)
                and v7.clean_white_studio_pts >= 20
                and not is_strap_duplication_failure(v7)
                and not _is_flat_sleeve_fail(v7, g_cat)
            )
            old_w_score = (
                (best_wrinkle_info or {}).get("p95", 99.0)
                + (best_wrinkle_info or {}).get("wb_p95", 99.0)
                + (best_wrinkle_info or {}).get("crotch_p98", 0.0)
            )
            new_w_score = (
                wrinkle7.get("p95", 99.0)
                + wrinkle7.get("wb_p95", 99.0)
                + wrinkle7.get("crotch_p98", 0.0)
            )
            cv7_clean = not (
                wrinkle7.get("wrinkle_detected")
                or wrinkle7.get("band_wrinkled")
                or wrinkle7.get("crotch_wrinkled")
            )
            actually_smoother = (new_w_score < old_w_score - 0.5)
            # ห้ามปล่อยผ่านภาพก๊อปเดิมที่ CV ยังจับรอยยับได้ — ยอมรับ qa_promoted_pass เฉพาะเมื่อลดความยับลงจริง (หรือไม่ได้ติด crotch_wrinkled) และภาพเปลี่ยนจริง
            qa_promoted_pass = (
                passed7
                and (not is_hard_pass(best_v))
                and (not wrinkle7.get("crotch_wrinkled"))
                and (wrinkle7.get("cv_advisory_only") or (new_w_score < old_w_score - 0.3))
            )
            
            if safe_preserve and not wrinkle7.get("pose_twisted") and not wrinkle7.get("flat_sleeve_cv") and (
                cv7_clean or actually_smoother or qa_promoted_pass
            ):
                best_img, best_v, best_score = iron_img, v7, sc7
                rec7["accepted"] = True
                print(f"✅ [{job_label} | Agent #7] ยอมรับภาพหลังรีด ({sc7}/10 | CV wrinkle {old_w_score:.2f} -> {new_w_score:.2f})")
            else:
                rec7["accepted"] = False
                print(f"↩️ [{job_label} | Agent #7 Rollback] ไม่เรียบขึ้นจริง (safe={safe_preserve}, {sc7}/10 | CV {old_w_score:.2f} -> {new_w_score:.2f}) -> คงภาพเดิม ({best_score}/10)")

            attempts.append(rec7)
        except Exception as e:
            if SHUTTING_DOWN.is_set() or "server_shutting_down" in str(e):
                raise
            print(f"⚠️ [{job_label} | Agent #7] ข้ามการรีดเนื่องจาก error: {str(e)[:200]}")

    return best_img, best_v, best_score, attempts