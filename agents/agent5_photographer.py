from PIL import Image
from google.genai import types

from config import EDIT_MODEL, IMAGE_SIZE, USE_BIREFNET_POST, USE_DSLR_MICRO_FINISH
from schemas import (
    PatternSpec,
    TextileSpec,
    LogoInventory,
    MasterTechPack,
    Verdict,
    normalize_garment_category,
    normalize_view_type,
    is_strap_duplication_failure,
    has_reported_wrinkles,
)
from agents.rules import BRAND_TYPOGRAPHY_RULES, build_category_rules
from core.genai_client import client, pack_contents_fast, call_image_gen_guarded, extract_image, Meter
from core.image_ops import closest_aspect, post_studio_finish, apply_dslr_micro_finish


def build_photographer_system_anchor(view_type: str, garment_category: str) -> str:
    v_type = normalize_view_type(view_type)
    side_word = "REAR / BACK" if v_type == "back" else "FRONT"
    folder_name = f"Input_{v_type.capitalize()}"
    g_cat = normalize_garment_category(garment_category)
    cat_rules = build_category_rules(g_cat, view_type=v_type)

    return (
        f"You are Agent #5: Flagship Luxury E-Commerce Ghost-Mannequin Studio Photographer ({side_word} VIEW from {folder_name} | Category: {g_cat.upper()}).\n"
        "DIRECT-FROM-RAW REFERENCE PROTOCOL:\n"
        f"- SOURCE FOLDER LOCK: IMAGE 1 is the {side_word} VIEW of the garment ({folder_name}). Output MUST remain the exact {side_word} VIEW — NEVER flip to the opposite side!\n"
        "- IMAGE 1 = full upright ORIGINAL RAW garment photograph (never degraded by 2D re-generation).\n"
        "- IMAGE 2 = 640px ORIGINAL RAW macro detail crops (absolute ground truth for EVERY brand logo, tonal mark, silicone/metallic plaque, exact orientation, trims, stitch colors, true fabric color, and 150MP weave/ribbed grain — NEVER erase any mark visible in IMAGE 1 or IMAGE 2, and discard 100% of original table creases!).\n"
        f"{cat_rules}\n"
        f"{BRAND_TYPOGRAPHY_RULES}"
    )


def create_photographer_chat(src_img: Image.Image, view_type: str, garment_category: str, image_size: str = IMAGE_SIZE):
    sys_anchor = build_photographer_system_anchor(view_type, garment_category)
    kw = {"aspect_ratio": closest_aspect(src_img.width, src_img.height)}
    if image_size:
        kw["image_size"] = image_size
    try:
        cfg = types.GenerateContentConfig(
            system_instruction=sys_anchor,
            response_modalities=["TEXT", "IMAGE"],
            image_config=types.ImageConfig(**kw),
        )
    except Exception:
        cfg = types.GenerateContentConfig(
            system_instruction=sys_anchor,
            response_modalities=["TEXT", "IMAGE"],
        )
    return client.chats.create(model=EDIT_MODEL, config=cfg)


def build_fresh_shot_prompt(
    pattern: PatternSpec,
    textile: TextileSpec,
    logo: LogoInventory,
    tech_pack: MasterTechPack,
    garment_category: str,
    view_type: str = "front",
    qa_feedback: str = "",
) -> str:
    """Prompt กระชับ ไม่ยัดข้อความแผนก 1-3 ซ้ำซ้อนกับ studio_brief (กันคำสั่งขัดกันเอง)"""
    g_cat = normalize_garment_category(garment_category)
    v_type = normalize_view_type(view_type)
    is_back = (v_type == "back")
    side_banner = (
        "MANDATORY SIDE LOCK: STRICT REAR / BACK VIEW (Input_Back) — sculpt REAR anatomy only, NEVER convert into a front view or add front bust/chest volume!"
        if is_back else
        "MANDATORY SIDE LOCK: STRICT FRONT VIEW (Input_Front) — sculpt FRONT anatomy only, NEVER flip into a back view!"
    )
    lines = [side_banner]

    if g_cat == "bottom":
        if is_back:
            lines.append(
                "TASK: Stretch the REAR/BACK of the bottoms from IMAGE 1 100% DRUM-TIGHT onto an invisible standing rear lower body with broad smooth cylindrical shading only. "
                "Pull the rear waistband completely flat and smooth (ZERO waistband ripples/creases!) and eliminate 100% of glute, under-glute, and inner-thigh fold shadows."
            )
        else:
            lines.append(
                "TASK: Stretch the FRONT of the bottoms from IMAGE 1 100% DRUM-TIGHT onto an invisible standing front lower body with broad smooth cylindrical shading only. "
                "Pull the front waistband completely flat and smooth (ZERO waistband ripples/creases!) and eliminate 100% of crotch, front-hip, and inner-thigh fold shadows."
            )
    elif g_cat == "sleeved_top":
        if is_back:
            lines.append(
                "TASK: Transform this REAR/BACK sleeved garment from IMAGE 1 into a true 3D ghost-mannequin studio BACK photograph (NEVER a 2D splayed-arm flat-lay and NEVER a front view!). "
                "Re-drape BOTH sleeves naturally DOWNWARD (~15-25° beside torso) with rounded 3D rear shoulder caps, hollow shaded cuff openings, steamed smooth upper/mid back, higher rear collar with slim inner rim, and curved 3D hem."
            )
        else:
            lines.append(
                "TASK: Transform this FRONT sleeved garment from IMAGE 1 into a true 3D ghost-mannequin studio FRONT photograph (NEVER a 2D splayed-arm flat-lay!). "
                "Re-drape BOTH sleeves naturally DOWNWARD (~15-25° beside torso) with rounded 3D shoulder caps, hollow shaded cuff openings, steamed smooth front torso, hollow 3D front collar showing inner neck tape/label verbatim, and curved 3D hem."
            )
    else:
        if is_back:
            lines.append(
                "TASK: Stretch this REAR/BACK sleeveless top from IMAGE 1 100% DRUM-TIGHT along every seam onto an invisible standing REAR upper torso with broad smooth cylindrical shading only "
                "(ZERO rear underband puckering, ZERO back creases, ZERO front cup lumps, gently curved 3D bottom band, level 3D rounded shoulder peaks, and ONLY a slim 4-6mm shaded curved rear neckline rim)."
            )
            lines.append(f"REAR STRAP LOCK (1 rear anchor = ONE single continuous 3D arch; NEVER duplicate into 2 straps): {pattern.strap_or_sleeve_spec}")
        else:
            lines.append(
                "TASK: Stretch this FRONT sleeveless top from IMAGE 1 100% DRUM-TIGHT along every seam onto an invisible standing FRONT upper torso with broad smooth cylindrical shading only "
                "(ZERO front underband puckering, ZERO chest creases, ZERO pad lumps, gently curved 3D bottom band, level 3D rounded shoulder peaks)."
            )
            lines.append(f"FRONT STRAP LOCK (1 front anchor = ONE single continuous 3D arch; NEVER duplicate into 2 straps): {pattern.strap_or_sleeve_spec}")

    lines.append(f"WRINKLES TO ELIMINATE 100%: {pattern.wrinkle_hotspots}")

    if logo.has_any_logo:
        lines.append(f"MANDATORY 1:1 LOGO LOCK (copy verbatim from IMAGE 2 with exact orientation): {logo.logo_entries}")
        if logo.subtle_marks_warning.strip().lower() not in ("", "none", "n/a"):
            lines.append(f"SUBTLE MARK ALERT (DO NOT ERASE): {logo.subtle_marks_warning}")
    else:
        lines.append("LOGO SAFETY: Preserve ANY subtle, small, tonal, silicone, or metallic mark visible anywhere in IMAGE 1 or IMAGE 2 — NEVER erase any mark.")

    lines.append(f"IMAGE 1 = full original {v_type.upper()} garment. IMAGE 2 = raw 640px macro detail crops. Output ONLY one clean standalone hollow {v_type.upper()} studio photograph on pure #FFFFFF white.")

    body = "\n".join(lines) + "\n\n" + tech_pack.studio_brief
    if qa_feedback:
        body += "\n\n" + qa_feedback
    return body


def build_refine_prompt(
    pattern: PatternSpec,
    logo: LogoInventory,
    qa_ticket: str,
    garment_category: str,
    prev_verdict: Verdict,
    view_type: str = "front",
    from_best: bool = False,
) -> str:
    g_cat = normalize_garment_category(garment_category)
    v_type = normalize_view_type(view_type)
    side_label = "REAR / BACK VIEW (Input_Back)" if v_type == "back" else "FRONT VIEW (Input_Front)"

    has_straps = (g_cat == "sleeveless_top")
    strap_note = ""
    if has_straps:
        if prev_verdict is not None and not is_strap_duplication_failure(prev_verdict):
            strap_note = " DO NOT alter or duplicate the straps from the previous good image."
        else:
            strap_note = f" Enforce exact single-strap count per: {pattern.strap_or_sleeve_spec}."

    wrinkle_note = ""
    if has_reported_wrinkles(prev_verdict):
        wrinkle_note = (
            f"\nTARGETED WRINKLE REMOVAL (PINPOINTED BY QA): Pull the fabric 100% drum-tight and iron out EVERY crease/ripple at these exact spots ONLY: "
            f"{prev_verdict.wrinkle_locations_seen} — replace those fold shadows with smooth continuous cylindrical studio shading and uninterrupted 150MP weave/rib grain."
        )

    logo_note = (
        f" Restore/preserve EVERY brand logo & exact orientation 1:1 from IMAGE 2 ({logo.logo_entries})."
        if logo.has_any_logo else
        " Restore/preserve ANY brand logo or subtle mark visible in IMAGE 2."
    )

    if from_best:
        return (
            f"SURGICAL RETOUCH OF IMAGE 1 — STRICTLY KEEP {side_label} & GOOD 0° 3D SILHOUETTE:\n"
            "IMAGE 1 = best 3D ghost-mannequin draft so far. IMAGE 2 = original raw 640px macro crops (ground truth for logos, trims, true color, and 150MP weave grain).\n"
            "Keep the exact view side, approved silhouette, and logos locked — fix ONLY the pinpointed wrinkles and exact QA items below:"
            f"{strap_note}{logo_note}{wrinkle_note}\n\n{qa_ticket}"
        )

    return (
        f"Surgically refine the previous Phase One 150MP ghost-mannequin photograph while strictly keeping its {side_label}, 0° pose, 3D volume, crisp 150MP weave grain, and pure #FFFFFF white background. "
        "Keep every approved element locked and retouch ONLY the pinpointed wrinkles and exact QA items below:"
        f"{strap_note}{logo_note}{wrinkle_note}\n\n{qa_ticket}"
    )


def shoot_agent5_turn(chat, contents, meter: Meter, view_type: str, image_size: str = IMAGE_SIZE) -> Image.Image:
    v_type = normalize_view_type(view_type)
    packed_contents = pack_contents_fast(contents, jpeg_quality=98)
    resp = call_image_gen_guarded(
        lambda: chat.send_message(packed_contents),
        label=f"{EDIT_MODEL}:agent5_photographer:{v_type}:{image_size}",
    )
    raw_out = extract_image(resp)
    final_out = post_studio_finish(raw_out) if USE_BIREFNET_POST else raw_out
    if USE_DSLR_MICRO_FINISH:
        final_out = apply_dslr_micro_finish(final_out)
    meter.add_image(resp, f"{v_type}_agent5_photo_{image_size}", model=EDIT_MODEL, image_size=image_size)
    return final_out