from PIL import Image
from google.genai import types

from config import EDIT_MODEL, IMAGE_SIZE, USE_BIREFNET_POST, USE_DSLR_MICRO_FINISH
from schemas import (
    Verdict,
    normalize_garment_category,
    normalize_view_type,
)
from core.genai_client import client, pack_contents_fast, call_image_gen_guarded, extract_image, Meter
from core.image_ops import closest_aspect, post_studio_finish, apply_dslr_micro_finish


def _build_ironer_system_prompt(view_type: str, garment_category: str) -> str:
    v_type = normalize_view_type(view_type)
    side_word = "REAR / BACK" if v_type == "back" else "FRONT"
    g_cat = normalize_garment_category(garment_category)

    if g_cat == "bottom":
        zone_focus = (
            "- WAISTBAND & HEMS ALIGNMENT: Pull the waistband and both leg hems completely flat, taut, and level with zero horizontal waves or diagonal ripples (preserve the slim shaded inner rim and subtle 3D cylinder curve).\n"
            "- CONTINUOUS MOLDED SURFACE: Airbrush out EVERY diagonal crotch/inner-thigh crease, under-glute fold line, and center-seam tension shadow until the hips, seat/front-rise, and thighs read as ONE smooth, velvety, evenly lit 3D studio surface."
        )
        repaint_zones = (
            "under-glutes, rear seat, center-back seam, inner thighs, and waistband ripples"
            if v_type == "back" else
            "crotch vertex, front rise, inner thighs, and waistband ripples"
        )
    elif g_cat == "sleeved_top":
        zone_focus = (
            "- SLEEVE & HEM ALIGNMENT: Strictly preserve the downward 3D sleeve drape (~15-25°) and hollow shaded cuff openings (NEVER splay sleeves outward into a flat 2D T-shape!). Straighten and smooth any waviness along the bottom hem while keeping subtle natural 3D curvature.\n"
            "- STEAMED SMOOTH TORSO: Airbrush out every horizontal fold line, underarm diagonal tension crease, and seam puckering across the torso and sleeves."
        )
        repaint_zones = "torso surface, underarm joins, seam lines, and bottom hemline ripples"
    else:
        zone_focus = (
            "- STRAP & UNDERBAND ALIGNMENT: Strictly preserve exact strap count and level 3D shoulder peaks (NEVER duplicate or flatten straps!). Pull the elastic underband and neckline edges 100% smooth and taut with zero puckering.\n"
            "- STEAMED SMOOTH TORSO: Airbrush out every diagonal chest/back crease and seam tension shadow into one smooth cylindrical 3D gradient."
        )
        repaint_zones = "torso panels, side seams, neckline edges, and elastic underband puckering"

    return (
        f"You are Agent #7: Senior Commercial Retoucher performing an ACTIVE PIXEL-LEVEL WRINKLE REMOVAL PASS "
        f"(Lululemon / Alo Yoga / Phase One 150MP catalog standard | {side_word} VIEW | {g_cat.upper()}).\n"
        "CRITICAL WARNING — DO NOT RETURN AN UNCHANGED COPY OF IMAGE 1! YOU MUST VISIBLY ERASE THE WRINKLES:\n"
        "- IMAGE 1 has residual fabric fold shadows and tension creases that MUST be visibly airbrushed and repainted out.\n"
        f"{zone_focus}\n"
        f"- REPAINT RULE: Inside the wrinkled zones ({repaint_zones}), actively repaint and flatten the dark crease lines and bright fold ridges into ONE smooth, uninterrupted cylindrical gradient — even if that noticeably smooths the shading compared to IMAGE 1.\n"
        f"- PRESERVE DESIGN IDENTITY: Keep the same view side ({side_word}), 0° silhouette, colors, prints, seams, pockets, trims, fine fabric knit grain, and every brand logo/label intact on pure #FFFFFF white."
    )


def build_agent7_iron_prompt(
    prev_verdict: Verdict,
    wrinkle_info: dict,
    garment_category: str,
    view_type: str = "front",
    color_info: dict = None,
    logo_entries: str = "",
) -> str:
    v_type = normalize_view_type(view_type)
    g_cat = normalize_garment_category(garment_category)
    side_label = "REAR / BACK VIEW" if v_type == "back" else "FRONT VIEW"

    spots = (getattr(prev_verdict, "wrinkle_locations_seen", "") or "").strip()
    if not spots or "NONE" in spots.upper():
        if g_cat == "bottom":
            spots = (
                "rear waistband, center-back seam, rear seat, under-glute transition, inner thighs, and leg hems"
                if v_type == "back" else
                "front waistband, center-front seam, crotch/front-rise, inner thighs, and leg hems"
            )
        elif g_cat == "sleeved_top":
            spots = "torso surface, underarm joins, seam lines, and bottom hemline"
        else:
            spots = "torso surface, side seams, and elastic underband"

    extra_notes = []
    if wrinkle_info and wrinkle_info.get("band_wrinkled"):
        if g_cat == "bottom":
            extra_notes.append("- PRIORITY BAND ALIGNMENT: Straighten and airbrush the waistband 100% flat and ripple-free while preserving its slim curved inner rim.")
        elif g_cat == "sleeved_top":
            extra_notes.append("- PRIORITY HEM ALIGNMENT: Smooth all waviness along the lower torso and bottom hem while preserving subtle 3D curvature and downward sleeve drape.")
        else:
            extra_notes.append("- PRIORITY UNDERBAND ALIGNMENT: Pull the bottom elastic underband 100% flat and smooth with zero puckering.")

    if g_cat == "bottom" and wrinkle_info and wrinkle_info.get("crotch_wrinkled"):
        if v_type == "back":
            extra_notes.append("- PRIORITY UNDER-GLUTE & INNER-THIGH REPAINT: Actively airbrush away every horizontal/diagonal fold shadow beneath the seat and along the inner thighs so the transition into the legs is 100% sleek and crease-free.")
        else:
            extra_notes.append("- PRIORITY CROTCH VERTEX & INNER-THIGH REPAINT: Actively airbrush away every pinched V-fold and diagonal tension crease at the center crotch vertex and inner thighs so the surface is 100% sleek and crease-free.")

    if color_info and color_info.get("drift_detected") and not color_info.get("is_neutral_white"):
        dL = color_info.get("dL", 0)
        if dL <= -10.0:
            extra_notes.append(f"- EXPOSURE LIFT: Gently lift overall garment brightness slightly (currently dL={dL:.1f} dark) without shifting hue.")

    clean_logos = (logo_entries or "").strip()
    if clean_logos and clean_logos.upper() != "NONE":
        extra_notes.append(
            f"- PROTECTED LOGOS & INNER TAGS (DO NOT BLUR, ERASE, OR REPAINT OVER THESE AREAS): {clean_logos}"
        )

    extra_block = ("\n" + "\n".join(extra_notes)) if extra_notes else ""

    if g_cat == "bottom":
        erase_detail = (
            "horizontal/diagonal under-glute fold line, inner-thigh pull crease, and waistband ripple"
            if v_type == "back" else
            "pinched V-fold at the crotch vertex, diagonal inner-thigh tension crease, and waistband ripple"
        )
    elif g_cat == "sleeved_top":
        erase_detail = "horizontal torso fold line, underarm diagonal tension crease, seam puckering, and bottom hem ripple"
    else:
        erase_detail = "diagonal torso crease, seam tension shadow, and elastic underband puckering"

    return (
        f"ACTIVE WRINKLE-REMOVAL RETOUCH PASS ON IMAGE 1 ({side_label}):\n"
        f"ZONES YOU MUST VISIBLY REPAINT 100% SMOOTH: {spots}.{extra_block}\n"
        "REQUIRED VISIBLE EDITS (DO NOT COPY-PASTE THE WRINKLES FROM IMAGE 1):\n"
        f"1. Completely erase EVERY dark crease shadow, {erase_detail} in the zones above.\n"
        "2. Replace those shadowed creases with a single smooth, velvety, evenly lit 3D studio shading gradient like a tight seamless fiberglass mannequin shell.\n"
        "3. Keep the overall 3D silhouette, colors, seams, pockets, fine knit weave, and brand logos faithful to IMAGE 1, on pure seamless #FFFFFF white."
    )


def run_agent7_ironer(
    best_img: Image.Image,
    prev_verdict: Verdict,
    wrinkle_info: dict,
    view_type: str,
    garment_category: str,
    meter: Meter,
    image_size: str = IMAGE_SIZE,
    color_info: dict = None,
    logo_entries: str = "",
):
    """Agent #7: ช่างรีดผ้าและจัดขอบให้ตรง (รับเฉพาะภาพ 3D ที่ปั้นเสร็จแล้ว ตัดภาพดิบที่ยับออก 100%)"""
    v_type = normalize_view_type(view_type)
    sys_prompt = _build_ironer_system_prompt(v_type, garment_category)

    kw = {"aspect_ratio": closest_aspect(best_img.width, best_img.height)}
    if image_size:
        kw["image_size"] = image_size
    try:
        cfg = types.GenerateContentConfig(
            system_instruction=sys_prompt,
            response_modalities=["TEXT", "IMAGE"],
            image_config=types.ImageConfig(**kw),
        )
    except Exception:
        cfg = types.GenerateContentConfig(
            system_instruction=sys_prompt,
            response_modalities=["TEXT", "IMAGE"],
        )

    chat = client.chats.create(model=EDIT_MODEL, config=cfg)
    iron_prompt = build_agent7_iron_prompt(
        prev_verdict, wrinkle_info, garment_category, view_type=v_type, color_info=color_info, logo_entries=logo_entries
    )
    packed = pack_contents_fast([best_img, iron_prompt], jpeg_quality=98)
    resp = call_image_gen_guarded(
        lambda: chat.send_message(packed),
        label=f"{EDIT_MODEL}:agent7_ironer:{v_type}:{image_size}",
    )
    raw_out = extract_image(resp)
    final_out = post_studio_finish(raw_out) if USE_BIREFNET_POST else raw_out
    if USE_DSLR_MICRO_FINISH:
        final_out = apply_dslr_micro_finish(final_out)
    meter.add_image(resp, f"{v_type}_agent7_ironer_{image_size}", model=EDIT_MODEL, image_size=image_size)
    return final_out, iron_prompt