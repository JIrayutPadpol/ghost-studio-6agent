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
    elif g_cat == "sleeved_top":
        zone_focus = (
            "- SLEEVE & HEM ALIGNMENT: Strictly preserve the downward 3D sleeve drape (~15-25°) and hollow shaded cuff openings (NEVER splay sleeves outward into a flat 2D T-shape!). Straighten and smooth any waviness along the bottom hem while keeping subtle natural 3D curvature.\n"
            "- STEAMED SMOOTH TORSO: Airbrush out every horizontal fold line, underarm diagonal tension crease, and seam puckering across the torso and sleeves."
        )
    else:
        zone_focus = (
            "- STRAP & UNDERBAND ALIGNMENT: Strictly preserve exact strap count and level 3D shoulder peaks (NEVER duplicate or flatten straps!). Pull the elastic underband and neckline edges 100% smooth and taut with zero puckering.\n"
            "- STEAMED SMOOTH TORSO: Airbrush out every diagonal chest/back crease and seam tension shadow into one smooth cylindrical 3D gradient."
        )

    return (
        f"You are Agent #7: Master Garment Steamer, Alignment & Frequency-Separation Retoucher "
        f"(Lululemon / Alo Yoga / Phase One 150MP catalog standard | {side_word} VIEW | {g_cat.upper()}).\n"
        "YOUR SOLE MISSION — IRON WRINKLES & ALIGN EDGES ONLY (DO NOT RE-SCULPT OR REDESIGN):\n"
        "- IMAGE 1 is ALREADY the approved 3D ghost-mannequin studio photograph.\n"
        f"{zone_focus}\n"
        "- ABSOLUTE LOCKS (ZERO ALTERATIONS ALLOWED): Keep the EXACT view side ({side_word}), 0° pose, 3D silhouette, waist-to-hip-to-leg proportions, color hue, prints, pockets, trims, flatlock seams, and EVERY brand logo/plaque/label (exact spelling, orientation, and position) 100% identical to IMAGE 1.\n"
        "- TEXTURE INTEGRITY: Use frequency-separation logic — smooth ONLY low/mid-frequency wrinkle fold shadows while preserving crisp high-frequency knit/ribbed weave grain and stitch threads (never waxy plastic CGI) on pure #FFFFFF white."
    )


def build_agent7_iron_prompt(
    prev_verdict: Verdict,
    wrinkle_info: dict,
    garment_category: str,
    view_type: str = "front",
    color_info: dict = None,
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

    extra_band = ""
    if wrinkle_info and wrinkle_info.get("band_wrinkled"):
        if g_cat == "bottom":
            extra_band = "\n- PRIORITY BAND ALIGNMENT: Straighten and airbrush the waistband 100% flat and ripple-free while preserving its slim curved inner rim."
        elif g_cat == "sleeved_top":
            extra_band = "\n- PRIORITY HEM ALIGNMENT: Smooth all waviness along the lower torso and bottom hem while preserving subtle 3D curvature and downward sleeve drape."
        else:
            extra_band = "\n- PRIORITY UNDERBAND ALIGNMENT: Pull the bottom elastic underband 100% flat and smooth with zero puckering."

    color_note = ""
    if color_info and color_info.get("drift_detected") and not color_info.get("is_neutral_white"):
        dL = color_info.get("dL", 0)
        if dL <= -10.0:
            color_note = f"\n- EXPOSURE LIFT: Gently lift overall garment brightness slightly (currently dL={dL:.1f} dark) without shifting hue."

    return (
        f"AGENT #7 FINAL STEAMING, ALIGNMENT & FREQUENCY-SEPARATION RETOUCH ({side_label}):\n"
        f"TARGET ZONES TO IRON 100% SMOOTH: {spots}.{extra_band}{color_note}\n"
        "EXECUTION RULES:\n"
        "1. Paint out and blend EVERY dark wrinkle shadow, diagonal tension crease, fold trough, and wavy hem/band ripple in the target zones until the surface has one continuous, velvety, evenly lit 3D cylindrical studio gradient.\n"
        "2. Keep seams, waistband/hem edges, and silhouette clean, straight, and taut.\n"
        "3. STRICTLY LOCK everything else from IMAGE 1: exact 3D shape, proportions, sleeve/strap geometry, fabric color, fine knit/ribbed weave texture, pockets, trims, and EVERY brand logo/label/metallic plaque in its exact position and orientation.\n"
        "4. Output ONLY the retouched hollow garment floating on pure seamless #FFFFFF white."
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
        prev_verdict, wrinkle_info, garment_category, view_type=v_type, color_info=color_info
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