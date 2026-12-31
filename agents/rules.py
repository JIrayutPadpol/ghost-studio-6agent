from schemas import normalize_garment_category, normalize_view_type

BRAND_TYPOGRAPHY_RULES = (
    "MANDATORY 1:1 BRAND LOGO, PATCH & MARK LOCK (NEVER ERASE OR SHIFT ANY LOGO):\n"
    "- Reproduce EVERY visible brand logo, wordmark, subtle tonal/matte print, silicone/rubber patch, metallic bar/plaque, embroidery, inner neck tape, and woven tag verbatim from IMAGE 1 & IMAGE 2.\n"
    "- BITMAP ORIENTATION LOCK: For intentionally 180° inverted/upside-down or stylized graphics, copy the exact visual letterforms and orientation verbatim as a 1:1 bitmap from IMAGE 1 & IMAGE 2 — NEVER re-typeset or auto-correct them right-side up!\n"
    "- EXACT SEAM-ANCHORED PLACEMENT LOCK: Preserve exact vertical and horizontal distance from the nearest seam, collar, or hem (e.g., if a metal plaque sits directly 1-2 cm below the back collar seam in IMAGE 1, keep that exact 1-2 cm gap — NEVER let it drift lower onto the upper/mid back!).\n"
    "- Lock exact spelling, color/metallic finish, borders, stitching, micro-subtext, and scale (including side-edge partial wrap-around prints)."
)

STUDIO_CAMERA_LIGHTING_SPEC = (
    "STUDIO CAMERA & LIGHTING (Phase One XF IQ4 150MP + 120mm Macro f/11, ISO 50; Profoto overhead octabox + feathered side strip softboxes — NEVER render physical studio gear):\n"
    "- Broad, continuous smooth cylindrical 3D wrap-around light falloff from bright center to shaded outer edges, pure uniform #FFFFFF white background, crisp 150MP microscopic weave/knit/ribbed yarn grain and stitch threads (never waxy CGI).\n"
    "- Exact true garment color, undertone, and saturation (for white/off-white photographed in dim room light, render crisp clean studio white/off-white on #FFFFFF — never muddy grey)."
)


def build_view_lock_rule(view_type: str, garment_category: str) -> str:
    """ล็อกฝั่งหน้า/หลังให้ขาดจากกันตามโฟลเดอร์ต้นทาง (Input_Front vs Input_Back) ห้ามโมเดลเผลอพลิกด้าน"""
    v_type = normalize_view_type(view_type)
    g_cat = normalize_garment_category(garment_category)

    if v_type == "back":
        if g_cat == "bottom":
            anatomy = (
                "Sculpt strictly for the REAR / BACK of a standing athletic lower body (smooth rounded glutes, rear waistband, rear hamstrings, and rear calves). "
                "NEVER turn into a front view, NEVER invent a front fly, front rise contour, or front-facing waistband dip."
            )
        elif g_cat == "sleeved_top":
            anatomy = (
                "Sculpt strictly for the REAR / BACK of a standing upper body (smooth upper back, shoulder blades, and higher rear neckline with ONLY a slim 4-6mm shaded curved inner collar rim). "
                "NEVER flip into a front view, NEVER invent front bust/chest volume, NEVER drop the collar low in front, and NEVER show a tall front inner-collar panel or front neck label."
            )
        else:
            anatomy = (
                "Sculpt strictly for the REAR / BACK of a standing athletic torso (flat/gently contoured upper back, rear strap/racerback/crossback geometry, and a slim 4-6mm shaded curved inner rear neckline rim). "
                "NEVER flip into a front view, NEVER sculpt protruding front bust/chest cups, NEVER show pressed-through front bra pad lumps, and NEVER let a tall inner front panel rise above the rear neckline."
            )
        return (
            "MANDATORY VIEW LOCK — STRICT REAR / BACK VIEW ONLY (SOURCE FOLDER: Input_Back):\n"
            f"- {anatomy}\n"
            "- Keep Viewer's Left and Viewer's Right IDENTICAL to IMAGE 1 (no horizontal mirroring)."
        )

    if g_cat == "bottom":
        anatomy = (
            "Sculpt strictly for the FRONT of a standing athletic lower body (smooth flat lower abdomen, taut front waistband, smooth front rise/hip contour, and front thighs). "
            "NEVER turn into a rear glute view or invent rear yoke/pocket seams not in IMAGE 1."
        )
    elif g_cat == "sleeved_top":
        anatomy = (
            "Sculpt strictly for the FRONT of a standing upper body (natural front chest/torso contour, hollow 3D front neckline clearly revealing the shaded inside-back collar/neck tape/woven label if visible in IMAGE 1). "
            "NEVER flip into a back view or close off the front neckline high like a back view."
        )
    else:
        anatomy = (
            "Sculpt strictly for the FRONT of a standing athletic upper body (smooth natural front chest/bust contour with zero lumpy pads, front neckline opening showing the shaded inside-back lining/strap rim verbatim from IMAGE 1). "
            "NEVER flip into a back view."
        )
    return (
        "MANDATORY VIEW LOCK — STRICT FRONT VIEW ONLY (SOURCE FOLDER: Input_Front):\n"
        f"- {anatomy}\n"
        "- Keep Viewer's Left and Viewer's Right IDENTICAL to IMAGE 1 (no horizontal mirroring)."
    )


def build_category_rules(garment_category: str, view_type: str = "front") -> str:
    """โหลดเฉพาะกฎของหมวดสินค้า + กฎกายวิภาค FRONT/BACK ที่ตรงกับโฟลเดอร์จริง (ไม่มีคำว่า chest/front ปนใน BACK)"""
    g_cat = normalize_garment_category(garment_category)
    v_type = normalize_view_type(view_type)
    view_lock = build_view_lock_rule(v_type, g_cat)

    if g_cat == "bottom":
        if v_type == "back":
            specific = (
                "BACK BOTTOMS 3D RIGID-MANNEQUIN FIT (EXACT PROPORTIONS + ZERO SEAT/UNDER-GLUTE CREASES):\n"
                "- PROPORTION & SYMMETRY LOCK (CRITICAL): Preserve the EXACT original waist-to-hip width ratio and leg/inseam length from IMAGE 1. Stand strictly straight at 0° with identical left/right hip width, strictly horizontal waistband (0° tilt), and both leg hems at the exact same Y-level (NEVER hip-popped/twisted!).\n"
                "- RIGID FIBERGLASS MANNEQUIN FINISH (LULULEMON/ALO CATALOG STANDARD): Stretch 100% drum-tight over a rigid, seamless, smooth fiberglass ghost-mannequin shell so the rear waistband, hips, rear seat, center-back seam, and upper thighs form ONE uninterrupted, velvety-smooth molded surface.\n"
                "- ZERO UNDER-GLUTE OR INNER-THIGH FOLD SHADOWS: NEVER sculpt pinched under-glute creases, horizontal smile folds beneath the seat, or diagonal inner-thigh pull lines — render ONLY soft, broad, continuous cylindrical studio gradients with fine knit/rib texture.\n"
                "- Keep both legs straight, symmetrical, and level at hems; preserve every pocket, yoke seam, trim, stitch color, and EVERY visible rear logo/mark."
            )
        else:
            specific = (
                "FRONT BOTTOMS 3D RIGID-MANNEQUIN FIT (EXACT PROPORTIONS + ZERO CROTCH/WAISTBAND CREASES):\n"
                "- PROPORTION & SYMMETRY LOCK (CRITICAL): Preserve the EXACT original waist-to-hip width ratio and leg/inseam length from IMAGE 1. Stand strictly straight at 0° with identical left/right hip width, strictly horizontal waistband (0° tilt), and both leg hems at the exact same Y-level (NEVER hip-popped/twisted!).\n"
                "- RIGID FIBERGLASS MANNEQUIN FINISH (LULULEMON/ALO CATALOG STANDARD): Stretch 100% drum-tight over a rigid, seamless, smooth fiberglass ghost-mannequin shell so the front waistband, lower abdomen, hips, center rise, and upper thighs form ONE uninterrupted, velvety-smooth molded surface.\n"
                "- ZERO CROTCH OR INNER-THIGH FOLD SHADOWS: NEVER sculpt pinched V-shaped crotch folds, horizontal pull lines, or waistband ripples — render ONLY soft, broad, continuous cylindrical studio gradients with fine knit/rib texture.\n"
                "- Keep both legs straight, symmetrical, and level at hems; preserve every pocket, trim, stitch color, and EVERY visible front logo/mark."
            )
    elif g_cat == "sleeved_top":
        if v_type == "back":
            specific = (
                "BACK SLEEVED TOP 3D GHOST-MANNEQUIN DRAPING RULES (NEVER 2D FLAT-LAY T-SHAPE):\n"
                "- MANDATORY DOWNWARD SLEEVE DRAPE: Re-drape BOTH sleeves naturally DOWNWARD over invisible standing upper arms (~15-25° beside the torso — NEVER splayed straight out sideways at 40-50° like a table photo), with rounded 3D rear shoulder caps, cylindrical arm volume, and visible shaded hollow openings inside both sleeve cuffs.\n"
                "- STEAMED SMOOTH 3D BACK & HEM: Eliminate 100% of horizontal table fold lines across the upper/mid back; sculpt smooth cylindrical side-to-side rear shading, higher rear ribbed collar with only a slim shaded inner rim, exact upper-back metallic plaque/print verbatim, and a subtly curved 3D bottom hem."
            )
        else:
            specific = (
                "FRONT SLEEVED TOP 3D GHOST-MANNEQUIN DRAPING RULES (NEVER 2D FLAT-LAY T-SHAPE):\n"
                "- MANDATORY DOWNWARD SLEEVE DRAPE: Re-drape BOTH sleeves naturally DOWNWARD over invisible standing upper arms (~15-25° beside the torso — NEVER splayed straight out sideways at 40-50° like a table photo), with rounded 3D shoulder caps, cylindrical arm volume, and visible shaded hollow openings inside both sleeve cuffs.\n"
                "- STEAMED SMOOTH 3D FRONT TORSO & HEM: Eliminate 100% of horizontal table fold lines across the chest and stomach; sculpt smooth cylindrical side-to-side shading, hollow 3D front ribbed collar depth showing inner neck tape/woven label verbatim, and a subtly curved 3D bottom hem."
            )
    else:
        if v_type == "back":
            specific = (
                "BACK SLEEVELESS TOP / SPORTS BRA 3D & STRAP RULES (ZERO UNDERBAND PUCKERING, TRUE REAR STRAP COUNT):\n"
                "- SEAM-ALIGNED DRUM-TIGHT REAR TENSION: Pull the upper back, mid-back, rear stripes, and elastic rear underband 100% taut and straight along EVERY seam line — ZERO underband gathering/puckering, ZERO wavy stripes, ZERO diagonal back creases, ZERO pressed-through front pad lumps, and a gently curved 3D bottom band (not ruler-straight 2D).\n"
                "- TRUE REAR STRAP COUNT & NATURAL 3D SHOULDER ARCH: Count true straps strictly by separate anchor points sewn to the REAR/BACK neckline edge (1 rear anchor = ONE single continuous strap; NEVER duplicate a folded flat-lay strap into TWO separate rear straps / 2 parallel loops!). Both left and right shoulder peaks MUST sit at the EXACT SAME level horizontal Y-height, with wide straps curving softly forward in 3D (never cut flat 2D) and a slim 4-6mm shaded curved inner neckline rim."
            )
        else:
            specific = (
                "FRONT SLEEVELESS TOP / SPORTS BRA 3D & STRAP RULES (ZERO UNDERBAND PUCKERING, TRUE FRONT STRAP COUNT):\n"
                "- SEAM-ALIGNED DRUM-TIGHT FRONT TENSION: Pull the chest, bust panels, horizontal stripes, and elastic underband 100% taut and straight along EVERY seam line — ZERO underband gathering/puckering, ZERO wavy stripes, ZERO diagonal chest creases, ZERO pressed-through pad lumps, and a gently curved 3D bottom band (not ruler-straight 2D).\n"
                "- TRUE FRONT STRAP COUNT & NATURAL 3D SHOULDER ARCH: Count true straps strictly by separate anchor points sewn to the FRONT neckline edge (1 front anchor = ONE single continuous strap; NEVER duplicate a folded flat-lay strap into TWO separate front straps / 2 parallel loops!). One single thin strap rising from 1 front anchor and arching smoothly over the invisible shoulder to the back neckline (`∩`) is physically natural. Both left and right shoulder peaks MUST sit at the EXACT SAME level horizontal Y-height, with wide straps curving softly backward in 3D (never cut flat 2D)."
            )

    return (
        f"{view_lock}\n{STUDIO_CAMERA_LIGHTING_SPEC}\n{specific}\n"
        "- PURE #FFFFFF HOLLOW ISOLATION: Output ONLY the single empty hollow garment floating alone on flat uniform pure #FFFFFF white (no person, mannequin, hanger, paper hangtag, or drop shadow)."
    )