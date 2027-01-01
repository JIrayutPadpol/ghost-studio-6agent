from config import PRO_VISION_MODELS, QA_THINKING_BUDGET
from schemas import (
    PatternSpec,
    TextileSpec,
    LogoInventory,
    MasterTechPack,
    Verdict,
    normalize_garment_category,
    normalize_view_type,
)
from agents.rules import BRAND_TYPOGRAPHY_RULES, build_category_rules
from core.genai_client import call_text_model, make_json_config, parse_json_response, Meter


def run_agent6_qa(
    board_part,
    pattern: PatternSpec,
    textile: TextileSpec,
    logo: LogoInventory,
    tech_pack: MasterTechPack,
    view_type: str,
    garment_category: str,
    color_telemetry: str,
    wrinkle_telemetry: str,
    meter: Meter,
) -> Verdict:
    """Agent #6: Chief QA Supervisor — ตรวจล็อกหน้า/หลัง + นับจุดเย็บสายจากภาพดิบ LEFT เอง + ชี้พิกัดรอยยับจริงทีละจุด"""
    v_type = normalize_view_type(view_type)
    is_back = (v_type == "back")
    g_cat = normalize_garment_category(garment_category)
    role_desc = "REAR / BACK VIEW (Input_Back)" if is_back else "FRONT VIEW (Input_Front)"
    cat_rules = build_category_rules(g_cat, view_type=v_type)

    asym_note = (
        "Intentional asymmetry in LEFT — preserve exact Viewer's Left vs Viewer's Right cut/pocket/trim/slit/seam and strap count, BUT both shoulder peaks must sit at the same level height."
        if pattern.is_asymmetrical_cut else
        "Left and right sides must match symmetrically at 0°."
    )

    view_flip_rule = (
        "MANDATORY VIEW-SIDE AUDIT (STRICT BACK VIEW — Input_Back):\n"
        "- Verify RIGHT is unmistakably the REAR / BACK view matching LEFT! If RIGHT flipped into a FRONT view, invented protruding front bust/chest cups, dropped the rear neckline low to show a front inner collar/label, or invented a front fly/front-crotch contour -> set `view_side_match=false`, `alignment_symmetry_pts <= 6`, `anatomy_3d_depth_pts <= 6`, `critical_defect=true`!"
        if is_back else
        "MANDATORY VIEW-SIDE AUDIT (STRICT FRONT VIEW — Input_Front):\n"
        "- Verify RIGHT is unmistakably the FRONT view matching LEFT! If RIGHT flipped into a REAR/BACK view, closed off the front neckline high like a back view, or invented rear glute/yoke contours not in LEFT -> set `view_side_match=false`, `alignment_symmetry_pts <= 6`, `anatomy_3d_depth_pts <= 6`, `critical_defect=true`!"
    )

    if g_cat == "bottom":
        zone_a_rule = (
            f"Zoom Pair 1 ({v_type.upper()} WAISTBAND / INNER RIM / WAISTBAND LOGO): "
            "(1) WAISTBAND STRETCH CHECK (STRICT): Waistband MUST be stretched 100% taut and smooth! If visible diagonal/horizontal wrinkles or ripples remain on the waistband (especially if WrinkleTelemetry flags BAND_WRINKLE_DETECTED) -> MUST FAIL (anatomy_3d_depth_pts <= 16, critical_defect=true) AND pinpoint the exact side (Viewer's Left / Center / Viewer's Right) in `wrinkle_locations_seen`! "
            "(2) Slim curved shaded inner rim matching LEFT color, AND check LEFT independently for ANY waistband/pocket logo."
        )
        pose_rule = (
            f"Straight 0° eye-level {role_desc}: center seam strictly vertical 50/50, waistband strictly horizontal (0° tilt), BOTH hips identical left/right symmetry, and BOTH legs straight/equal width and exact same Y-level at hems. "
            "3/4 turn, hip-popped/weight-shifted contrapposto stance (one hip jutting out, tilted waistband, or one leg hem higher than the other — especially if Telemetry flags POSE_TWISTED_DETECTED), flipped front/back, or splayed flat-lay legs -> MUST FAIL (alignment_symmetry_pts <= 10, critical_defect=true)!"
        )
        wrinkle_zones_hint = (
            "rear waistband (left/center/right), upper glutes, center-back seam, under-glutes, inner thighs, backs of knees, leg hems"
            if is_back else
            "front waistband (left/center/right), lower abdomen, front hips, crotch/front-rise, inner thighs, knees, leg hems"
        )
        kill_switch = (
            "BOTTOMS KILL-SWITCH: Flat 2D cutout (splayed V-legs, un-opened flat waistband) -> score <= 7, critical_defect=true. "
            "Visible waistband ripples OR dark crotch/inner-thigh/under-glute crease troughs (even on ribbed fabric — fine rib weave is good, folded creases are NOT!) -> score <= 16, critical_defect=true!"
        )
    elif g_cat == "sleeved_top":
        zone_a_rule = (
            f"Zoom Pair 1 ({v_type.upper()} shoulders/sleeves/collar/inner rim/neck tape/back plaque): "
            "(1) 3D SLEEVE DRAPE CHECK: Rounded 3D shoulders at level height; BOTH sleeves MUST drape naturally DOWNWARD (~15-25° beside torso) with cylindrical volume and shaded hollow cuff openings — NOT splayed sideways at 40-50°! "
            + (
                "(2) Higher rear ribbed neckline with ONLY a slim shaded inner rim (no front inner collar/label) and exact upper-back metallic plaque/print matching LEFT."
                if is_back else
                "(2) Hollow 3D front ribbed neckline showing exact inner neck tape and woven label matching LEFT."
            )
        )
        pose_rule = (
            f"Straight 0° eye-level {role_desc}: centerline centered, shoulders & sleeve hems symmetrical and level, downward-draped sleeves at equal depth. 3/4 turn, flipped front/back, or mirroring -> score <= 8, critical_defect=true."
        )
        wrinkle_zones_hint = (
            "upper back, shoulder blades, mid-back horizontal fold line, left/right sleeves, sleeve cuffs, lower back hem"
            if is_back else
            "upper chest, mid-chest horizontal fold line, stomach, left/right sleeves, sleeve cuffs, front bottom hem"
        )
        kill_switch = (
            "SLEEVED TOP KILL-SWITCH: Splayed 35-50° flat-lay T-shape sleeves (especially if Telemetry flags FLAT_2D_SLEEVES_DETECTED — sleeves MUST drape steeply downward ~10-20° beside torso!), flat squashed cuffs, ruler-straight 2D bottom hem, OR horizontal fold crease across chest/mid-back -> MUST FAIL (anatomy_3d_depth_pts <= 8, critical_defect=true) even if fabric is smooth!"
        )
    elif is_back:
        zone_a_rule = (
            "Zoom Pair 1 (full shoulders/rear straps/rear neckline rim): "
            "(1) INDEPENDENT RAW-LEFT REAR STRAP COUNT CHECK: Count distinct anchor points sewn to the REAR neckline edge in LEFT yourself (do NOT blindly assume 'double strap' if a single flat-lay strap is merely folded flat!). "
            "One single thin strap forming ONE clean 3D shoulder arch (`∩`) is physically natural and PASSABLE — FAIL (<= 8, Pat <= 10, critical=true) ONLY if duplicated into TWO separate straps/2 parallel loops, left X-twisted, cut flat 2D, or unequal shoulder heights! "
            "(2) Slim 4-6mm shaded curved inner rear neckline rim (FAIL <= 7 if paper-flat 2D or tall inner front panel rises above back neckline)."
        )
        pose_rule = (
            f"Straight 0° eye-level {role_desc}: centerline centered, shoulder peaks and hem level, both edges at equal depth. 3/4 sideways turn, flipped to front view, or mirroring -> score <= 8, critical_defect=true."
        )
        wrinkle_zones_hint = "rear straps, upper back, mid-back, rear side seams, rear elastic underband (left/center/right)"
        kill_switch = (
            "BACK-VIEW KILL-SWITCH: Flipped to front view / protruding front bust cups, visible circular pressed-through front bra-pad lumps/impressions on the back panel, "
            "flat 2D straight-cut shoulder tops (lacking 3D arch), tilted/uneven bottom hem, or ruler-straight flat 2D bottom band -> MUST FAIL (anatomy_3d_depth_pts <= 8, critical_defect=true)! "
            "Flat-lay creases or rear underband puckering -> score <= 12, critical_defect=true!"
        )
    else:
        zone_a_rule = (
            "Zoom Pair 1 (full shoulders/front straps/front neckline/inner lining/label): "
            "(1) INDEPENDENT RAW-LEFT FRONT STRAP COUNT & 3D ARCH CHECK: Count separate anchor points sewn to the FRONT neckline edge in LEFT yourself! "
            "On a flat-lay photo, ONE single thin strap folded flat often shows its front and back halves together — that is STILL ONE STRAP (1 front anchor)! "
            "If LEFT has 1 front anchor on a side, RIGHT MUST show ONE single continuous strap arching smoothly over the invisible shoulder (`∩`) — NEVER ask for 'two strands' or 'double strap' unless LEFT literally has 2 separate front anchor points! "
            "FAIL (anatomy_3d_depth_pts <= 8, pattern_logo_fidelity_pts <= 10, critical_defect=true) if RIGHT created extra parallel loops/straps, left an X-twist, left unequal shoulder peak heights, cut a wide strap top flat 2D, or made straps overly tall (> ~38% body height without matching LEFT). "
            "(2) Inside-back lining color/shape and any inner label must match LEFT with realistic hollow 3D depth."
        )
        pose_rule = (
            f"Straight 0° eye-level {role_desc}: centerline centered, shoulder peaks & hem level (respecting intentional asymmetry), equal left/right depth. 3/4 turn, flipped to back view, or mirroring -> score <= 8, critical_defect=true."
        )
        wrinkle_zones_hint = "front straps, neckline edge, left/right chest panels, center bust/sternum, side seams, front elastic underband (left/center/right)"
        kill_switch = (
            "FRONT-VIEW KILL-SWITCH: Flat 2D cutout (ruler-straight bottom band, flat-cut wide strap top) OR visible wrinkling/puckering along the underband seam or wavy chest stripes -> score <= 14 (<= 7 if flat 2D), critical_defect=true!"
        )

    instruction = f"""You are Agent #6: Chief Luxury E-Commerce QA Supervisor ({role_desc} | Category: {g_cat.upper()}, Phase One 150MP standard).
Compare RIGHT (generated studio photo) directly against LEFT (ORIGINAL RAW garment photo) on the inspection board:
- TOP: full side-by-side. BOTTOM: 3 zoom pairs (Zone A = waistband/shoulders/straps/sleeves/collar, Zone B = body/hips/pockets/print/smoothness, Zone C = hem/underband/legs/brand-patch).

{view_flip_rule}

[CHECKLIST FROM DESIGN DEPARTMENTS]
- Unified Spec: {tech_pack.garment_spec}
- Dept 1 (Pattern/Straps/Wrinkles): {pattern.strap_or_sleeve_spec} | Details: {pattern.structural_details} | Hotspots: {pattern.wrinkle_hotspots}
- Dept 2 (Color/Textile): {textile.fabric_type} (White/OffWhite={textile.is_white_or_offwhite}) | {textile.base_color_spec} | Trims/Stitches: {textile.trim_and_stitch_colors}
- Dept 3 (Logo Inspector — ALSO VERIFY INDEPENDENTLY AGAINST LEFT!): {logo.logo_entries} | Subtle Alert: {logo.subtle_marks_warning}
- Symmetry: {asym_note}
- Color Telemetry (ADVISORY ONLY): {color_telemetry or "N/A"}
- Objective Wrinkle & Band Telemetry (ADVISORY — note: high-contrast color-block/graphic print borders can inflate telemetry even when smooth; ALWAYS verify with your own eyes!): {wrinkle_telemetry or "N/A"}

{BRAND_TYPOGRAPHY_RULES}
{cat_rules}
{kill_switch}

INDEPENDENT RAW-LEFT LOGO & MARK AUDIT (NEVER LET A MISSING LOGO PASS!):
- Independently scan EVERY inch of LEFT (top view + all 3 zoom pairs: waistband, pockets, hips, thighs, hems, chest, back collar) for ANY visible brand logo, subtle tonal print, silicone icon, metallic bar/plaque, or tag!
- POSITION & ORIENTATION AUDIT: Compare exact vertical/horizontal placement relative to the nearest seam/collar/hem between LEFT and RIGHT (e.g., if a metallic bar/plaque sits 1-2 cm below the back collar seam in LEFT, it MUST NOT drift lower onto the upper/mid back in RIGHT!). If LEFT has ANY visible logo/mark/plaque that is MISSING, ERASED, SHIFTED/MISPLACED (too high/low/off-center vs LEFT), WRONG ORIENTATION (flipped upside-down or auto-corrected right-side up when LEFT is intentionally inverted), or GARBLED in RIGHT -> score `pattern_logo_fidelity_pts <= 8`, `critical_defect=true`, and specify its exact location & distance from seam/collar in `surgical_fix_command`!
- For tiny 3-5px micro-engraving inside a 2cm metal bar, tiny repeating neck tape, OR tiny secondary size sub-tags inside the inner back collar (e.g., 'S', 'M', 'MEDIUM'): require crisp shape/color/placement matching LEFT without dropping `pattern_logo_fidelity_pts` below 22 solely over sub-pixel softness on that tiny secondary size word when the main brand logo and garment design match cleanly.

COLOR CALIBRATION (VISUAL JUDGMENT FIRST — DO NOT PENALIZE 3D SHADOWS):
- WHITE / OFF-WHITE GARMENTS: Clean bright studio white/off-white (L*~88-95) on #FFFFFF is CORRECT even if raw indoor photo LEFT looked dim/greyish (NEVER darken white into grey!).
- COLORED GARMENTS: Realistic 3D cylindrical studio shading naturally lowers average L* (`dL` around -10 to -16) compared to a flat-lit raw photo — DO NOT fail color (`<= 14`) just because `dL` is negative if the midtone hue/family visually matches LEFT! Score 21-25 for faithful hue with natural 3D depth; fail color (`<= 14, critical_defect=true`) ONLY when the actual hue shifts to a different color (e.g., brown turning grey/red, yellow turning green, purple turning navy).

PINPOINT WRINKLE & TAUTNESS AUDIT (EYES FIRST + TELEMETRY CROSS-CHECK):
- Visually inspect RIGHT across all relevant zones ({wrinkle_zones_hint}) AND cross-check `Objective Wrinkle & Band Telemetry`!
- List EVERY visible crease, fold trough, ripple, wave, puckered seam, or pressed-through lump in `wrinkle_locations_seen` using exact Viewer's Left / Center / Viewer's Right coordinates (e.g., "Viewer's Left waistband: 2 diagonal ripples; center crotch: V-shaped crease; Viewer's Right hem: slight horizontal wave"). Write "NONE — 100% smooth" ONLY when visually spotless.
- If ANY real wrinkle/ripple/fold trough is visually seen in RIGHT (especially if `BAND_WRINKLE_DETECTED`, `CROTCH_GLUTE_WRINKLE_DETECTED`, or `BODY_WRINKLE_DETECTED` triggers — pay EXTRA close attention to the under-glute / crotch vertex / inner-thigh fold zone!) -> MUST FAIL (`anatomy_3d_depth_pts <= 16, critical_defect=true`) AND include the exact pinpoint smoothing instruction in `surgical_fix_command`!
- On ribbed knit fabric: uniform fine parallel rib texture is GOOD, but folded diagonal/horizontal creases on the waistband or dark crotch/under-glute crease troughs are REAL WRINKLES and MUST FAIL (`<= 16, critical_defect=true`)!
- If `PLASTIC_CGI_WARNING` triggers on a COLORED/DARK garment AND surface visually looks waxy plastic lacking weave/stitch grain -> FAIL (`<= 11, critical_defect=true`). NEVER fail a bright WHITE/OFF-WHITE smooth cotton garment OR smooth satin nylon-spandex activewear solely for `PLASTIC_CGI_WARNING` if its 3D form, sleeves, and seams look clean!

Score strictly using 4 checks:
1. alignment_symmetry_pts (0-25): {pose_rule}
2. anatomy_3d_depth_pts (0-25): True worn 3D {v_type.upper()} volume + 100% taut wrinkle-free surface + 150MP weave/stitch realism.
   - <= 8 (`critical_defect=true`): Flipped front/back anatomy, 2D flat-lay cutout, splayed 40-50° sleeves, horizontal mid-back/chest fold, duplicated double straps, pressed-through cup lumps, flat 2D cut shoulder tops, or tall rear inner front wall.
   - 14-18 (`critical_defect=true`): Good 3D form, BUT visible wrinkles/ripples remain on waistband/underband, crotch, inner thighs, under-glutes, chest/back, or seams.
   - 22-25 (`critical_defect=false`): Truly stretched drum-tight 3D studio packshot with smooth taut surface, zero fold creases, and crisp 150MP textile grain.
   - Zone A: {zone_a_rule}
3. pattern_logo_fidelity_pts (0-25): Independent LEFT-vs-RIGHT logo audit + exact cut, seams, pockets, trims, stitch colors, strap count, inner lining, AND visually faithful color.
   - Missing/erased/garbled/flipped logo -> <= 8, `critical_defect=true`.
   - Wrong strap count, missing pocket/trim, wrong stitch/lining color -> <= 10, `critical_defect=true`.
   - Clear visual color shift -> <= 14, `critical_defect=true`.
4. clean_white_studio_pts (0-25): Pure seamless #FFFFFF outside garment. Any person/mannequin/studio gear/hanger/paper hangtag -> <= 4, `critical_defect=true`. Floating drop shadow -> <= 12, `critical_defect=true`.

Return JSON:
1. alignment_symmetry_pts (0-25)
2. anatomy_3d_depth_pts (0-25)
3. pattern_logo_fidelity_pts (0-25)
4. clean_white_studio_pts (0-25)
5. critical_defect (bool)
6. view_side_match (bool — true ONLY if RIGHT matches {v_type.upper()} view of LEFT; false if flipped to opposite side)
7. zone_collar_neck_tag ("PASS:" or "FAIL:" + waistband stretch / strap count / sleeve drape / collar & inner rim finding)
8. zone_straps_symmetry ("PASS:" or "FAIL:" + 0° pose, {v_type.upper()} anatomy check, 3D volume, hem curvature & tautness check)
9. zone_logo_typography ("PASS:" or "FAIL:" + independent LEFT-vs-RIGHT logo/mark audit + visual color & 150MP texture)
10. wrinkle_locations_seen (Exact Viewer's Left/Center/Right list of every visible wrinkle/ripple/pucker in RIGHT, or "NONE — 100% smooth")
11. locked_elements_to_keep (approved elements not to alter)
12. problems (concise defect list)
13. surgical_fix_command (1-3 concrete positive fixes naming exact zones, pinpointed wrinkles to iron smooth, and any missing logos, or "None — approved for studio delivery.")"""

    resp, used_model = call_text_model(
        [board_part, instruction],
        config=make_json_config(Verdict, temperature=0.05, thinking_budget=QA_THINKING_BUDGET),
        models=PRO_VISION_MODELS,
        step_label=f"{v_type}_agent6_qa",
    )
    meter.add_text(resp, f"{v_type}_agent6_qa", model=used_model)
    return parse_json_response(resp, Verdict)