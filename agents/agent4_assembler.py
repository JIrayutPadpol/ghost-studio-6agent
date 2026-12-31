from config import ASSEMBLER_MODELS, ASSEMBLER_THINKING_BUDGET
from schemas import (
    PatternSpec,
    TextileSpec,
    LogoInventory,
    MasterTechPack,
    normalize_garment_category,
    normalize_view_type,
)
from core.genai_client import call_text_model, make_json_config, parse_json_response, Meter


def run_agent4_assembler(
    pattern: PatternSpec,
    textile: TextileSpec,
    logo: LogoInventory,
    view_type: str,
    garment_category: str,
    meter: Meter,
) -> MasterTechPack:
    """
    Agent #4: Garment Tech-Pack Assembler (Text-Only — ยึดจำนวนสายจากแผนก 1 เท่านั้น ห้ามดึงคำว่า double strap จากแผนกอื่น)
    """
    g_cat = normalize_garment_category(garment_category)
    v_type = normalize_view_type(view_type)
    is_back = (v_type == "back")
    view_label = "REAR / BACK VIEW (Input_Back)" if is_back else "FRONT VIEW (Input_Front)"

    if g_cat == "bottom":
        if is_back:
            pose_directive = (
                "STRICT REAR / BACK VIEW ONLY (Input_Back — NEVER flip to front): "
                "Molded tightly over a rigid, seamless, smooth fiberglass ghost-mannequin lower-body form at a strictly symmetrical 0° straight back view (identical left/right hip silhouette, horizontal 0° waistband, level leg hems — NEVER contrapposto or hip-popped), "
                "finished with high-end commercial frequency-separation studio retouching (Lululemon/Alo Yoga catalog finish). "
                "The entire rear waistband, hips, rear seat, center-back seam, inner thighs, and legs form ONE continuously smooth, velvety, evenly lit molded surface "
                "with soft broad cylindrical studio gradients only and a slim shaded inner waistband rim."
            )
        else:
            pose_directive = (
                "STRICT FRONT VIEW ONLY (Input_Front — NEVER flip to back): "
                "Molded tightly over a rigid, seamless, smooth fiberglass ghost-mannequin lower-body form at a strictly symmetrical 0° straight front view (identical left/right hip silhouette, horizontal 0° waistband, level leg hems — NEVER contrapposto or hip-popped), "
                "finished with high-end commercial frequency-separation studio retouching (Lululemon/Alo Yoga catalog finish). "
                "The entire front waistband, lower abdomen, hips, center rise, inner thighs, and legs form ONE continuously smooth, velvety, evenly lit molded surface "
                "with soft broad cylindrical studio gradients only and a slim shaded inner waistband rim."
            )
    elif g_cat == "sleeved_top":
        if is_back:
            pose_directive = (
                "STRICT REAR / BACK VIEW ONLY (Input_Back — NEVER flip to front): Sculpt onto an invisible standing REAR upper body at 0° straight back view: "
                "drape BOTH sleeves naturally DOWNWARD (~15-25° beside torso — NEVER splayed 45° sideways) with rounded 3D rear shoulder caps and shaded hollow cuff openings; "
                "steamed 100% smooth upper/mid back with zero horizontal fold lines, higher rear ribbed neckline with slim shaded inner rim only (no front neck label), and subtly curved 3D bottom hem."
            )
        else:
            pose_directive = (
                "STRICT FRONT VIEW ONLY (Input_Front — NEVER flip to back): Sculpt onto an invisible standing FRONT upper body at 0° straight front view: "
                "drape BOTH sleeves naturally DOWNWARD (~15-25° beside torso — NEVER splayed 45° sideways) with rounded 3D shoulder caps and shaded hollow cuff openings; "
                "steamed 100% smooth chest/torso with zero horizontal fold lines, hollow 3D front ribbed neckline showing inside-back tape/label verbatim, and subtly curved 3D bottom hem."
            )
    else:
        if is_back:
            pose_directive = (
                "STRICT REAR / BACK VIEW ONLY (Input_Back — NEVER flip to front or sculpt front bust cups): Stretch 100% drum-tight along every seam onto an invisible standing REAR athletic upper body at 0° straight back view: "
                "zero rear underband puckering, zero back creases, zero pressed-through front pad lumps, gently curved 3D bottom band, "
                "BOTH shoulder peaks level at the exact same horizontal height curving softly in 3D (true rear strap count, never duplicated), and ONLY a slim 4-6mm shaded curved rear neckline rim."
            )
        else:
            pose_directive = (
                "STRICT FRONT VIEW ONLY (Input_Front — NEVER flip to back): Stretch 100% drum-tight along every seam onto an invisible standing FRONT athletic upper body at 0° straight front view: "
                "zero front underband puckering, zero diagonal chest creases, zero pressed-through pad lumps, gently curved 3D bottom band, "
                "BOTH shoulder peaks level at the exact same horizontal height curving softly in 3D (true front strap count, never duplicated), and realistic hollow front neckline showing inside-back lining."
            )

    prompt = f"""You are Agent #4: Senior Garment Tech-Pack Assembler ({view_label} | Category: {g_cat.upper()}).
Synthesize the 3 specialist department reports below into ONE clean, non-contradictory production brief for Agent #5 (Studio Photographer).
AUTHORITY RULES (ZERO CONTRADICTIONS):
- Lock strictly to {view_label} — NEVER mix front anatomy terms into a back brief or back anatomy terms into a front brief.
- Dept 1 (Pattern) is the SOLE authority on strap count & cut. IGNORE any strap count mentioned by Dept 2. If Dept 1 indicates 1 anchor point on a side, NEVER write "double strap" or "double strand" anywhere in your output!
- Dept 2 (Textile) is the SOLE authority on colors & fabric weave.
- Dept 3 (Logo) is the SOLE authority on brand logos & text.
Do NOT repeat camera brand specs (already locked in Photographer's system prompt). Write strictly in concrete, positive photography directions.

[DEPT 1 — PATTERN & SEAMS (SOLE AUTHORITY ON STRAPS/CUT)]
- Garment: {pattern.garment_type} ({pattern.fit_type}, Asymmetrical={pattern.is_asymmetrical_cut})
- Straps/Sleeves: {pattern.strap_or_sleeve_spec}
- Structure: {pattern.structural_details}
- Wrinkles to Eliminate: {pattern.wrinkle_hotspots}

[DEPT 2 — COLOR & TEXTILE (SOLE AUTHORITY ON COLOR/FABRIC)]
- Fabric: {textile.fabric_type} (White/OffWhite={textile.is_white_or_offwhite})
- Base Color: {textile.base_color_spec}
- Trims/Stitches/Lining Colors: {textile.trim_and_stitch_colors}
- Color Trap: {textile.color_traps_to_avoid}

[DEPT 3 — BRAND & LOGO INVENTORY (SOLE AUTHORITY ON LOGOS)]
- Has Logo: {logo.has_any_logo} | Micro-Text (4K): {logo.has_micro_text}
- Logos: {logo.logo_entries}
- Subtle Marks Warning: {logo.subtle_marks_warning}

MANDATORY 3D POSE & VIEW-LOCK DIRECTIVE:
{pose_directive}

Return concise JSON:
1. garment_spec: Single-paragraph unified blueprint (max 95 words) starting with "{v_type.upper()} {g_cat.upper()}:" summarizing cut & exact strap count (strictly per Dept 1), Viewer's Left vs Right details, fabric, colors, trims/stitching, lining, and logos.
2. studio_brief: ONE tight, positive shooting brief (115-145 words) starting explicitly with "STRICT {v_type.upper()} VIEW:" and combining:
   (a) Exact symmetrical 0° {v_type.upper()} 3D pose, exact strap/sleeve geometry (strictly per Dept 1), and an impeccably pressed, airbrushed, seamless catalog-retouched surface (do NOT list raw wrinkle defects for bottoms — describe ONLY the smooth, velvety molded final surface);
   (b) Exact fabric weave/ribbed grain, colors, stitch colors, trims, and inner lining (respecting white/off-white studio exposure if applicable);
   (c) Exact 1:1 reproduction of EVERY logo/mark/orientation/micro-subtext from Dept 3 (or preserving any subtle visible mark without erasing);
   (d) Empty hollow garment floating alone on pure #FFFFFF white (remove only dangling paper hangtags)."""

    resp, used_model = call_text_model(
        [prompt],
        config=make_json_config(MasterTechPack, temperature=0.1, thinking_budget=ASSEMBLER_THINKING_BUDGET),
        models=ASSEMBLER_MODELS,
        step_label=f"{v_type}_agent4_assembler",
    )
    meter.add_text(resp, f"{v_type}_agent4_assembler", model=used_model)
    return parse_json_response(resp, MasterTechPack)