from config import SPECIALIST_FAST_MODELS, SPECIALIST_THINKING_BUDGET
from schemas import PatternSpec, normalize_garment_category, normalize_view_type
from core.genai_client import call_text_model, make_json_config, parse_json_response, Meter


def run_agent1_pattern(plan_part, detail_part, view_type: str, garment_category: str, meter: Meter) -> PatternSpec:
    """Agent #1: Pattern, Seam, Strap & Wrinkle Analyst (แผนกแพทเทิร์นและโครงสร้าง — ห้ามเขียนคำว่า double strand สำหรับสายเดี่ยว)"""
    g_cat = normalize_garment_category(garment_category)
    v_type = normalize_view_type(view_type)
    is_back = (v_type == "back")
    view_label = "REAR / BACK (from Input_Back)" if is_back else "FRONT (from Input_Front)"

    if g_cat == "sleeveless_top":
        edge_name = "REAR/BACK" if is_back else "FRONT"
        strap_q = (
            f"Zoom into Zone A of IMAGE 2 and count EXACT distinct strap anchor points sewn to the {edge_name} neckline edge on Viewer's Left vs Viewer's Right. "
            f"CRITICAL ANTI-DUPLICATION RULE: On a flat-lay table photo, ONE single thin strap folded flat often shows both its front half and rear half side-by-side or in an X-shape — that is STILL ONLY ONE STRAP! "
            f"If a side has ONLY 1 {edge_name.lower()} anchor point, you MUST write strictly: 'ONE single continuous thin strap (1 {edge_name.lower()} anchor arching cleanly over the shoulder in 3D)' — "
            f"NEVER write the words 'double strand', 'double strap', 'two strands', or 'looping back' for a 1-anchor strap! "
            f"Write 'two straps' ONLY if you literally see TWO separate anchor points sewn at two different spots on the {edge_name} edge. "
            "Command BOTH shoulder peaks to align at the EXACT SAME horizontal Y-height curving smoothly in 3D."
        )
    elif g_cat == "sleeved_top":
        strap_q = (
            f"Describe {v_type} sleeve length/cut (short/boxy/drop-shoulder/long) and command re-draping BOTH sleeves naturally downward (~15-25° beside torso) with hollow shaded cuff openings."
        )
    else:
        strap_q = f"N/A — {v_type} bottoms (waistband + legs)."

    wrinkle_examples = (
        "rear waistband ripples, under-glute/inner-thigh creases, upper/mid-back fold lines, rear underband puckering, or splayed 2D edges"
        if is_back else
        "front waistband ripples, crotch/inner-thigh creases, chest/stomach horizontal fold lines, front underband puckering, pressed-through pad lumps, or splayed 2D edges"
    )

    prompt = f"""You are Agent #1: Master Apparel Pattern & Seam Analyst ({view_label} | Category: {g_cat.upper()}).
SOURCE FOLDER LOCK: This photograph comes from Input_{v_type.capitalize()} and MUST be analyzed and sculpted strictly as the {v_type.upper()} VIEW (NEVER describe or convert it into the opposite side!).
Inputs: IMAGE 1 (full upright garment), IMAGE 2 (3-zone high-res detail strip).
Focus EXCLUSIVELY on garment cut, seams, straps/sleeves, pockets, slits, and wrinkle zones (ignore logos and detailed color naming — other specialists handle those).
Always refer to sides as "Viewer's Left" and "Viewer's Right".

Return concise JSON:
1. garment_type: Exact apparel type & side (e.g., "{v_type} view of asymmetrical sports bra", "{v_type} view of ribbed high-waisted biker shorts", "{v_type} view of cropped boxy short-sleeve tee").
2. fit_type: Strictly "fitted_compression" (activewear bras, leggings, biker shorts, fitted tanks) OR "relaxed_structured" (boxy/relaxed tees, shirts, jackets).
3. is_asymmetrical_cut: Boolean — true ONLY if Viewer's Left and Viewer's Right differ intentionally in cut, strap width, diagonal seam/slit, single-side pocket, or asymmetrical color-blocking.
4. is_asymmetrical_silhouette: Boolean — true ONLY if the OUTER SHAPE/SILHOUETTE differs left-to-right (e.g., one-shoulder strap, slanted hem, single protruding cargo pocket); false if only trim/panel colors differ on a symmetrical cut.
5. has_intentional_structure: Boolean — true ONLY if the garment has intentional 3D repeating folds/baffles by design (e.g., knife pleats, quilted puffer baffles, smocking, ruching, gathers, ruffled tiers).
6. strap_or_sleeve_spec: {strap_q}
7. structural_details: Max 55 words detailing Viewer's Left vs Right seams, {v_type} neckline/collar height, waistband/underband structure, drop-in pockets, rear yoke/scrunch/clasp (if back), hem slits, and inner rim/lining shape. Ignore removable paper hangtags.
8. wrinkle_hotspots: List EVERY exact zone in IMAGE 1 that shows {wrinkle_examples} that MUST be pulled 100% smooth and taut (specify Viewer's Left / Center / Viewer's Right)."""

    resp, used_model = call_text_model(
        [plan_part, detail_part, prompt],
        config=make_json_config(PatternSpec, temperature=0.1, thinking_budget=SPECIALIST_THINKING_BUDGET),
        models=SPECIALIST_FAST_MODELS,
        step_label=f"{v_type}_agent1_pattern",
    )
    meter.add_text(resp, f"{v_type}_agent1_pattern", model=used_model)
    return parse_json_response(resp, PatternSpec)