from config import SPECIALIST_FAST_MODELS, SPECIALIST_THINKING_BUDGET
from schemas import TextileSpec, normalize_garment_category, normalize_view_type
from core.genai_client import call_text_model, make_json_config, parse_json_response, Meter


def run_agent2_textile(plan_part, detail_part, view_type: str, garment_category: str, meter: Meter) -> TextileSpec:
    """Agent #2: Color, Undertone & Textile Specialist (แผนกสีและเนื้อผ้า — ห้ามระบุจำนวนสายเพื่อไม่ให้ก้าวก่ายแผนก 1)"""
    g_cat = normalize_garment_category(garment_category)
    v_type = normalize_view_type(view_type)
    view_label = "REAR / BACK VIEW (Input_Back)" if v_type == "back" else "FRONT VIEW (Input_Front)"

    prompt = f"""You are Agent #2: Master Textile & Color Calibration Specialist ({view_label} | Category: {g_cat.upper()}).
SOURCE FOLDER LOCK: This photograph comes from Input_{v_type.capitalize()} ({v_type.upper()} VIEW). Describe ONLY the visible {v_type.upper()} fabric, colors, trims, stitching, and inner rim/lining seen in IMAGE 1 & IMAGE 2.
STRICT BOUNDARY: Focus EXCLUSIVELY on fabric texture and colors. NEVER count or describe strap counts (NEVER write "double strap", "single strap", "two strands", etc.) and NEVER describe logo text — other specialists handle straps and logos.
Always refer to sides as "Viewer's Left" and "Viewer's Right".

Return concise JSON:
1. fabric_type: Exact material texture & finish (e.g., "matte 4-way stretch nylon-spandex", "fine vertical ribbed knit activewear", "midweight combed cotton jersey", "trompe-l'oeil printed stretch denim").
2. is_white_or_offwhite: Boolean — true if the main garment body is white, off-white, or pale cream.
3. is_busy_pattern_or_gloss: Boolean — true if the fabric has all-over dense camo/leopard/floral/tie-dye print, fine repeating pinstripes, plaid/tartan grid, polka dots, high-contrast 50/50 split panels, glossy patent leather/vinyl specular finish, metallic sequin/glitter, or sheer lace/mesh eyelets.
4. base_color_spec: Exact hue, warm/cool undertone, saturation, and Viewer's Left vs Right color-blocking, stripes, or print pattern. If white/off-white photographed in dim indoor room light, explicitly specify "crisp clean studio white/off-white on #FFFFFF (never muddy grey)".
5. trim_and_stitch_colors: COLORS ONLY (no strap counts!) — exact colors of strap/armhole/pocket/waistband trims, flatlock/coverstitch thread colors, and visible inner lining/inner waistband rim color.
6. color_traps_to_avoid: 1 short sentence naming the biggest color shift risk on #FFFFFF (e.g., "do not darken off-white into grey" or "keep muted dusty rose from shifting neon orange/coral")."""

    resp, used_model = call_text_model(
        [plan_part, detail_part, prompt],
        config=make_json_config(TextileSpec, temperature=0.1, thinking_budget=SPECIALIST_THINKING_BUDGET),
        models=SPECIALIST_FAST_MODELS,
        step_label=f"{v_type}_agent2_textile",
    )
    meter.add_text(resp, f"{v_type}_agent2_textile", model=used_model)
    return parse_json_response(resp, TextileSpec)