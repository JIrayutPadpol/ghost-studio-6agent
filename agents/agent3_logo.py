from config import PRO_VISION_MODELS, LOGO_THINKING_BUDGET
from schemas import LogoInventory, normalize_garment_category, normalize_view_type
from core.genai_client import call_text_model, make_json_config, parse_json_response, Meter


def run_agent3_logo(plan_part, detail_part, view_type: str, garment_category: str, meter: Meter) -> LogoInventory:
    """Agent #3: Dedicated Brand, Logo & Micro-Text Inspector (แผนกตรวจโลโก้เฉพาะทาง — แยกโซนสแกน FRONT/BACK)"""
    g_cat = normalize_garment_category(garment_category)
    v_type = normalize_view_type(view_type)
    is_back = (v_type == "back")
    view_label = "REAR / BACK VIEW (Input_Back)" if is_back else "FRONT VIEW (Input_Front)"

    scan_zones = (
        "- Center rear waistband & upper back below rear collar (check for small silicone icons, subtle tonal/matte heat-transfer prints, metallic double-bar plaques, woven tabs)\n"
        "- Rear pockets, hip edges, and outer-leg seams (check for partial wrap-around prints like 'UN' or 'B')\n"
        "- Mid-back graphics, rear underband patches, lower back hem, and lower rear legs"
        if is_back else
        "- Center front waistband, chest, and front underband (check for silicone/rubber patches, small tonal/matte heat-transfer prints, embroidery, woven tabs)\n"
        "- Side pockets, hip edges, and outer-leg seams (check for partial wrap-around prints like 'UN' or 'B')\n"
        "- Inside front neckline/collar opening (repeating inner neck tape like '<UNB>', woven size/brand tags like 'UNBOUND S'), lower hem, and lower legs"
    )

    prompt = f"""You are Agent #3: Dedicated Brand Identity & Micro-Typography Forensic Inspector ({view_label} | Category: {g_cat.upper()}).
SOURCE FOLDER LOCK: This photograph comes from Input_{v_type.capitalize()} ({v_type.upper()} VIEW). Report ONLY marks actually visible on this {v_type.upper()} side in IMAGE 1 & IMAGE 2 — NEVER invent marks from the opposite side.
Inputs: IMAGE 1 (full upright garment), IMAGE 2 (3-zone 640px high-resolution close-up strip: top waistband/collar/shoulders, middle body/hips/pockets, bottom underband/hem/legs).

YOUR ONLY JOB IN THIS PIPELINE IS TO FIND EVERY SINGLE BRAND MARK — NEVER MISS ONE!
Systematically scan EVERY square inch of IMAGE 1 and ALL 3 panels of IMAGE 2:
{scan_zones}
Ignore ONLY detachable dangling paper hangtags.

Return precise JSON:
1. has_any_logo: Boolean — true if ANY logo, wordmark, icon, patch, metallic plaque, subtle tonal print, neck tape, or woven tag is visible anywhere on the garment.
2. has_micro_text: Boolean — true if ANY mark contains tiny secondary micro-subtext (e.g., 'UNCONVENTIONAL', 'ACTIVE STREETWEAR', 'DRY & FAST', 'INTERESTING', 'COMFORTABLE'), repeating inner neck tape ('<UNB>'), small woven neck label, tiny engraved metallic plaque, OR small subtle tonal logo that benefits from 4K rendering. Set false if there are no logos OR only large bold letters.
3. logo_entries: Exhaustive entry for EVERY mark found: exact location (Viewer's Left/Right/Center) AND exact distance/anchoring relative to the nearest seam, collar, or hem (e.g., "immediately 1-2 cm below the back collar seam, NOT floating lower on the upper back"), material/finish, exact color/gradient, exact spelling letter-by-letter, exact orientation (STRICTLY state "UPRIGHT reading left-to-right" vs "INTENTIONALLY 180° INVERTED/UPSIDE-DOWN"), any stylized/reversed letters, and EVERY tiny subtext line. Write "NONE" ONLY after confirming zero marks exist anywhere.
4. subtle_marks_warning: Highlight any tiny, low-contrast, tonal, or edge-wrapped mark that an image generator might accidentally erase while smoothing wrinkles (or "None" if no subtle marks)."""

    resp, used_model = call_text_model(
        [plan_part, detail_part, prompt],
        config=make_json_config(LogoInventory, temperature=0.05, thinking_budget=LOGO_THINKING_BUDGET),
        models=PRO_VISION_MODELS,
        step_label=f"{v_type}_agent3_logo",
    )
    meter.add_text(resp, f"{v_type}_agent3_logo", model=used_model)
    return parse_json_response(resp, LogoInventory)