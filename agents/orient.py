from PIL import Image
from config import ORIENT_MODELS, ORIENT_THINKING_BUDGET
from schemas import OrientationPlan
from core.genai_client import call_text_model, make_json_config, parse_json_response, Meter

ORIENT_PROMPT = """Inspect this garment photo and determine:
1. How to rotate it so the garment stands upright (top neckline/shoulders/waistband at the TOP, hem/bottom at the BOTTOM).
2. Its garment category.
3. Whether the photograph clearly shows the FRONT side or the BACK (REAR) side of the garment.

CRITICAL ROTATION GUARDRAIL (PREVENT ACCIDENTAL 180° UPSIDE-DOWN FLIPS):
- Customer photos are almost always upright (0°) or sideways (90°/270°).
- NEVER return 180 unless you see UNMISTAKABLE proof that the garment is upside down (e.g., shoulder straps/collar/waistband are at the BOTTOM edge AND printed letters/numbers are clearly upside down).
- Back-view sports bras, racerbacks, and cropped tops often have a narrower bottom underband than the upper shoulders or patches near the hem/yoke — do NOT confuse an upright garment with an upside-down one! If there is ANY doubt between 0 and 180, ALWAYS return 0.

Return JSON:
1. coarse_rotation_clockwise: Integer (0, 90, 180, or 270) clockwise rotation needed. Default to 0 when uncertain between 0 and 180.
2. fine_tilt_degrees: Float (-25.0 to +25.0) fine clockwise tilt to make the shoulders/underband/waistband horizontal.
3. garment_category: String, strictly ONE of:
   - "bottom": shorts, biker shorts, leggings, pants, skirts.
   - "sleeved_top": T-shirt, boxy tee, short-sleeve or long-sleeve top, polo, shirt, sweatshirt, hoodie, jacket, sleeved dress.
   - "sleeveless_top": sports bra, tank top, camisole, spaghetti-strap top, sleeveless crop top, halter top.
4. detected_view: String, strictly ONE of "front", "back", or "uncertain".
   - Clues for "front": lower front neckline showing inner back neck label/tape, front chest graphic/logo, molded bust/cup shaping, front fly/rise, front thigh/underband patch.
   - Clues for "back": higher back neckline hiding the inner collar label, metallic/printed upper-back logo just below rear collar, racerback/crossback/open-back/clasp straps, rear glute/scrunch/V-yoke seam, rear waistband logo.
   - Choose "uncertain" if genuinely ambiguous.
5. view_confidence: String, strictly "high", "medium", or "low".
6. view_clue: Max 15 words explaining the visual cue (e.g., "higher rear neckline with upper-back metallic bar")."""


def run_orient(raw_img: Image.Image, meter: Meter) -> OrientationPlan:
    small = raw_img.copy()
    small.thumbnail((768, 768), Image.Resampling.LANCZOS)
    resp, used_model = call_text_model(
        [small, ORIENT_PROMPT],
        config=make_json_config(OrientationPlan, temperature=0.0, thinking_budget=ORIENT_THINKING_BUDGET),
        models=ORIENT_MODELS,
        step_label="step0_orient",
    )
    meter.add_text(resp, "step0_orient", model=used_model)
    return parse_json_response(resp, OrientationPlan)