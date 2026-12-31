from pydantic import BaseModel
from config import PASS_SCORE, MIN_POSE_PASS, MIN_3D_GHOST_PASS, MIN_FIDELITY_PASS


# ================================================================
# Step 0: Orientation, 3-Way Category & Front/Back Cross-Check
# ================================================================
class OrientationPlan(BaseModel):
    coarse_rotation_clockwise: int = 0          # 0, 90, 180, 270
    fine_tilt_degrees: float = 0.0              # -25.0 ถึง +25.0
    garment_category: str = "sleeveless_top"    # "sleeveless_top", "sleeved_top", หรือ "bottom"
    detected_view: str = "uncertain"            # "front", "back", หรือ "uncertain" (ช่วยตรวจจับกรณีโยนรูปผิดโฟลเดอร์)
    view_confidence: str = "low"                # "high", "medium", "low"
    view_clue: str = ""                         # เหตุผลสั้นๆ เช่น "front scoop neckline + inner back label visible"


# ================================================================
# Agent #1: Pattern, Seam, Strap & Wrinkle Spec
# ================================================================
class PatternSpec(BaseModel):
    garment_type: str                           # เช่น "cropped boxy T-shirt", "asymmetrical sports bra", "ribbed biker shorts"
    fit_type: str                               # "fitted_compression" หรือ "relaxed_structured"
    is_asymmetrical_cut: bool = False           # True ถ้าดีไซน์/กระเป๋า/สาย/ขอบกุ๊น/ตะเข็บซ้าย-ขวาต่างกัน
    strap_or_sleeve_spec: str                   # นับจุดเย็บสายด้านที่เห็นจริง (front หรือ back) / รายละเอียดแขนเสื้อ / "N/A" สำหรับกางเกง
    structural_details: str                     # ตะเข็บ กระเป๋าข้าง รอยผ่าชาย ขอบเอว/ขอบยาง ขอบในคอ (Viewer's Left vs Right)
    wrinkle_hotspots: str                       # จุดที่ยับ/ย่นในภาพดิบและต้องดึงให้ตึงเรียบ 100%


# ================================================================
# Agent #2: Color, Undertone & Textile Spec
# ================================================================
class TextileSpec(BaseModel):
    fabric_type: str                            # เช่น "4-way stretch matte spandex", "fine vertical ribbed knit", "midweight cotton jersey"
    is_white_or_offwhite: bool = False          # True ถ้าตัวชุดเป็นสีขาว/ออฟไวท์ (ห้ามกดสีหม่นเป็นเทาบน #FFFFFF)
    base_color_spec: str                        # สีหลัก อันเดอร์โทน ความสว่าง ความอิ่มสี และลายพิมพ์/สีทูโทนซ้าย-ขวา
    trim_and_stitch_colors: str                 # สีขอบกุ๊น สีด้ายเย็บ flatlock/coverstitch และสีซับใน/ขอบในคอหรือขอบเอว
    color_traps_to_avoid: str                   # ข้อควรระวังเรื่องสีเพี้ยนเมื่ออยู่บนพื้นขาว #FFFFFF


# ================================================================
# Agent #3: Brand, Logo & Micro-Text Inventory
# ================================================================
class LogoInventory(BaseModel):
    has_any_logo: bool = False                  # True ถ้าพบโลโก้ ป้ายยาง ป้ายเหล็ก เทปคอ หรือสัญลักษณ์สีกลืนผ้าแม้แต่จุดเดียว
    has_micro_text: bool = False                # True ถ้ามีตัวอักษรจิ๋ว/ป้ายเหล็กสลัก/เทปคอ/โลโก้เล็กที่ควรใช้ Dynamic 4K
    logo_entries: str                           # รายละเอียดทุกโลโก้: ตำแหน่ง (ซ้าย/ขวา/กลาง), ชนิด, สี, ตัวสะกด, ทิศ (UPRIGHT/180° INVERTED), micro-text; ถ้าไม่มีเลยเขียน "NONE"
    subtle_marks_warning: str                   # เตือนจุดโลโก้เล็ก/สีกลืนผ้า (tonal) หรือโลโก้ติดขอบข้างขาที่ห้ามรีดลบหาย


# ================================================================
# Agent #4: Garment Tech-Pack Assembler (Text-Only)
# ================================================================
class MasterTechPack(BaseModel):
    garment_spec: str                           # บลูพรินต์สั้นรวมจากแผนก 1-3 (เก็บลง meta.json และส่งให้ QA)
    studio_brief: str                           # คำสั่งถ่ายสตูดิโอ 115-150 คำ กระชับ ชัด ไม่ตีกัน สำหรับ Agent #5


# ================================================================
# Agent #6: Chief QA Supervisor (คงชื่อฟิลด์เดิม 100% เพื่อเข้ากันได้กับ GAS + เพิ่มชี้พิกัดรอยยับและล็อกหน้า/หลัง)
# ================================================================
class Verdict(BaseModel):
    alignment_symmetry_pts: int     # 0-25: มุมตรง 0° ไม่เอียงข้าง/3/4 ไม่สลับฝั่งซ้ายขวา และตรงฝั่ง FRONT/BACK
    anatomy_3d_depth_pts: int       # 0-25: ทรงหุ่นล่องหน 3D จริงตามกายวิภาค FRONT/BACK และผ้าตึงเรียบไร้รอยยับ
    pattern_logo_fidelity_pts: int  # 0-25: โลโก้ครบไม่หาย (ตรวจเทียบ LEFT เองด้วย!) สี/ลายผ้า/กระเป๋า/สายตรง 1:1
    clean_white_studio_pts: int     # 0-25: พื้นหลัง #FFFFFF สะอาด ไม่มีคน/หุ่น/ป้ายกระดาษ/เงาลอย
    critical_defect: bool
    view_side_match: bool = True    # True ถ้าภาพที่เจนยังเป็นฝั่งเดียวกับ view_type (FRONT/BACK) ไม่โดนพลิกด้าน
    zone_collar_neck_tag: str       # โซน A: ขอบเอว/สายบ่า/แขนเสื้อ/คอเสื้อ/ป้ายคอ/ป้ายหลังเอว
    zone_straps_symmetry: str       # โซน B: มุมตรง 0° ฝั่งหน้า-หลัง ทรง 3D ความโค้งชาย และความตึงเรียบ
    zone_logo_typography: str       # โซน C: ตรวจโลโก้ครบทุกจุดเทียบ LEFT โดยตรง + สีและลายทอผ้า 150MP
    wrinkle_locations_seen: str = "NONE"  # พิกัดรอยยับ/คลื่น/รอยพับที่ QA มองเห็นจริงในภาพ RIGHT (หรือ "NONE — 100% smooth")
    locked_elements_to_keep: str    # จุดที่ผ่านแล้ว ห้ามแก้ทับ
    problems: str                   # สรุปข้อบกพร่องทั้งหมด
    surgical_fix_command: str       # คำสั่งแก้สั้นๆ 1-3 ข้อ


# ================================================================
# Shared Helpers
# ================================================================
def normalize_garment_category(raw_cat: str) -> str:
    c = (raw_cat or "").lower().strip()
    if c == "bottom":
        return "bottom"
    if c in ("sleeved_top", "sleeved", "tshirt", "t-shirt", "shirt", "jacket", "hoodie"):
        return "sleeved_top"
    return "sleeveless_top"


def normalize_view_type(view_type: str) -> str:
    return "back" if (view_type or "").lower().strip() == "back" else "front"


def raw_total(v: Verdict) -> int:
    return (
        max(0, min(25, v.alignment_symmetry_pts))
        + max(0, min(25, v.anatomy_3d_depth_pts))
        + max(0, min(25, v.pattern_logo_fidelity_pts))
        + max(0, min(25, v.clean_white_studio_pts))
    )


def calc_score(v: Verdict) -> float:
    score_10 = round(raw_total(v) / 10.0, 1)
    if v.critical_defect or (not getattr(v, "view_side_match", True)):
        return round(max(1.0, min(score_10 - 1.5, 7.4)), 1)
    return score_10


def is_hard_pass(v: Verdict) -> bool:
    return (
        (not v.critical_defect)
        and bool(getattr(v, "view_side_match", True))
        and (calc_score(v) >= PASS_SCORE)
        and (v.alignment_symmetry_pts >= MIN_POSE_PASS)
        and (v.anatomy_3d_depth_pts >= MIN_3D_GHOST_PASS)
        and (v.pattern_logo_fidelity_pts >= MIN_FIDELITY_PASS)
    )


def is_strap_duplication_failure(v: Verdict) -> bool:
    if v is None:
        return False
    blob = f"{v.zone_collar_neck_tag} {v.problems} {v.surgical_fix_command}".lower()
    keywords = (
        "double strap", "two parallel", "extra strap", "extra thin", "extra inner",
        "duplicated", "merge the two", "merge the double", "second loop",
        "hallucinated double", "two front anchor", "two back anchor", "two rear anchor", "two straps",
    )
    return any(k in blob for k in keywords)


def has_reported_wrinkles(v: Verdict) -> bool:
    if v is None:
        return False
    w = (getattr(v, "wrinkle_locations_seen", "") or "").strip().lower()
    if not w:
        return False
    clean_prefixes = ("none", "no wrinkle", "no visible wrinkle", "100% smooth", "smooth", "n/a")
    return not any(w.startswith(p) for p in clean_prefixes)


def format_qa_ticket(v: Verdict, attempt_num: int, view_type: str = "front") -> str:
    v_label = "REAR / BACK VIEW (Input_Back)" if normalize_view_type(view_type) == "back" else "FRONT VIEW (Input_Front)"
    wrinkles = (getattr(v, "wrinkle_locations_seen", "") or "NONE").strip()
    side_ok = bool(getattr(v, "view_side_match", True))
    return (
        f"=== QA REVISION (Attempt #{attempt_num} | Target: {v_label} | Score: {calc_score(v)}/10) ===\n"
        f"- Pose0°={v.alignment_symmetry_pts}/25 | Taut3DRealism={v.anatomy_3d_depth_pts}/25 | "
        f"BrandLogo/Color/Design={v.pattern_logo_fidelity_pts}/25 | BG={v.clean_white_studio_pts}/25 | "
        f"ViewMatch={side_ok} | Critical={v.critical_defect}\n"
        f"- ZONE A (WAISTBAND/STRAPS/SLEEVES/COLLAR): {v.zone_collar_neck_tag}\n"
        f"- ZONE B (0° POSE/VIEW ANATOMY/3D FORM): {v.zone_straps_symmetry}\n"
        f"- ZONE C (BRAND LOGO/COLOR/150MP TEXTURE): {v.zone_logo_typography}\n"
        f"- WRINKLE PINPOINT FIX (IRON THESE EXACT SPOTS 100% SMOOTH): {wrinkles}\n"
        f"- KEEP: {v.locked_elements_to_keep}\n"
        f"- ISSUES: {v.problems}\n"
        f"- FIX: {v.surgical_fix_command}\n"
        "=================================================="
    )