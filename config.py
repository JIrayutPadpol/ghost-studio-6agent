import os
import threading
from pathlib import Path

# โหลดค่าจากไฟล์ .env อัตโนมัติ (ปลอดภัยเวลาเอาโค้ดขึ้น GitHub)
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# ================================================================
# Vertex AI & Server Config
# ================================================================
VERTEX_API_KEY = os.getenv("VERTEX_API_KEY", "").strip()
PROJECT_ID = os.getenv("VERTEX_PROJECT_ID", "light-lambda-464004-j6").strip()
LOCATION = os.getenv("VERTEX_LOCATION", "global").strip()
API_KEY = os.getenv("API_KEY", "my-secret-key").strip()
MAX_SIDE = 1536

JOBS_DIR = Path(__file__).parent / "jobs"
JOBS_DIR.mkdir(exist_ok=True)

# ================================================================
# Feature Toggles
# ================================================================
USE_BIREFNET_PRE = False
USE_BIREFNET_POST = False
USE_DSLR_MICRO_FINISH = True   # เติม micro-contrast ลายผ้า + เกรนกล้อง Medium Format บางๆ เฉพาะบนตัวชุด
SAVE_DEBUG_IMAGES = True       # เซฟภาพ debug (input_oriented, detail_strip, attempt*, qa_board*) แบบ async

# Dynamic 4K เฉพาะงานที่ Agent #3 (Logo Inspector) พบป้ายยางตัวอักษรจิ๋ว / เทปคอ / ป้ายเหล็กสลัก / โลโก้สีกลืนผ้า
USE_DYNAMIC_4K_FOR_MICROTEXT = True
IMAGE_SIZE = "2K"
MICROTEXT_IMAGE_SIZE = "4K"

# ================================================================
# Model Routing (แก้ปัญหา 429: แยกงานเบาไป Flash / งานละเอียดเริ่มที่ 3.1-pro ก่อน 4-neon)
# ================================================================
EDIT_MODEL = "gemini-nano-banana-3"

# Step 0 (ตรวจองศา + แยกหมวด) & Agent #4 (ตัวประกอบ Tech-Pack ข้อความล้วน)
ORIENT_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
ASSEMBLER_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

# Agent #1 (Pattern/Seam) & Agent #2 (Color/Textile) — รันขนานด้วย Flash โควต้า RPM สูง ถูกกว่า Pro 6 เท่า
SPECIALIST_FAST_MODELS = ["gemini-3.5-flash", "gemini-3.1-pro-preview", "gemini-4-neon"]

# Agent #3 (Brand/Logo Inspector) & Agent #6 (Chief QA Supervisor) — ใช้ 3.1-pro นำหน้าเลี่ยง 429 ของ 4-neon/4-carbon
PRO_VISION_MODELS = ["gemini-3.1-pro-preview", "gemini-4-neon", "gemini-4-carbon", "gemini-3.5-flash"]

# Thinking Budget
ORIENT_THINKING_BUDGET = 0
SPECIALIST_THINKING_BUDGET = 1024
LOGO_THINKING_BUDGET = 2048
ASSEMBLER_THINKING_BUDGET = 0
QA_THINKING_BUDGET = 2048

# ================================================================
# QA Thresholds & Retry Caps
# ================================================================
MAX_TRIES_2K = 4
MAX_TRIES_4K = 3         # กันงาน 4K วน 5 รอบงบบาน 27+ บาท
PASS_SCORE = 8.5
MIN_POSE_PASS = 21       # ต้องหันตรง 0° จริงๆ
MIN_3D_GHOST_PASS = 22   # เข้มงวด: ทรง 3D จริง ผ้าตึงเรียบไร้รอยยับบนขอบเอว/เป้า/ลำตัว
MIN_FIDELITY_PASS = 22   # เข้มงวด: โลโก้ครบไม่หาย สีตรง ทรงสาย/แขนถูกต้อง 1:1

# ================================================================
# Concurrency & Rate-Limit Protection (แก้ข้อควรระวังเรื่อง 429)
# ================================================================
MAX_PARALLEL_JOBS = 2          # รันงานขนานพร้อมกันสูงสุด 2 งาน
TEXT_API_MAX_CONCURRENT = 3    # เพดานยิง Vision/Text API พร้อมกันทั้งระบบ (กัน 6 เธรดยิงชน 429)
IMAGE_GEN_PACING_SEC = 2.0     # เว้นระยะขั้นต่ำระหว่างคำสั่งเจนภาพแต่ละครั้ง (วินาที)
COOLDOWN_SEC = 180             # พักโมเดลที่ติด 429 เป็นเวลา 3 นาที

# ================================================================
# Pricing (USD / THB)
# ================================================================
TEXT_MODEL_RATES = {
    "gemini-4-carbon": (4.00 / 1_000_000, 20.00 / 1_000_000),
    "gemini-4-neon": (3.00 / 1_000_000, 15.00 / 1_000_000),
    "gemini-3.1-pro-preview": (2.00 / 1_000_000, 12.00 / 1_000_000),
    "gemini-helium": (1.50 / 1_000_000, 7.50 / 1_000_000),
    "gemini-3.5-flash": (0.50 / 1_000_000, 3.00 / 1_000_000),
    "gemini-3.5-flash-lite": (0.30 / 1_000_000, 2.50 / 1_000_000),
}
DEFAULT_TEXT_RATE = (2.00 / 1_000_000, 12.00 / 1_000_000)

NANO_BANANA_3_IMG_OUT = {
    "1K": 0.0336,
    "2K": 0.0504,
    "4K": 0.1130,
    "8K": 0.3402,
}
PRICE_IMG_IN = 1.50 / 1_000_000
THB_PER_USD = 32.4

# ================================================================
# Shared Synchronization Primitives
# ================================================================
SHUTTING_DOWN = threading.Event()
TEXT_API_SEMAPHORE = threading.Semaphore(TEXT_API_MAX_CONCURRENT)
IMAGE_GEN_LOCK = threading.Semaphore(1)
COOLDOWN_LOCK = threading.Lock()
META_LOCK = threading.Lock()
ACTIVE_JOBS_LOCK = threading.Lock()