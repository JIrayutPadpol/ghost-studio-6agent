import io
import json
import random
import socket
import threading
import time
from PIL import Image
from google import genai
from google.genai import types

from config import (
    VERTEX_API_KEY,
    PROJECT_ID,
    LOCATION,
    EDIT_MODEL,
    PRO_VISION_MODELS,
    IMAGE_SIZE,
    TEXT_MODEL_RATES,
    DEFAULT_TEXT_RATE,
    NANO_BANANA_3_IMG_OUT,
    PRICE_IMG_IN,
    THB_PER_USD,
    COOLDOWN_SEC,
    IMAGE_GEN_PACING_SEC,
    SHUTTING_DOWN,
    TEXT_API_SEMAPHORE,
    IMAGE_GEN_LOCK,
    COOLDOWN_LOCK,
)

if VERTEX_API_KEY:
    client = genai.Client(
        vertexai=True,
        api_key=VERTEX_API_KEY,
        http_options=types.HttpOptions(timeout=180_000),
    )
else:
    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
        http_options=types.HttpOptions(timeout=180_000),
    )

NETWORK_ERRORS = (
    "ConnectError", "ConnectionError", "ReadError", "WriteError",
    "NetworkError", "ProtocolError", "SSLError", "WinError",
    "NameResolutionError", "getaddrinfo", "RemoteDisconnected",
    "ConnectionReset", "ConnectionAborted", "EOF", "timed out",
    "Timeout", "Max retries exceeded", "Failed to establish",
    "Temporary failure in name resolution", "Server disconnected",
)
QUOTA_ERRORS = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")

MODEL_COOLDOWN = {}
_LAST_IMAGE_GEN_TS = 0.0


class Meter:
    def __init__(self):
        self.usd = 0.0
        self.calls = []
        self._lock = threading.Lock()

    def _add(self, step, usd, tin, tout, model=""):
        with self._lock:
            self.usd += usd
            rec = {"step": step, "usd": round(usd, 4), "tokens_in": tin, "tokens_out": tout}
            if model:
                rec["model"] = model
            self.calls.append(rec)

    @staticmethod
    def _tokens(resp):
        u = getattr(resp, "usage_metadata", None)
        if not u:
            return 0, 0
        tin = getattr(u, "prompt_token_count", 0) or 0
        tout = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return tin, tout

    def add_text(self, resp, step, model=""):
        tin, tout = self._tokens(resp)
        pin, pout = TEXT_MODEL_RATES.get(model, DEFAULT_TEXT_RATE)
        self._add(step, tin * pin + tout * pout, tin, tout, model=model)

    def add_image(self, resp, step, model=EDIT_MODEL, image_size=IMAGE_SIZE):
        tin, _ = self._tokens(resp)
        img_out_price = NANO_BANANA_3_IMG_OUT.get(image_size, NANO_BANANA_3_IMG_OUT["2K"])
        self._add(step, tin * PRICE_IMG_IN + img_out_price, tin, 0, model=model)

    def summary(self):
        with self._lock:
            return {
                "usd": round(self.usd, 4),
                "thb": round(self.usd * THB_PER_USD, 2),
                "calls": list(self.calls),
            }


def pack_contents_fast(contents, jpeg_quality: int = 95):
    packed = []
    for item in contents:
        if isinstance(item, Image.Image):
            buf = io.BytesIO()
            item.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
            packed.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
        else:
            packed.append(item)
    return packed


def make_json_config(schema, temperature: float, thinking_budget=None):
    kw = {
        "temperature": temperature,
        "response_mime_type": "application/json",
        "response_schema": schema,
    }
    if thinking_budget is not None:
        try:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
        except Exception:
            pass
    return types.GenerateContentConfig(**kw)


def _strip_unsupported_config(config, err_s: str):
    if config is None:
        return None
    low = err_s.lower()
    strip_thinking = ("thinking" in low)
    strip_temp = ("temperature" in low)
    if not (strip_thinking or strip_temp):
        return None
    kw = {}
    for field in ("response_mime_type", "response_schema", "system_instruction"):
        val = getattr(config, field, None)
        if val is not None:
            kw[field] = val
    if not strip_temp:
        t = getattr(config, "temperature", None)
        if t is not None:
            kw["temperature"] = t
    if not strip_thinking:
        tc = getattr(config, "thinking_config", None)
        if tc is not None:
            kw["thinking_config"] = tc
    return types.GenerateContentConfig(**kw)


def is_network_error(err: Exception) -> bool:
    s = f"{type(err).__name__}: {err}"
    return any(k in s for k in NETWORK_ERRORS)


def is_internet_online(timeout: float = 3.0) -> bool:
    for host in ("aiplatform.googleapis.com", "8.8.8.8"):
        try:
            with socket.create_connection((host, 443), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def wait_for_internet(check_interval: int = 5):
    if is_internet_online():
        return
    print("📡 เน็ตหลุด! พักคิวงานชั่วคราว กำลังรอให้เน็ตกลับมาอัตโนมัติ...")
    while not SHUTTING_DOWN.is_set():
        if SHUTTING_DOWN.wait(check_interval):
            raise RuntimeError("server_shutting_down")
        if is_internet_online():
            print("✅ เน็ตกลับมาแล้ว! กำลังรันงานต่ออัตโนมัติใน 3 วินาที...")
            if SHUTTING_DOWN.wait(3):
                raise RuntimeError("server_shutting_down")
            return
    raise RuntimeError("server_shutting_down")


def with_retry(fn, label="API", tries=6, base_wait=10, max_wait=45, max_net_waits=30):
    quota_i = 0
    net_i = 0
    while True:
        if SHUTTING_DOWN.is_set():
            raise RuntimeError("server_shutting_down")
        try:
            return fn()
        except Exception as e:
            if is_network_error(e) and net_i < max_net_waits:
                net_i += 1
                print(f"📡 [{label}] เน็ตสะดุด/Timeout ({type(e).__name__}) -> รอเน็ตนิ่งแล้วลองใหม่...")
                wait_for_internet()
                continue
            s = str(e)
            if quota_i < tries - 1 and any(k in s for k in QUOTA_ERRORS):
                wait_time = min(max_wait, base_wait * (quota_i + 1)) + random.uniform(1.0, 4.0)
                quota_i += 1
                reason = "429 โควต้าเต็ม" if ("429" in s or "RESOURCE_EXHAUSTED" in s) else "503 เซิร์ฟเวอร์แน่น"
                print(f"⚠️ [{label}] {reason} พักรอ {wait_time:.1f} วินาที (รอบ {quota_i}/{tries})...")
                if SHUTTING_DOWN.wait(wait_time):
                    raise RuntimeError("server_shutting_down")
                continue
            raise


def call_text_model(contents, config=None, models=None, step_label="text"):
    """เรียก Vision/Text API ผ่าน TEXT_API_SEMAPHORE เพื่อคุมจังหวะไม่ให้ยิงพร้อมกันเกินโควต้า 429"""
    model_list = models or PRO_VISION_MODELS
    packed_contents = pack_contents_fast(contents, jpeg_quality=95)
    now = time.time()
    with COOLDOWN_LOCK:
        active_models = [m for m in model_list if MODEL_COOLDOWN.get(m, 0) <= now]
        if not active_models:
            active_models = sorted(model_list, key=lambda m: MODEL_COOLDOWN.get(m, 0))

    last = None
    for idx, m in enumerate(active_models):
        if SHUTTING_DOWN.is_set():
            raise RuntimeError("server_shutting_down")
        is_last = (idx == len(active_models) - 1)
        cur_cfg = config
        try:
            def _invoke_guarded(m=m, cfg=cur_cfg):
                with TEXT_API_SEMAPHORE:
                    return client.models.generate_content(model=m, contents=packed_contents, config=cfg)

            try:
                if is_last:
                    resp = with_retry(_invoke_guarded, label=f"{step_label}:{m}", tries=6, base_wait=12, max_wait=45)
                else:
                    resp = _invoke_guarded()
            except Exception as e_param:
                alt_cfg = _strip_unsupported_config(cur_cfg, str(e_param))
                if alt_cfg is not None:
                    cur_cfg = alt_cfg
                    if is_last:
                        resp = with_retry(
                            lambda m=m, cfg=cur_cfg: _invoke_guarded(m, cfg),
                            label=f"{step_label}:{m}",
                            tries=6,
                            base_wait=12,
                            max_wait=45,
                        )
                    else:
                        resp = _invoke_guarded(m, cur_cfg)
                else:
                    raise

            print(f"🤖 [{step_label}] model={m}")
            return resp, m
        except Exception as e:
            if SHUTTING_DOWN.is_set() or "server_shutting_down" in str(e):
                raise
            if is_network_error(e):
                wait_for_internet()
            err_s = str(e)
            if any(k in err_s for k in QUOTA_ERRORS):
                with COOLDOWN_LOCK:
                    MODEL_COOLDOWN[m] = time.time() + COOLDOWN_SEC
            elif "404" in err_s or "NOT_FOUND" in err_s:
                with COOLDOWN_LOCK:
                    MODEL_COOLDOWN[m] = time.time() + 3600
            last = e
            if not is_last:
                print(f"⚠️ [{step_label}] {m} ล้มเหลว ({err_s[:90]}) -> ข้ามไป {active_models[idx + 1]} ทันที")
    raise last


def call_image_gen_guarded(fn, label: str):
    """ล็อกคิวเจนภาพทีละ 1 + เว้นจังหวะ IMAGE_GEN_PACING_SEC ป้องกัน 429 บน gemini-nano-banana-3"""
    global _LAST_IMAGE_GEN_TS
    with IMAGE_GEN_LOCK:
        gap = time.time() - _LAST_IMAGE_GEN_TS
        if gap < IMAGE_GEN_PACING_SEC:
            if SHUTTING_DOWN.wait(IMAGE_GEN_PACING_SEC - gap):
                raise RuntimeError("server_shutting_down")
        try:
            return with_retry(fn, label=label, tries=5, base_wait=12, max_wait=45)
        finally:
            _LAST_IMAGE_GEN_TS = time.time()


def parse_json_response(resp, model_cls):
    raw = (resp.text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    return model_cls(**json.loads(raw))


def extract_image(resp) -> Image.Image:
    """ดึงภาพผลลัพธ์จริงจาก response (รองรับ TEXT+IMAGE และข้าม thought part)"""
    found = None
    for part in resp.candidates[0].content.parts:
        if getattr(part, "thought", False):
            continue
        if part.inline_data and part.inline_data.data:
            found = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
    if found is not None:
        return found
    raise Exception("Model did not return an image in the response.")