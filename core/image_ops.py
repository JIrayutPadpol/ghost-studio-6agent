import io
from PIL import Image, ImageChops, ImageFilter, ImageOps, ImageCms
from config import USE_BIREFNET_PRE, USE_BIREFNET_POST

BG_SESSION = None
rembg_remove = None
if USE_BIREFNET_PRE or USE_BIREFNET_POST:
    try:
        from rembg import remove as rembg_remove, new_session
        print("⏳ กำลังโหลดโมเดล birefnet-general...")
        BG_SESSION = new_session("birefnet-general")
        print("✅ โหลดโมเดล birefnet-general สำเร็จ พร้อมใช้งาน!")
    except Exception as e:
        BG_SESSION = None
        print("⚠️ ไม่สามารถโหลด birefnet-general ได้:", e)

_NOISE_TILE_L = Image.effect_noise((512, 512), 4.5)
_NOISE_TILE_RGB = Image.merge("RGB", (_NOISE_TILE_L, _NOISE_TILE_L, _NOISE_TILE_L))

ASPECTS = {
    "1:1": 1.0, "2:3": 2 / 3, "3:2": 3 / 2, "3:4": 3 / 4, "4:3": 4 / 3,
    "4:5": 4 / 5, "5:4": 5 / 4, "9:16": 9 / 16, "16:9": 16 / 9,
}


def closest_aspect(w: int, h: int) -> str:
    r = w / max(1, h)
    return min(ASPECTS, key=lambda k: abs(ASPECTS[k] - r))


def load_image_srgb(file_bytes: bytes) -> Image.Image:
    """โหลดภาพพร้อมแปลง ICC Color Profile (Display P3 / Adobe RGB) เป็น sRGB มาตรฐาน"""
    raw = Image.open(io.BytesIO(file_bytes))
    raw = ImageOps.exif_transpose(raw)
    icc = raw.info.get("icc_profile")
    if icc:
        try:
            src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            dst_prof = ImageCms.createProfile("sRGB")
            return ImageCms.profileToProfile(raw, src_prof, dst_prof, outputMode="RGB")
        except Exception:
            pass
    return raw.convert("RGB")


def orient_image(img: Image.Image, deg: int) -> Image.Image:
    deg = deg % 360
    if deg == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if deg == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if deg == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def orient_and_deskew(img: Image.Image, coarse_deg: int, fine_deg: float) -> Image.Image:
    img = orient_image(img, coarse_deg)
    if 0.5 <= abs(fine_deg) <= 30.0:
        img = img.rotate(-fine_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    return img


def clean_bg_birefnet(img: Image.Image) -> Image.Image:
    if BG_SESSION is None or rembg_remove is None:
        return img
    try:
        rgba = rembg_remove(img, session=BG_SESSION, post_process_mask=True, alpha_matting=False)
        bbox = rgba.getbbox()
        if bbox:
            cropped = rgba.crop(bbox)
            cw, ch = cropped.size
            pad = int(max(cw, ch) * 0.08)
            white_bg = Image.new("RGBA", (cw + pad * 2, ch + pad * 2), (255, 255, 255, 255))
            white_bg.paste(cropped, (pad, pad), cropped)
            return white_bg.convert("RGB")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")
    except Exception as e:
        print("⚠️ BiRefNet cutout error, using original image:", e)
        return img


def post_studio_finish(img: Image.Image) -> Image.Image:
    sharpened = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=3))
    return clean_bg_birefnet(sharpened)


def apply_dslr_micro_finish(img: Image.Image) -> Image.Image:
    """เติมความคมเส้นด้าย + เกรนเซนเซอร์ Medium Format บางๆ เฉพาะบนตัวผ้า (คงพื้นหลัง #FFFFFF)"""
    rgb = img.convert("RGB")
    gray = rgb.convert("L")
    mask = gray.point(lambda p: 255 if p < 248 else 0).filter(ImageFilter.GaussianBlur(radius=1.0))
    crisp = rgb.filter(ImageFilter.UnsharpMask(radius=0.7, percent=34, threshold=2))

    w, h = rgb.size
    noise_rgb = Image.new("RGB", (w, h))
    tw, th = _NOISE_TILE_RGB.size
    for y in range(0, h, th):
        for x in range(0, w, tw):
            noise_rgb.paste(_NOISE_TILE_RGB, (x, y))

    grained = ImageChops.soft_light(crisp, noise_rgb)
    finished = Image.blend(crisp, grained, 0.14)
    return Image.composite(finished, rgb, mask)


def make_side_by_side(img1: Image.Image, img2: Image.Image) -> Image.Image:
    h = max(img1.height, img2.height)
    w1 = max(1, int(img1.width * (h / img1.height)))
    w2 = max(1, int(img2.width * (h / img2.height)))
    r1 = img1.resize((w1, h), Image.Resampling.LANCZOS)
    r2 = img2.resize((w2, h), Image.Resampling.LANCZOS)
    comp = Image.new("RGB", (w1 + w2 + 16, h), (235, 235, 235))
    comp.paste(r1, (0, 0))
    comp.paste(r2, (w1 + 16, 0))
    return comp


def make_detail_strip(img: Image.Image, target_panel_w: int = 640) -> Image.Image:
    """แถบซูม 3 โซนความละเอียดสูง (640px ต่อโซน) เพื่อให้แผนกโลโก้และช่างภาพมองเห็นโลโก้จิ๋ว/สีกลืนผ้าได้ชัด"""
    w, h = img.size
    zones_rel = [
        (0.06, 0.01, 0.94, 0.42),  # โซน A: ขอบเอว/กระเป๋าบน/สายบ่า/คอเสื้อ/ป้ายคอ/ป้ายเหล็กหลังคอ
        (0.10, 0.28, 0.90, 0.72),  # โซน B: กลางตัว/สะโพก/กระเป๋าข้าง/โลโก้อกหรือหลัง
        (0.12, 0.64, 0.88, 0.99),  # โซน C: ขอบยางล่าง/ป้ายยางแบรนด์/ปลายขา/โลโก้ปลายขา
    ]
    panels = []
    for x1, y1, x2, y2 in zones_rel:
        crop = img.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
        scale_h = max(1, int(crop.height * (target_panel_w / max(1, crop.width))))
        panels.append(crop.resize((target_panel_w, scale_h), Image.Resampling.LANCZOS))

    strip_h = max(p.height for p in panels)
    strip = Image.new("RGB", (target_panel_w * 3 + 24, strip_h), (235, 235, 235))
    x_offset = 0
    for p in panels:
        strip.paste(p, (x_offset, 0))
        x_offset += target_panel_w + 12
    return strip


def make_inspection_board(orig: Image.Image, gen: Image.Image, max_top_h: int = 960) -> Image.Image:
    """กระดานตรวจ QA: ภาพเต็มคู่บน (LEFT=Raw, RIGHT=Generated) + แว่นขยาย 3 โซนด้านล่าง"""
    h_top = min(max_top_h, max(orig.height, gen.height))
    w1 = max(1, int(orig.width * (h_top / orig.height)))
    w2 = max(1, int(gen.width * (h_top / gen.height)))
    r1 = orig.resize((w1, h_top), Image.Resampling.LANCZOS)
    r2 = gen.resize((w2, h_top), Image.Resampling.LANCZOS)
    main_comp = Image.new("RGB", (w1 + w2 + 16, h_top), (235, 235, 235))
    main_comp.paste(r1, (0, 0))
    main_comp.paste(r2, (w1 + 16, 0))

    ow, oh = orig.size
    gw, gh = gen.size
    zones_rel = [
        (0.06, 0.01, 0.94, 0.42),
        (0.10, 0.28, 0.90, 0.72),
        (0.12, 0.64, 0.88, 0.99),
    ]

    crop_pairs = []
    target_w = main_comp.width // 3
    for x1, y1, x2, y2 in zones_rel:
        c_orig = orig.crop((int(ow * x1), int(oh * y1), int(ow * x2), int(oh * y2)))
        c_gen = gen.crop((int(gw * x1), int(gh * y1), int(gw * x2), int(gh * y2)))
        pair = make_side_by_side(c_orig, c_gen)
        scale_h = max(1, int(pair.height * (target_w / max(1, pair.width))))
        crop_pairs.append(pair.resize((target_w, scale_h), Image.Resampling.LANCZOS))

    strip_h = max(p.height for p in crop_pairs)
    board = Image.new("RGB", (main_comp.width, main_comp.height + strip_h + 14), (220, 220, 220))
    board.paste(main_comp, (0, 0))
    x_offset = 0
    for p in crop_pairs:
        board.paste(p, (x_offset, main_comp.height + 14))
        x_offset += p.width
    return board