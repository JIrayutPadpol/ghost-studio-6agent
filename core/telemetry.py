import math
from PIL import Image, ImageFilter

from config import USE_BIREFNET_PRE
from schemas import normalize_garment_category

try:
    import numpy as np
except ImportError:
    np = None


def _u8_to_signed_ab(v: int) -> float:
    """แปลงค่าช่อง a*, b* ของ Pillow LAB (signed int8 ในรูป uint8: 0=กลาง, 255=-1) เป็นค่าจริง -128..127"""
    return float(v - 256 if v > 127 else v)


def measure_garment_color_drift(orig: Image.Image, gen: Image.Image) -> dict:
    """วัดค่าสี Whole-Garment Foreground (แก้บั๊ก Pillow LAB int8 + ข้อยกเว้นเสื้อสีขาว/ออฟไวท์)"""
    def sample_fg_stats(im: Image.Image, assume_white_bg: bool):
        small = im.convert("RGB").resize((192, 192), Image.Resampling.BILINEAR)
        lab_im = small.convert("LAB")

        if np is not None:
            rgb_arr = np.array(small, dtype=np.float32)
            lab_u8 = np.array(lab_im, dtype=np.uint8)
            h, w, _ = rgb_arr.shape
            if assume_white_bg:
                fg = rgb_arr.mean(axis=2) < 248.0
            else:
                corners = np.array([
                    rgb_arr[4, 4], rgb_arr[4, w - 5],
                    rgb_arr[h // 2, 4], rgb_arr[h // 2, w - 5],
                    rgb_arr[h - 5, 4], rgb_arr[h - 5, w - 5],
                ], dtype=np.float32)
                bg_med = np.median(corners, axis=0)
                fg = np.linalg.norm(rgb_arr - bg_med, axis=2) > 32.0

            fg_eroded = np.array(
                Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))
            ) > 128
            if fg_eroded.sum() >= 150:
                fg = fg_eroded
            if fg.sum() < 80:
                fg = np.zeros((h, w), dtype=bool)
                fg[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)] = True

            L = lab_u8[:, :, 0][fg].astype(np.float32) * (100.0 / 255.0)
            a = lab_u8[:, :, 1][fg].view(np.int8).astype(np.float32)
            b = lab_u8[:, :, 2][fg].view(np.int8).astype(np.float32)
            chroma = np.hypot(a, b)
            return float(np.mean(L)), float(np.mean(a)), float(np.mean(b)), float(np.mean(chroma))

        rgb_px = list(small.getdata())
        lab_px = list(lab_im.getdata())
        if assume_white_bg:
            kept = [lp for rp, lp in zip(rgb_px, lab_px) if (rp[0] + rp[1] + rp[2]) < 744]
        else:
            c = [small.getpixel((4, 4)), small.getpixel((187, 4)), small.getpixel((4, 187)), small.getpixel((187, 187))]
            bg_r = sum(x[0] for x in c) * 0.25
            bg_g = sum(x[1] for x in c) * 0.25
            bg_b = sum(x[2] for x in c) * 0.25
            kept = [
                lp for (r, g, b), lp in zip(rgb_px, lab_px)
                if ((r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2) > 1024.0
            ]
        if len(kept) < 80:
            kept = lab_px
        n = len(kept)
        mean_l = sum(p[0] * (100.0 / 255.0) for p in kept) / n
        mean_a = sum(_u8_to_signed_ab(p[1]) for p in kept) / n
        mean_b = sum(_u8_to_signed_ab(p[2]) for p in kept) / n
        mean_c = sum(math.hypot(_u8_to_signed_ab(p[1]), _u8_to_signed_ab(p[2])) for p in kept) / n
        return mean_l, mean_a, mean_b, mean_c

    l1, a1, b1, c1 = sample_fg_stats(orig, assume_white_bg=USE_BIREFNET_PRE)
    l2, a2, b2, c2 = sample_fg_stats(gen, assume_white_bg=True)

    dl = round(l2 - l1, 1)
    da = round(a2 - a1, 1)
    db = round(b2 - b1, 1)
    dc = round(c2 - c1, 1)
    is_neutral_white = (c1 < 12.0 and l1 > 68.0) or (c2 < 10.0 and l2 > 82.0)

    issues = []
    if is_neutral_white:
        if l2 < 82.0 and dl < -4.0:
            issues.append(f"MUDDY/GREYISH WHITE (gen L*={l2:.1f}, dL={dl:+.1f} -> restore clean bright studio white/off-white)")
        if abs(da) > 5.0:
            issues.append(f"WHITE BALANCE TINT SHIFT (da={da:+.1f})")
        if abs(db) > 6.5:
            direction = "neutralize yellow cast" if db > 0 else "restore subtle warm off-white undertone"
            issues.append(f"OFF-WHITE TEMPERATURE SHIFT (db={db:+.1f} -> {direction})")
    else:
        if dl > 7.0:
            issues.append(f"LIGHTER/PALER (dL={dl:+.1f})")
        elif dl < -7.0:
            issues.append(f"DARKER (dL={dl:+.1f})")
        if db < -6.0:
            issues.append(f"COOLER/BLUER (db={db:+.1f})")
        elif db > 6.0:
            issues.append(f"WARMER/YELLOWER (db={db:+.1f})")
        if abs(da) > 6.0:
            issues.append(f"RED/GREEN SHIFT (da={da:+.1f})")
        if dc > 7.0:
            issues.append(f"MORE SATURATED (dChroma={dc:+.1f})")
        elif dc < -7.0:
            issues.append(f"DULLER (dChroma={dc:+.1f})")

    white_tag = " [WHITE/OFF-WHITE GARMENT: studio brightness lift onto #FFFFFF is normal — DO NOT darken into grey]" if is_neutral_white else ""
    status = f"ADVISORY_DRIFT: {'; '.join(issues)}" if issues else "MATCHED (within studio tolerance)"
    summary = (
        f"Garment Whole-FG CIELAB (Advisory){white_tag} -> origL={l1:.1f}, genL={l2:.1f}, dL={dl:+.1f}, "
        f"da={da:+.1f}, db={db:+.1f}, dChroma={dc:+.1f} | Status: {status}"
    )
    return {
        "origL": round(l1, 1), "genL": round(l2, 1), "dL": dl, "da": da, "db": db, "dChroma": dc,
        "is_neutral_white": is_neutral_white, "drift_detected": bool(issues),
        "status": status, "summary": summary,
    }


def measure_wrinkle_telemetry(img: Image.Image, assume_white_bg: bool = True, garment_category: str = "bottom") -> dict:
    """วัดความยับทั้งตัว (WEI, BodyP95) + แยกวัดเฉพาะโซนขอบเอว/ขอบยางล่าง (BandP95) พร้อมแปลง Pillow LAB int8 ถูกต้อง"""
    if np is None:
        return {
            "wei": 0.0, "p95": 0.0, "wb_p95": 0.0, "tex": 2.0, "ratio": 1.5,
            "wrinkle_detected": False, "band_wrinkled": False,
            "status": "UNAVAILABLE (numpy not installed)",
            "summary": "WrinkleTelemetry -> N/A (numpy not installed)",
        }

    def _blur_u8(ch_f32, radius: float):
        im_ch = Image.fromarray(np.clip(ch_f32, 0, 255).astype(np.uint8))
        return np.array(im_ch.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)

    im = img.convert("RGB").copy()
    im.thumbnail((768, 768), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32)
    h, w, _ = arr.shape

    if assume_white_bg:
        fg_mask = arr.mean(axis=2) < 248.0
    else:
        corners = np.array([
            arr[4, 4], arr[4, w - 5],
            arr[h // 2, 4], arr[h // 2, w - 5],
            arr[h - 5, 4], arr[h - 5, w - 5],
        ], dtype=np.float32)
        bg_med = np.median(corners, axis=0)
        fg_mask = np.linalg.norm(arr - bg_med, axis=2) > 34.0

    inner_mask = np.array(
        Image.fromarray((fg_mask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(13))
    ) > 128
    if inner_mask.sum() < 400:
        inner_mask = np.zeros((h, w), dtype=bool)
        inner_mask[int(h * 0.25):int(h * 0.78), int(w * 0.25):int(w * 0.75)] = True

    lab_u8 = np.array(im.convert("LAB"), dtype=np.uint8)
    L_u8 = lab_u8[:, :, 0].astype(np.float32)
    a_ch = lab_u8[:, :, 1].view(np.int8).astype(np.float32) + 128.0
    b_ch = lab_u8[:, :, 2].view(np.int8).astype(np.float32) + 128.0

    bg_mask = ~fg_mask
    if fg_mask.sum() > 100 and bg_mask.any():
        L_u8[bg_mask] = float(np.median(L_u8[fg_mask]))
        a_ch[bg_mask] = float(np.median(a_ch[fg_mask]))
        b_ch[bg_mask] = float(np.median(b_ch[fg_mask]))

    L = L_u8 * (100.0 / 255.0)
    chroma_edge = np.hypot(
        np.abs(_blur_u8(a_ch, 1.5) - _blur_u8(a_ch, 10.0)),
        np.abs(_blur_u8(b_ch, 1.5) - _blur_u8(b_ch, 10.0)),
    )
    shading_mask = inner_mask & (chroma_edge < 4.0)
    if shading_mask.sum() < 300:
        shading_mask = inner_mask

    L_high_blur = _blur_u8(L_u8, 1.5) * (100.0 / 255.0)
    L_mid_blur = _blur_u8(L_u8, 14.0) * (100.0 / 255.0)
    high_band = L - L_high_blur
    mid_band = L_high_blur - L_mid_blur

    wei = round(float(np.std(mid_band[shading_mask])), 2)
    p95 = round(float(np.percentile(np.abs(mid_band[shading_mask]), 95)), 2)
    tex = round(float(np.std(high_band[shading_mask])), 2)
    ratio = round(tex / max(wei, 0.01), 2)

    ys, _ = np.where(fg_mask)
    wb_p95 = 0.0
    band_label = "Waistband"
    g_cat = normalize_garment_category(garment_category)
    if len(ys) > 100:
        y0, y1 = int(ys.min()), int(ys.max())
        span = max(1, y1 - y0)
        band_mask = shading_mask.copy()
        if g_cat == "bottom":
            band_label = "Waistband"
            band_mask[:int(y0 + span * 0.03), :] = False
            band_mask[int(y0 + span * 0.25):, :] = False
        elif g_cat == "sleeveless_top":
            band_label = "Underband"
            band_mask[:int(y0 + span * 0.72), :] = False
        else:
            band_label = "LowerTorso"
            band_mask[:int(y0 + span * 0.55), :] = False
        if band_mask.sum() >= 60:
            wb_p95 = round(float(np.percentile(np.abs(mid_band[band_mask]), 95)), 2)

    flags = []
    is_coarse_denim = (tex >= 4.2 and ratio >= 1.8)
    band_wrinkled = (wb_p95 > 4.8)
    body_wrinkled = (not is_coarse_denim) and (p95 > 4.2 or wei > 2.3)
    wrinkle_detected = band_wrinkled or body_wrinkled

    if band_wrinkled:
        flags.append(f"BAND_WRINKLE_DETECTED ({band_label}P95={wb_p95:.2f}L* > 4.8 -> stretch {band_label.lower()} 100% drum-tight & smooth)")
    if body_wrinkled:
        flags.append(f"BODY_WRINKLE_DETECTED (WEI={wei:.2f}L*, BodyP95={p95:.2f}L* -> iron out remaining fold shadows/creases)")
    if tex < 1.05:
        flags.append(f"PLASTIC_CGI_WARNING (Texture={tex:.2f}L* < 1.05 -> restore 150MP weave grain & stitches)")

    status = "; ".join(flags) if flags else "SMOOTH_AND_REALISTIC"
    summary = (
        f"WrinkleTelemetry -> WEI={wei:.2f}L*, BodyP95={p95:.2f}L*, {band_label}P95={wb_p95:.2f}L*, "
        f"Texture={tex:.2f}L*, Tex/WEI={ratio:.2f} | Status: {status}"
    )
    return {
        "wei": wei, "p95": p95, "wb_p95": wb_p95, "tex": tex, "ratio": ratio,
        "wrinkle_detected": wrinkle_detected, "band_wrinkled": band_wrinkled,
        "status": status, "summary": summary,
    }