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
    """วัดความยับทั้งตัว (WEI, BodyP95) + แยกวัดเฉพาะโซนขอบเอว/ขอบยางล่าง/ใต้ก้น + จับท่ายืนบิด/ชายเอียง/แขนกาง 2D"""
    if np is None:
        return {
            "wei": 0.0, "p95": 0.0, "wb_p95": 0.0,
            "crotch_p95": 0.0, "crotch_p98": 0.0, "dark_trough_p98": 0.0,
            "pose_iou": 1.0, "hem_diff_pct": 0.0, "wb_tilt_pct": 0.0, "top_wh_ratio": 0.0,
            "tex": 2.0, "ratio": 1.5,
            "wrinkle_detected": False, "band_wrinkled": False,
            "crotch_wrinkled": False, "pose_twisted": False, "flat_sleeve_cv": False,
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

    # กรองขอบกราฟิก/แพตช์/กุ๊นขาว-ดำความต่างแสงจัด (Chroma = 0 ทั้งคู่เลยหลุด chroma_edge) ออกไม่ให้โดนนับเป็นรอยยับ
    gx = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    gy = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
    luma_grad = np.hypot(gx, gy)
    sharp_px = (luma_grad > 8.5).astype(np.float32) * 255.0
    sharp_graphic = _blur_u8(sharp_px, 6.0) > 18.0

    shading_mask = inner_mask & (chroma_edge < 4.0) & (~sharp_graphic)
    if shading_mask.sum() < max(300, int(inner_mask.sum() * 0.25)):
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

    ys, xs = np.where(fg_mask)
    wb_p95 = 0.0
    crotch_p95 = 0.0
    crotch_p98 = 0.0
    dark_trough_p98 = 0.0
    pose_iou = 1.0
    hem_diff_pct = 0.0
    wb_tilt_pct = 0.0
    top_wh_ratio = 0.0
    band_label = "Waistband"
    g_cat = normalize_garment_category(garment_category)
    mean_L = float(np.median(L[fg_mask])) if fg_mask.sum() > 50 else 50.0
    is_bright_white = (mean_L > 80.0)

    if len(ys) > 100:
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        span = max(1, y1 - y0)
        span_x = max(1, x1 - x0)
        band_mask = shading_mask.copy()

        if g_cat == "bottom":
            band_label = "Waistband"
            band_mask[:int(y0 + span * 0.03), :] = False
            band_mask[int(y0 + span * 0.25):, :] = False

            # (1) โซนเจาะจง เป้า / ใต้ก้น / ต้นขาด้านใน (จับรอยพับเฉพาะจุดที่ค่าเฉลี่ยทั้งตัวมองไม่เห็น)
            crotch_mask = shading_mask.copy()
            crotch_mask[:int(y0 + span * 0.48), :] = False
            crotch_mask[int(y0 + span * 0.85):, :] = False
            crotch_mask[:, :int(x0 + span_x * 0.18)] = False
            crotch_mask[:, int(x0 + span_x * 0.82):] = False
            if crotch_mask.sum() >= 50:
                crotch_vals = mid_band[crotch_mask]
                crotch_p95 = round(float(np.percentile(np.abs(crotch_vals), 95)), 2)
                crotch_p98 = round(float(np.percentile(np.abs(crotch_vals), 98)), 2)
                dark_trough_p98 = round(float(np.percentile(np.maximum(0.0, -crotch_vals), 98)), 2)

            # (2) ตรวจท่ายืนบิด / สะโพกเบี้ยว / ชายขาไม่เท่ากัน (กางเกงตรงปกติ IoU >= 0.98)
            crop_fg = fg_mask[y0:y1 + 1, x0:x1 + 1]
            flipped = crop_fg[:, ::-1]
            pose_iou = round(float((crop_fg & flipped).sum()) / max(1.0, float((crop_fg | flipped).sum())), 3)
            mid_x = crop_fg.shape[1] // 2
            left_ys = np.where(crop_fg[:, :mid_x])[0]
            right_ys = np.where(crop_fg[:, mid_x:])[0]
            if len(left_ys) and len(right_ys):
                hem_diff_pct = round(abs(int(left_ys.max()) - int(right_ys.max())) / span * 100.0, 2)
            wb_l = np.where(crop_fg[:int(span * 0.30), int(span_x * 0.18):int(span_x * 0.35)])[0]
            wb_r = np.where(crop_fg[:int(span * 0.30), int(span_x * 0.65):int(span_x * 0.82)])[0]
            if len(wb_l) and len(wb_r):
                wb_tilt_pct = round(abs(float(np.percentile(wb_l, 5)) - float(np.percentile(wb_r, 5))) / span * 100.0, 2)

        elif g_cat == "sleeveless_top":
            band_label = "Underband"
            band_mask[:int(y0 + span * 0.72), :] = False
            # ตรวจชายขอบล่างบราเอียง/เบี้ยวแบบภาพวางพื้น (2D flat-lay cutout)
            crop_fg = fg_mask[y0:y1 + 1, x0:x1 + 1]
            hem_l = np.where(crop_fg[int(span * 0.60):, int(span_x * 0.10):int(span_x * 0.30)])[0]
            hem_r = np.where(crop_fg[int(span * 0.60):, int(span_x * 0.70):int(span_x * 0.90)])[0]
            if len(hem_l) and len(hem_r):
                hem_diff_pct = round(abs(float(np.percentile(hem_l, 95)) - float(np.percentile(hem_r, 95))) / span * 100.0, 2)
        else:
            band_label = "LowerTorso"
            band_mask[:int(y0 + span * 0.55), :] = False
            # (3) ตรวจเสื้อแขนสั้นกางแขนแบน 2D (3D แขนตก W/H ~1.10-1.25 | 2D แขนกาง W/H >= 1.34)
            top_wh_ratio = round(span_x / span, 2)

        if band_mask.sum() >= 60:
            wb_p95 = round(float(np.percentile(np.abs(mid_band[band_mask]), 95)), 2)

    flags = []
    is_coarse_denim = (tex >= 4.2 and ratio >= 1.65)
    band_wrinkled = (wb_p95 > 4.8)
    crotch_wrinkled = (g_cat == "bottom") and (not is_coarse_denim) and (
        crotch_p95 > 4.0 or crotch_p98 > 5.5 or dark_trough_p98 > 5.2
    )
    body_wrinkled = (not is_coarse_denim) and (p95 > 4.2 or wei > 2.3)
    wrinkle_detected = band_wrinkled or body_wrinkled or crotch_wrinkled
    pose_twisted = (
        (g_cat == "bottom" and (pose_iou < 0.95 or hem_diff_pct > 1.2 or wb_tilt_pct > 1.0))
        or (g_cat == "sleeveless_top" and hem_diff_pct > 1.6)
    )
    flat_sleeve_cv = (g_cat == "sleeved_top") and (top_wh_ratio >= 1.34)

    if pose_twisted:
        flags.append(
            f"POSE_TWISTED_DETECTED (SymIoU={pose_iou:.3f}, HemDiff={hem_diff_pct:.1f}%, WaistTilt={wb_tilt_pct:.1f}% "
            "-> MUST stand straight 0° symmetrical with level horizontal hem, NOT tilted/hip-popped!)"
        )
    if flat_sleeve_cv:
        flags.append(
            f"FLAT_2D_SLEEVES_DETECTED (W/H={top_wh_ratio:.2f} >= 1.34 "
            "-> sleeves splayed like 2D flat-lay, MUST drape steeply downward 10-20°!)"
        )
    if band_wrinkled:
        flags.append(
            f"BAND_WRINKLE_DETECTED ({band_label}P95={wb_p95:.2f}L* > 4.8 -> stretch {band_label.lower()} 100% drum-tight & smooth)"
        )
    if crotch_wrinkled:
        flags.append(
            f"CROTCH_GLUTE_WRINKLE_DETECTED (CrotchP95={crotch_p95:.2f}L*, P98={crotch_p98:.2f}L*, DarkFoldP98={dark_trough_p98:.2f}L* "
            "-> airbrush out localized under-glute/crotch fold shadows)"
        )
    if body_wrinkled:
        flags.append(
            f"BODY_WRINKLE_DETECTED (WEI={wei:.2f}L*, BodyP95={p95:.2f}L* -> iron out remaining fold shadows/creases)"
        )

    # ผ้าสีขาวสว่าง (L* > 80) หรือผ้า Nylon-Spandex ผิวเรียบ (bottom) ค่า tex จะต่ำกว่าผ้าคอตตอนเป็นปกติ — กันเตือน PLASTIC มั่ว
    if is_bright_white:
        tex_min = 0.35
    elif g_cat == "bottom":
        tex_min = 0.65
    else:
        tex_min = 0.90
    if tex < tex_min:
        flags.append(f"PLASTIC_CGI_WARNING (Texture={tex:.2f}L* < {tex_min:.2f} -> restore 150MP weave grain & stitches)")

    status = "; ".join(flags) if flags else "SMOOTH_AND_REALISTIC"
    if g_cat == "bottom":
        extra_str = f", CrotchP95/98={crotch_p95:.2f}/{crotch_p98:.2f}L*, DarkFoldP98={dark_trough_p98:.2f}L*, SymIoU={pose_iou:.3f}, HemDiff={hem_diff_pct:.1f}%"
    elif g_cat == "sleeved_top":
        extra_str = f", TopW/H={top_wh_ratio:.2f}"
    else:
        extra_str = f", HemDiff={hem_diff_pct:.1f}%"
    summary = (
        f"WrinkleTelemetry -> WEI={wei:.2f}L*, BodyP95={p95:.2f}L*, {band_label}P95={wb_p95:.2f}L*{extra_str}, "
        f"Texture={tex:.2f}L*, Tex/WEI={ratio:.2f} | Status: {status}"
    )
    return {
        "wei": wei, "p95": p95, "wb_p95": wb_p95,
        "crotch_p95": crotch_p95, "crotch_p98": crotch_p98, "dark_trough_p98": dark_trough_p98,
        "pose_iou": pose_iou, "hem_diff_pct": hem_diff_pct, "wb_tilt_pct": wb_tilt_pct,
        "top_wh_ratio": top_wh_ratio,
        "tex": tex, "ratio": ratio,
        "wrinkle_detected": wrinkle_detected, "band_wrinkled": band_wrinkled,
        "crotch_wrinkled": crotch_wrinkled, "pose_twisted": pose_twisted,
        "flat_sleeve_cv": flat_sleeve_cv,
        "status": status, "summary": summary,
    }