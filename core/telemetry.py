import math
from PIL import Image, ImageDraw, ImageFilter

from config import USE_BIREFNET_PRE
from schemas import normalize_garment_category

try:
    import numpy as np
except ImportError:
    np = None


def _u8_to_signed_ab(v: int) -> float:
    """แปลงค่าช่อง a*, b* ของ Pillow LAB (signed int8 ในรูป uint8: 0=กลาง, 255=-1) เป็นค่าจริง -128..127"""
    return float(v - 256 if v > 127 else v)


def _exterior_fg_mask(arr: "np.ndarray", thresh: float = 248.0) -> "np.ndarray":
    is_white = arr.mean(axis=2) >= thresh
    try:
        from scipy import ndimage
        labeled, _ = ndimage.label(is_white)
        border_labels = np.unique(np.concatenate([
            labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]
        ]))
        border_labels = border_labels[border_labels > 0]
        return ~np.isin(labeled, border_labels)
    except ImportError:
        h, w, _ = arr.shape
        m_rgb = Image.fromarray(np.stack([is_white * 255] * 3, axis=2).astype(np.uint8), mode="RGB")
        for x in range(0, w, 4):
            if m_rgb.getpixel((x, 0))[0] == 255:
                ImageDraw.floodfill(m_rgb, (x, 0), (128, 0, 0))
            if m_rgb.getpixel((x, h - 1))[0] == 255:
                ImageDraw.floodfill(m_rgb, (x, h - 1), (128, 0, 0))
        for y in range(0, h, 4):
            if m_rgb.getpixel((0, y))[0] == 255:
                ImageDraw.floodfill(m_rgb, (0, y), (128, 0, 0))
            if m_rgb.getpixel((w - 1, y))[0] == 255:
                ImageDraw.floodfill(m_rgb, (w - 1, y), (128, 0, 0))
        return np.array(m_rgb)[:, :, 0] != 128


def _box_blur_f32(img_f: "np.ndarray", r: int) -> "np.ndarray":
    """2D Box Blur แบบ Integral Image (รองรับ float ค่าลบ, O(1) ต่อพิกเซล, ใช้ NumPy ล้วน)"""
    if r <= 0:
        return img_f
    p = np.pad(img_f.astype(np.float64), ((r, r), (r, r)), mode="edge")
    k = 2 * r + 1
    cs_h = np.zeros((p.shape[0], p.shape[1] + 1), dtype=np.float64)
    np.cumsum(p, axis=1, out=cs_h[:, 1:])
    hb = (cs_h[:, k:] - cs_h[:, :-k]) / k
    cs_v = np.zeros((hb.shape[0] + 1, hb.shape[1]), dtype=np.float64)
    np.cumsum(hb, axis=0, out=cs_v[1:, :])
    return ((cs_v[k:, :] - cs_v[:-k, :]) / k).astype(np.float32)


def _norm_mid_band(L_src: "np.ndarray", zone_mask: "np.ndarray", r: int = 14) -> "np.ndarray":
    """Normalized Convolution เฉพาะภายใน zone_mask — กันแสงจากรูเจาะ/จุดขาว/ขอบตัดครึ่ง 50-50 รั่วข้ามขอบ"""
    m = zone_mask.astype(np.float32)
    num = _box_blur_f32(L_src * m, r)
    den = _box_blur_f32(m, r)
    local_mean = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
    return np.where(zone_mask, L_src - local_mean, 0.0)


def _max_autocorr_peak(sig: "np.ndarray", lag_min: int = 20, lag_max: int = 130) -> float:
    """หาความซ้ำเชิงคาบ (autocorrelation peak หลังผ่าน zero-crossing แรก) สำหรับจับปล้องเสื้อ Puffer"""
    n = len(sig)
    if n < lag_min * 2 + 10:
        return 0.0
    s = sig - np.mean(sig)
    if float(np.dot(s, s)) < 1e-3:
        return 0.0
    hi = min(lag_max, n // 2)
    passed_zero = False
    best = 0.0
    for lag in range(4, hi):
        a = s[:-lag]
        b = s[lag:]
        denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
        if denom < 1e-3:
            continue
        c = float(np.dot(a, b) / denom)
        if not passed_zero:
            if c <= 0.15:
                passed_zero = True
        elif lag >= lag_min and c > best:
            best = c
    return best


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
            if assume_white_bg and fg.sum() < 80:
                fg = np.abs(rgb_arr - 255.0).max(axis=2) > 2.5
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


def measure_wrinkle_telemetry(
    img: Image.Image,
    assume_white_bg: bool = True,
    garment_category: str = "bottom",
    is_asymmetrical_cut: bool = False,
    is_asymmetrical_silhouette: bool = False,
    has_intentional_structure: bool = False,
    is_busy_pattern_or_gloss: bool = False,
) -> dict:
    """
    วัดความยับทั้งตัว + เฉพาะโซนขอบเอว/ขอบยาง/ใต้ก้น + จับท่ายืนบิด/ชายเอียง/แขนกาง 2D
    รองรับลายทาง/ลายจุด/50-50 split (normalized convolution), ลูกไม้/ตาข่าย/Keyhole, พลีท, Puffer, หนังแก้ว และเลื่อม
    """
    if np is None:
        return {
            "wei": 0.0, "p95": 0.0, "wb_p95": 0.0,
            "crotch_p95": 0.0, "crotch_p98": 0.0, "dark_trough_p98": 0.0, "body_dark_p99": 0.0,
            "pose_iou": 1.0, "hem_diff_pct": 0.0, "wb_tilt_pct": 0.0, "top_wh_ratio": 0.0,
            "tex": 2.0, "ratio": 1.5,
            "wrinkle_detected": False, "band_wrinkled": False,
            "crotch_wrinkled": False, "pose_twisted": False, "flat_sleeve_cv": False,
            "cv_advisory_only": False, "advisory_reasons": "",
            "status": "UNAVAILABLE (numpy not installed)",
            "summary": "WrinkleTelemetry -> N/A (numpy not installed)",
        }

    def _blur_u8(ch_f32, radius: float):
        im_ch = Image.fromarray(np.clip(ch_f32, 0, 255).astype(np.uint8))
        return np.array(im_ch.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)

    src_rgb = img.convert("RGB")
    im = src_rgb.copy()
    im.thumbnail((768, 768), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32)
    h, w, _ = arr.shape

    # ใช้ BILINEAR แยกสำหรับตรวจรูเจาะสีขาวแท้ #FFFFFF เพื่อกันขอบ LANCZOS overshoot จากลายจุด/ลายทางสีขาว (RGB 242-246)
    im_bilin = src_rgb.resize((w, h), Image.Resampling.BILINEAR)
    arr_bilin = np.array(im_bilin, dtype=np.float32)

    if assume_white_bg:
        fg_raw = arr.mean(axis=2) < 248.0
        if fg_raw.sum() < 200:
            fg_mask = np.abs(arr - 255.0).max(axis=2) > 2.5
            pure_white_hole = np.zeros((h, w), dtype=bool)
        else:
            fg_mask = _exterior_fg_mask(arr, thresh=248.0)
            pure_white_hole = (arr_bilin.min(axis=2) >= 253.5)
    else:
        corners = np.array([
            arr[4, 4], arr[4, w - 5],
            arr[h // 2, 4], arr[h // 2, w - 5],
            arr[h - 5, 4], arr[h - 5, w - 5],
        ], dtype=np.float32)
        bg_med = np.median(corners, axis=0)
        fg_mask = np.linalg.norm(arr - bg_med, axis=2) > 34.0
        pure_white_hole = np.zeros((h, w), dtype=bool)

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
    mean_L = float(np.median(L[fg_mask])) if fg_mask.sum() > 50 else 50.0
    is_bright_white = (mean_L > 80.0)
    g_cat = normalize_garment_category(garment_category)

    # ตรวจจับรูเจาะพื้นหลังแท้ (#FFFFFF) สำหรับบราลูกไม้/ตาข่าย/Keyhole cutout
    hole_inside = (inner_mask & pure_white_hole) if (assume_white_bg and not is_bright_white) else np.zeros((h, w), dtype=bool)
    hole_comp_edges = 0.0
    if hole_inside.sum() > 20:
        hw_gx = np.abs(np.diff(hole_inside.astype(np.float32), axis=1, prepend=0))
        hw_gy = np.abs(np.diff(hole_inside.astype(np.float32), axis=0, prepend=0))
        hole_comp_edges = float((hw_gx + hw_gy)[inner_mask].mean()) * 100.0
    is_mesh_or_lace = (not is_bright_white and hole_comp_edges >= 2.2)

    if hole_inside.any():
        hole_dil = _blur_u8(hole_inside.astype(np.float32) * 255.0, 4.0) > 12.0
        inner_eval = inner_mask & (~hole_dil)
        if inner_eval.sum() < 300:
            inner_eval = inner_mask
    else:
        inner_eval = inner_mask

    # เบลอบาง 0.8px ก่อนหา gradient เพื่อให้ทนเกรนเซนเซอร์ (grain-invariant edge detection)
    Ls = _blur_u8(L_u8, 0.8) * (100.0 / 255.0)
    gx_s = np.abs(np.diff(Ls, axis=1, prepend=Ls[:, :1]))
    gy_s = np.abs(np.diff(Ls, axis=0, prepend=Ls[:1, :]))
    lg_s = np.hypot(gx_s, gy_s)

    sharp_px = (lg_s > 6.5).astype(np.float32) * 255.0
    sharp_graphic = _blur_u8(sharp_px, 5.0) > 16.0
    chroma_edge = np.hypot(
        np.abs(_blur_u8(a_ch, 1.5) - _blur_u8(a_ch, 10.0)),
        np.abs(_blur_u8(b_ch, 1.5) - _blur_u8(b_ch, 10.0)),
    )

    L_in = L[inner_eval]
    L_std_in = float(np.std(L_in)) if L_in.size > 0 else 0.0
    if L_in.size > 0:
        p01, p10, p50, p90, p99 = [float(np.percentile(L_in, q)) for q in (1, 10, 50, 90, 99)]
    else:
        p01 = p10 = p50 = p90 = p99 = 50.0
    huge_step_pct = float((lg_s[inner_eval] > 12.0).mean()) * 100.0 if L_in.size > 0 else 0.0
    flat_s_pct = float((lg_s[inner_eval] < 2.5).mean()) * 100.0 if L_in.size > 0 else 0.0
    ce_hi_pct = float((chroma_edge[inner_eval] >= 4.0).mean()) * 100.0 if L_in.size > 0 else 0.0

    # ตรวจความต่างแสงแบบ 2 ขั้ว (ลายขวางขาว-ดำ, ลายจุดขาวบนพื้นกรม, ตัดครึ่งขาว-ดำ 50/50)
    valley_zero = False
    if L_in.size > 200 and L_std_in >= 20.0:
        hist, _ = np.histogram(L_in, bins=20, range=(0, 100))
        hf = hist / max(1, hist.sum())
        hi_b = np.where(hf >= 0.03)[0]
        if len(hi_b) >= 2 and (hi_b.max() - hi_b.min()) >= 6:
            ms = hf[hi_b[0] + 1:hi_b[-1]]
            if len(ms) >= 3 and float(ms.min()) < 0.015:
                valley_zero = True

    is_bimodal_bw = (
        (L_std_in >= 20.0 and flat_s_pct >= 62.0 and (valley_zero or huge_step_pct >= 0.08))
        and not is_mesh_or_lace
    )
    is_allover_chroma = (ce_hi_pct >= 28.0) and (L_in.size > 200)

    L_high_blur = _blur_u8(L_u8, 1.5) * (100.0 / 255.0)
    L_mid_blur = _blur_u8(L_u8, 14.0) * (100.0 / 255.0)
    high_band = L - L_high_blur
    raw_tex = float(np.std(high_band[inner_eval])) if inner_eval.sum() > 50 else 0.0

    # ลายทางเล็กถี่ (Pinstripe): ขอบกระโดดหนาแน่น + high-freq texture สูงมาก (ไม่นับม้าลายแถบกว้าง)
    is_fine_pinstripe = (huge_step_pct >= 18.0 and raw_tex >= 8.0 and not is_bimodal_bw)

    # หนังแก้ว/ไวนิลมันเงา (Glossy Patent): พื้นดำจัด + ไฮไลต์สว่างขอบนุ่ม (ไม่ใช่แพตช์/กุ๊นขาวขอบคม)
    bright_px = inner_eval & (L > 40.0)
    bright_sharp_frac = float((lg_s[bright_px] > 10.0).mean()) if bright_px.sum() >= 30 else 1.0
    is_glossy_patent = (
        p50 < 18.0 and (p99 - p50) >= 35.0 and (p50 - p01) <= 8.0
        and ce_hi_pct < 10.0 and (not is_bimodal_bw) and bright_sharp_frac < 0.12
    )

    # คำนวณ mid_band ด้วย Normalized Convolution เพื่อกันสี/แสงจากรูเจาะ จุดขาว ลายขวาง และขอบตัดครึ่ง 50/50 รั่วข้ามขอบ
    if is_bimodal_bw:
        L_split = 0.5 * (p10 + p90)
        edge_dil = np.array(
            Image.fromarray(((lg_s > 4.5).astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(5))
        ) > 128
        dark_z = inner_eval & (L < L_split) & (~edge_dil)
        light_z = inner_eval & (L >= L_split) & (~edge_dil)
        mb_dark = _norm_mid_band(Ls, dark_z, r=18) if dark_z.sum() >= 50 else np.zeros_like(L)
        mb_light = _norm_mid_band(Ls, light_z, r=18) if light_z.sum() >= 50 else np.zeros_like(L)
        den_d = _box_blur_f32(dark_z.astype(np.float32), 18)
        den_l = _box_blur_f32(light_z.astype(np.float32), 18)
        valid_d = dark_z & (den_d > 0.05)
        valid_l = light_z & (den_l > 0.05)
        mid_band = np.where(valid_d, mb_dark, np.where(valid_l, mb_light, 0.0))
        shading_mask = valid_d | valid_l
        if shading_mask.sum() < 200:
            shading_mask = inner_eval
            mid_band = _norm_mid_band(L_high_blur, shading_mask, r=14)
    else:
        shading_mask = inner_eval & (chroma_edge < 4.0) & (~sharp_graphic)
        if shading_mask.sum() < max(300, int(inner_eval.sum() * 0.25)):
            shading_mask = inner_eval & (chroma_edge < 4.0)
        if shading_mask.sum() < 300:
            shading_mask = inner_eval
        if (shading_mask.sum() < inner_mask.sum() * 0.96) or hole_inside.any():
            mid_band = _norm_mid_band(L_high_blur, shading_mask, r=14)
        else:
            mid_band = L_high_blur - L_mid_blur

    # ตรวจจับโครงสร้างรอยพับโดยดีไซน์: จีบพลีท (bottom) & ปล้องเสื้อกันหนาว Puffer (sleeved_top)
    ys_i, xs_i = np.where(inner_eval)
    h_period, pleat_yx_ratio, puffer_ac, puffer_xy_ratio = 0.0, 1.0, 0.0, 1.0
    if len(ys_i) > 100:
        iy0, iy1, ix0, ix1 = int(ys_i.min()), int(ys_i.max()), int(xs_i.min()), int(xs_i.max())
        ih, iw = iy1 - iy0 + 1, ix1 - ix0 + 1
        sub_mb = (L_high_blur - L_mid_blur)[iy0:iy1 + 1, ix0:ix1 + 1]
        sub_m = inner_eval[iy0:iy1 + 1, ix0:ix1 + 1]
        if g_cat == "bottom":
            h_prs = []
            for ry in np.linspace(0.40, 0.88, 6):
                ri = min(ih - 1, int(ih * ry))
                cols = np.where(sub_m[ri])[0]
                if len(cols) >= 64:
                    sig = sub_mb[ri, cols[0]:cols[-1] + 1]
                    sig = sig - np.mean(sig)
                    spec = np.abs(np.fft.rfft(sig)) ** 2
                    spec[:3] = 0.0
                    if spec.sum() > 1e-2:
                        h_prs.append(float(spec.max() / spec.sum()))
            h_period = max(h_prs) if h_prs else 0.0
            low_s = slice(iy0 + int(ih * 0.40), iy1 + 1)
            low_m = inner_eval[low_s, ix0:ix1 + 1]
            if low_m.sum() > 100:
                pleat_yx_ratio = float(np.mean(gy_s[low_s, ix0:ix1 + 1][low_m])) / max(
                    float(np.mean(gx_s[low_s, ix0:ix1 + 1][low_m])), 1e-3
                )
        elif g_cat == "sleeved_top":
            row_means = []
            for ri in range(int(ih * 0.15), int(ih * 0.90)):
                rm = sub_m[ri]
                if rm.sum() >= iw * 0.30:
                    row_means.append(float(np.mean(sub_mb[ri, rm])))
            if len(row_means) >= 80:
                rm_arr = np.array(row_means)
                if float(np.std(rm_arr)) >= 1.2:
                    puffer_ac = _max_autocorr_peak(rm_arr, lag_min=20, lag_max=130)
            if puffer_ac >= 0.72:
                mid_s = slice(iy0 + int(ih * 0.20), iy0 + int(ih * 0.85))
                mid_m = inner_eval[mid_s, ix0:ix1 + 1]
                if mid_m.sum() > 100:
                    puffer_xy_ratio = float(np.mean(gx_s[mid_s, ix0:ix1 + 1][mid_m])) / max(
                        float(np.mean(gy_s[mid_s, ix0:ix1 + 1][mid_m])), 1e-3
                    )

    is_knife_pleated = (g_cat == "bottom" and h_period >= 0.85 and pleat_yx_ratio <= 0.35)
    is_puffer_baffled = (g_cat == "sleeved_top" and puffer_ac >= 0.72 and puffer_xy_ratio <= 0.65)

    # ตรวจจับผ้าเลื่อม/กลิตเตอร์วิบวับ (salt-and-pepper sparkle)
    hb_in = high_band[shading_mask]
    spark_pct = float((hb_in > 12.0).mean()) * 100.0 if hb_in.size > 100 else 0.0
    is_sequin_sparkle = (spark_pct >= 2.0 and not is_fine_pinstripe)

    mb_vals = mid_band[shading_mask]
    wei = round(float(np.std(mb_vals)), 2)
    p95 = round(float(np.percentile(np.abs(mb_vals), 95)), 2)
    body_dark_p99 = round(float(np.percentile(np.maximum(0.0, -mb_vals), 99)), 2)
    tex = round(float(np.std(hb_in)), 2) if hb_in.size > 0 else 0.0
    ratio = round(tex / max(wei, 0.01), 2)

    ys, xs = np.where(fg_mask)
    wb_p95 = 0.0
    crotch_p95 = 0.0
    crotch_p98 = 0.0
    dark_trough_p98 = 0.0
    pose_iou = 1.0
    hem_diff_pct = 0.0
    wb_tilt_pct = 0.0
    sh_tilt_pct = 0.0
    hem_signed_pct = 0.0
    hem_lin_resid_pct = 0.0
    top_wh_ratio = 0.0
    sleeve_spread = 0.0
    sleeve_outer_bot = 0.0
    band_label = "Waistband"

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
            crop_fg = fg_mask[y0:y1 + 1, x0:x1 + 1]
            hem_l = np.where(crop_fg[int(span * 0.60):, int(span_x * 0.10):int(span_x * 0.30)])[0]
            hem_r = np.where(crop_fg[int(span * 0.60):, int(span_x * 0.70):int(span_x * 0.90)])[0]
            if len(hem_l) and len(hem_r):
                hem_signed_pct = round((float(np.percentile(hem_l, 95)) - float(np.percentile(hem_r, 95))) / span * 100.0, 2)
                hem_diff_pct = round(abs(hem_signed_pct), 2)
            top_l = np.where(crop_fg[:int(span * 0.35), int(span_x * 0.08):int(span_x * 0.30)])[0]
            top_r = np.where(crop_fg[:int(span * 0.35), int(span_x * 0.70):int(span_x * 0.92)])[0]
            if len(top_l) and len(top_r):
                sh_tilt_pct = round((float(np.percentile(top_l, 5)) - float(np.percentile(top_r, 5))) / span * 100.0, 2)
            xs_prof = np.linspace(int(span_x * 0.12), int(span_x * 0.88), 15).astype(int)
            bot_pts = []
            for xp in xs_prof:
                col_y = np.where(crop_fg[int(span * 0.50):, xp])[0]
                if len(col_y):
                    bot_pts.append((float(xp), float(col_y.max())))
            if len(bot_pts) >= 6:
                bx = np.array([p[0] for p in bot_pts])
                by = np.array([p[1] for p in bot_pts])
                coef = np.polyfit(bx, by, 1)
                resid = np.abs(by - (coef[0] * bx + coef[1]))
                hem_lin_resid_pct = round(float(np.max(resid)) / span * 100.0, 2)
        else:
            band_label = "LowerTorso"
            band_mask[:int(y0 + span * 0.55), :] = False
            crop_fg = fg_mask[y0:y1 + 1, x0:x1 + 1]
            top_wh_ratio = round(span_x / span, 2)
            hem_cols = np.where(crop_fg[int(span * 0.85):int(span * 0.97), :])[1]
            torso_w = int(hem_cols.max() - hem_cols.min()) if len(hem_cols) else span_x
            sleeve_spread = round(span_x / max(1, torso_w), 2)
            outer_w = max(1, int(span_x * 0.10))
            ol = np.where(crop_fg[:, :outer_w])[0]
            orr = np.where(crop_fg[:, span_x - outer_w:])[0]
            if len(ol) and len(orr):
                sleeve_outer_bot = round(0.5 * (float(ol.max()) + float(orr.max())) / span, 2)

        if band_mask.sum() >= 60:
            wb_p95 = round(float(np.percentile(np.abs(mid_band[band_mask]), 95)), 2)

    advisory_reasons = []
    if has_intentional_structure:
        advisory_reasons.append("DESIGN_STRUCTURE_FLAG")
    if is_busy_pattern_or_gloss:
        advisory_reasons.append("BUSY_PATTERN_OR_GLOSS_FLAG")
    if is_allover_chroma:
        advisory_reasons.append(f"ALLOVER_PRINT(CE={ce_hi_pct:.0f}%)")
    if is_fine_pinstripe:
        advisory_reasons.append(f"FINE_PINSTRIPE(step={huge_step_pct:.0f}%,tex={raw_tex:.1f})")
    if is_glossy_patent:
        advisory_reasons.append(f"GLOSSY_PATENT(p50={p50:.0f},p99={p99:.0f})")
    if is_knife_pleated:
        advisory_reasons.append(f"KNIFE_PLEATS(hP={h_period:.2f},yx={pleat_yx_ratio:.2f})")
    if is_puffer_baffled:
        advisory_reasons.append(f"PUFFER_BAFFLES(ac={puffer_ac:.2f},xy={puffer_xy_ratio:.2f})")
    if is_mesh_or_lace:
        advisory_reasons.append(f"MESH_LACE(edge={hole_comp_edges:.1f}%)")
    if is_sequin_sparkle:
        advisory_reasons.append(f"SEQUIN_SPARKLE(sp={spark_pct:.1f}%)")
    cv_advisory_only = bool(advisory_reasons)
    advisory_str = ",".join(advisory_reasons)

    flags = []
    is_coarse_denim = (tex >= 4.2 and ratio >= 1.65)
    raw_band_wrinkled = (not is_coarse_denim) and (wb_p95 > 4.8)
    raw_crotch_wrinkled = (g_cat == "bottom") and (not is_coarse_denim) and (
        crotch_p95 > 4.0 or crotch_p98 > 5.5 or dark_trough_p98 > 5.2
    )
    raw_body_wrinkled = (not is_coarse_denim) and (p95 > 4.2 or wei > 2.3 or body_dark_p99 > 4.5)

    if cv_advisory_only:
        band_wrinkled = False
        crotch_wrinkled = False
        body_wrinkled = False
        wrinkle_detected = False
        flags.append(f"PATTERN_ADVISORY_ONLY ({advisory_str} -> visually verify wrinkles with eyes, do NOT hard-fail on print/pleat/gloss!)")
    else:
        band_wrinkled = raw_band_wrinkled
        crotch_wrinkled = raw_crotch_wrinkled
        body_wrinkled = raw_body_wrinkled
        wrinkle_detected = band_wrinkled or body_wrinkled or crotch_wrinkled

    whole_bra_crooked = (abs(sh_tilt_pct) >= 0.8 and (sh_tilt_pct * hem_signed_pct > 0.0))
    jagged_hem_drop = (hem_lin_resid_pct > 1.2)
    bra_twisted = (
        g_cat == "sleeveless_top"
        and hem_diff_pct > 1.6
        and (
            (whole_bra_crooked and (not is_asymmetrical_silhouette or abs(sh_tilt_pct) >= 1.5))
            or jagged_hem_drop
        )
    )
    min_bottom_iou = 0.90 if is_asymmetrical_cut else 0.95
    pose_twisted = (
        (g_cat == "bottom" and (pose_iou < min_bottom_iou or hem_diff_pct > 1.2 or wb_tilt_pct > 1.0))
        or bra_twisted
    )
    flat_sleeve_cv = (
        (g_cat == "sleeved_top")
        and (top_wh_ratio >= 1.34)
        and (sleeve_spread >= 1.68 or sleeve_outer_bot < 0.50)
    )

    if pose_twisted:
        flags.append(
            f"POSE_TWISTED_DETECTED (SymIoU={pose_iou:.3f}, HemDiff={hem_diff_pct:.1f}%, WaistTilt={wb_tilt_pct:.1f}%, ShoulderTilt={sh_tilt_pct:+.1f}% "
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
            f"BODY_WRINKLE_DETECTED (WEI={wei:.2f}L*, BodyP95={p95:.2f}L*, DarkFoldP99={body_dark_p99:.2f}L* -> iron out remaining fold shadows/creases)"
        )

    if mean_L > 93.0 or cv_advisory_only:
        tex_min = 0.0
    elif is_bright_white:
        tex_min = 0.35
    elif g_cat in ("bottom", "sleeveless_top"):
        tex_min = 0.60
    else:
        tex_min = 0.90
    if tex < tex_min:
        flags.append(f"PLASTIC_CGI_WARNING (Texture={tex:.2f}L* < {tex_min:.2f} -> restore 150MP weave grain & stitches)")

    status = "; ".join(flags) if flags else "SMOOTH_AND_REALISTIC"
    if g_cat == "bottom":
        extra_str = f", CrotchP95/98={crotch_p95:.2f}/{crotch_p98:.2f}L*, DarkFoldP98={dark_trough_p98:.2f}L*, SymIoU={pose_iou:.3f}, HemDiff={hem_diff_pct:.1f}%"
    elif g_cat == "sleeved_top":
        extra_str = f", TopW/H={top_wh_ratio:.2f}, Spread={sleeve_spread:.2f}"
    else:
        extra_str = f", HemDiff={hem_diff_pct:.1f}%, ShTilt={sh_tilt_pct:+.1f}%"
    summary = (
        f"WrinkleTelemetry -> WEI={wei:.2f}L*, BodyP95={p95:.2f}L*, DarkP99={body_dark_p99:.2f}L*, {band_label}P95={wb_p95:.2f}L*{extra_str}, "
        f"Texture={tex:.2f}L*, Tex/WEI={ratio:.2f} | Status: {status}"
    )
    return {
        "wei": wei, "p95": p95, "wb_p95": wb_p95,
        "crotch_p95": crotch_p95, "crotch_p98": crotch_p98, "dark_trough_p98": dark_trough_p98,
        "body_dark_p99": body_dark_p99,
        "pose_iou": pose_iou, "hem_diff_pct": hem_diff_pct, "wb_tilt_pct": wb_tilt_pct,
        "sh_tilt_pct": sh_tilt_pct, "hem_lin_resid_pct": hem_lin_resid_pct,
        "top_wh_ratio": top_wh_ratio, "sleeve_spread": sleeve_spread,
        "tex": tex, "ratio": ratio,
        "wrinkle_detected": wrinkle_detected, "band_wrinkled": band_wrinkled,
        "crotch_wrinkled": crotch_wrinkled, "pose_twisted": pose_twisted,
        "flat_sleeve_cv": flat_sleeve_cv,
        "cv_advisory_only": cv_advisory_only, "advisory_reasons": advisory_str,
        "status": status, "summary": summary,
    }