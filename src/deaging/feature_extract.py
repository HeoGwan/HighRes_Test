import cv2
import numpy as np


def _to_float32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def _prepare_mask(mask: np.ndarray | None, shape_hw: tuple, erode_ksize: int = 0) -> np.ndarray | None:
    if mask is None:
        return None

    m = np.asarray(mask)
    if m.ndim != 2:
        m = np.squeeze(m)
        if m.ndim != 2:
            raise ValueError(f"mask must be 2D (H,W), got {m.shape}")

    H, W = shape_hw
    if m.shape[0] != H or m.shape[1] != W:
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

    m = _to_float32(m)
    mx = float(np.max(m)) if m.size else 0.0
    thr = 127.0 if mx > 1.5 else 0.5
    m = (m > thr).astype(np.float32)

    if erode_ksize and erode_ksize > 0:
        k = int(erode_ksize)
        k = k if (k % 2 == 1) else (k + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.erode(m, kernel, iterations=1).astype(np.float32)

    return m


def normalize_by_percentile(
    src: np.ndarray, mask: np.ndarray | None = None, p: tuple = (2, 98)
) -> np.ndarray:
    x = np.asarray(src)
    if x.ndim != 2:
        x = np.squeeze(x)
        if x.ndim != 2:
            raise ValueError(f"src must be 2D (H,W), got {x.shape}")

    x = _to_float32(x)

    if mask is not None:
        m = _prepare_mask(mask, (x.shape[0], x.shape[1]), erode_ksize=0)
        vals = x[m > 0.5].ravel()
    else:
        vals = x.ravel()

    vals = vals[np.isfinite(vals)]
    if vals.size < 32:
        out = np.zeros_like(x, dtype=np.float32)
        if mask is not None:
            out[m <= 0.5] = 0.0
        return out

    lo, hi = np.percentile(vals, p)
    if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi <= lo):
        out = np.zeros_like(x, dtype=np.float32)
        if mask is not None:
            out[m <= 0.5] = 0.0
        return out

    denom = max(1e-6, float(hi - lo))
    out = (x - float(lo)) / denom
    out = np.clip(out, 0.0, 1.0).astype(np.float32)

    if mask is not None:
        out[m <= 0.5] = 0.0
    return out


def get_wrinkle_map(img_gray: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Gabor + Laplacian 융합 주름 맵. 출력: (H,W) float32 [0,1]"""
    g = np.asarray(img_gray)
    if g.ndim != 2:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    g = _to_float32(g)

    H, W = g.shape[:2]
    m = _prepare_mask(mask, (H, W), erode_ksize=3) if mask is not None else None

    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    lap = np.abs(lap)

    ksize = 31
    gabor_sum = np.zeros((H, W), dtype=np.float32)
    for theta_deg in (0, 45, 90, 135):
        theta = np.deg2rad(theta_deg)
        for lam in (4.0, 8.0):
            for sigma in (2.0, 3.0):
                kern = cv2.getGaborKernel(
                    (ksize, ksize), sigma, theta, lam, 0.5, 0, ktype=cv2.CV_32F
                )
                fimg = cv2.filter2D(g, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT101)
                gabor_sum += np.abs(fimg)

    lap_n = normalize_by_percentile(lap, m, p=(2, 98))
    gab_n = normalize_by_percentile(gabor_sum, m, p=(2, 98))

    wr = 0.6 * lap_n + 0.4 * gab_n
    wr = np.clip(wr, 0.0, 1.0).astype(np.float32)
    if m is not None:
        wr[m <= 0.5] = 0.0
    return wr


def get_pore_map(img_gray: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """DoG 기반 모공 강조 맵. 출력: (H,W) float32 [0,1]"""
    g = np.asarray(img_gray)
    if g.ndim != 2:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    g = _to_float32(g)

    H, W = g.shape[:2]
    m = _prepare_mask(mask, (H, W), erode_ksize=3) if mask is not None else None

    g1 = cv2.GaussianBlur(g, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT101)
    g2 = cv2.GaussianBlur(g, (0, 0), 2.5, borderType=cv2.BORDER_REFLECT101)
    dog = np.abs(g1 - g2).astype(np.float32)

    pore = normalize_by_percentile(dog, m, p=(5, 95))
    pore = np.clip(pore, 0.0, 1.0).astype(np.float32)
    if m is not None:
        pore[m <= 0.5] = 0.0
    return pore


def get_redness_map(img_bgr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """LAB a채널 기반 홍조 맵. 출력: (H,W) float32 [0,1]"""
    bgr = np.asarray(img_bgr)
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"img_bgr must be (H,W,3), got {bgr.shape}")

    H, W = bgr.shape[:2]
    m = _prepare_mask(mask, (H, W), erode_ksize=3) if mask is not None else None

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, _ = cv2.split(lab)
    pos_a = np.maximum(a - 128.0, 0.0).astype(np.float32)

    sm = None
    try:
        from cv2.ximgproc import guidedFilter  # type: ignore
        sm = guidedFilter(guide=L, src=pos_a, radius=15, eps=0.01)
    except Exception:
        try:
            sm = cv2.bilateralFilter(pos_a, d=0, sigmaColor=25, sigmaSpace=7)
        except Exception:
            sm = None

    if sm is None:
        sm = cv2.GaussianBlur(pos_a, (0, 0), 5, borderType=cv2.BORDER_REFLECT101)

    red = normalize_by_percentile(sm, m, p=(2, 98))
    red = np.clip(red, 0.0, 1.0).astype(np.float32)
    if m is not None:
        red[m <= 0.5] = 0.0
    return red
