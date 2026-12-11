"""Lightweight image-expansion (divergence) estimate for a microcontroller (GAP8 port candidate).

EdgeFlow idea (McGuire et al., TU Delft 2016): instead of tracking hundreds of points, squash the
image into two 1-D "edge histograms" (how much edge there is in each column, and in each row),
match each histogram with the one from an earlier frame by sliding small windows, and fit how
the matched shift grows with distance from the image centre. Growth of that shift = expansion.

Cost per frame: one pass over the image (gradient + sums) + a small 1-D search. No floating-point
heavy work; fits the GAP8 easily. This file is the reference version to check accuracy on
recorded flights before writing the C version.
"""
import numpy as np

SEARCH = 24          # px: largest shift searched (between frames 0.3 s apart)
WIN = 6              # half-size of the matching window on the histogram
STEP = 2             # match every 2nd position
LOCAL = 40           # px: width of the pieces for the local (nearest-surface) version


def roi(shape):
    h, w = shape
    return int(w * 0.25), int(w * 0.75), int(h * 0.20), int(h * 0.58)


def hists(img):
    """Edge histograms over the centre region: (columns, rows)."""
    x0, x1, y0, y1 = roi(img.shape)
    a = img[y0:y1, x0 - SEARCH - WIN:x1 + SEARCH + WIN].astype(np.int32)
    gx = np.abs(a[:, 2:] - a[:, :-2])                       # horizontal gradient
    hx = gx.sum(0)                                         # one number per column
    b = img[y0 - SEARCH - WIN:y1 + SEARCH + WIN, x0:x1].astype(np.int32)
    gy = np.abs(b[2:] - b[:-2])
    hy = gy.sum(1)                                         # one number per row
    return hx.astype(np.float64), hy.astype(np.float64)


def shifts(prev, cur):
    """For positions across the histogram: (position from centre, matched shift, confidence)."""
    n = len(prev)
    c = n / 2
    out = []
    for p in range(SEARCH + WIN, n - SEARCH - WIN, STEP):
        ref = prev[p - WIN:p + WIN + 1]
        if ref.std() < 1e-6:
            continue
        sad = np.array([np.abs(cur[p + d - WIN:p + d + WIN + 1] - ref).sum() for d in range(-SEARCH, SEARCH + 1)])
        k = int(sad.argmin())
        if 0 < k < len(sad) - 1:                           # sub-pixel: parabola through the minimum
            den = sad[k - 1] - 2 * sad[k] + sad[k + 1]
            frac = 0.5 * (sad[k - 1] - sad[k + 1]) / den if den > 0 else 0.0
        else:
            frac = 0.0
        conf = (np.median(sad) - sad[k]) / (np.median(sad) + 1e-9)   # how distinct the match is
        out.append((p - c, k - SEARCH + frac, conf))
    return np.array(out)


def fit_slope(s, min_conf=0.3):
    """Least-squares shift = a + b*x over confident matches, one round of outlier removal."""
    s = s[s[:, 2] > min_conf]
    if len(s) < 6:
        return None
    for _ in range(2):
        A = np.column_stack([np.ones(len(s)), s[:, 0]])
        coef, *_ = np.linalg.lstsq(A, s[:, 1], rcond=None)
        r = s[:, 1] - A @ coef
        keep = np.abs(r) < max(1.0, 2.5 * np.median(np.abs(r)))
        if keep.all() or keep.sum() < 6:
            break
        s = s[keep]
    return coef[1]


def divergence(ref, cur, dt, local=False, pct=75):
    """Expansion rate (1/s) between two greyscale images dt s apart, or None."""
    hx0, hy0 = hists(ref)
    hx1, hy1 = hists(cur)
    slopes = []
    for a, b in ((hx0, hx1), (hy0, hy1)):
        s = shifts(a, b)
        if not len(s):
            continue
        if not local:
            v = fit_slope(s)
            if v is not None:
                slopes.append(v)
        else:
            for lo in np.arange(s[:, 0].min(), s[:, 0].max() - LOCAL / 2, LOCAL / 2):
                v = fit_slope(s[(s[:, 0] >= lo) & (s[:, 0] < lo + LOCAL)], min_conf=0.3)
                if v is not None:
                    slopes.append(v)
    if not slopes:
        return None
    b = np.percentile(slopes, pct) if local else float(np.mean(slopes))
    return float(np.log1p(b) / dt) if b > -0.9 else None


# ---------------------------------------------------------------- Option B: banded version
def hists_banded(img, nbands=3, y1_frac=0.58):
    """Column histograms for each horizontal band, row histograms for each vertical band."""
    h, w = img.shape
    x0, x1, y0, _ = roi(img.shape)
    y1 = int(h * y1_frac)
    a = img[y0:y1, x0 - SEARCH - WIN:x1 + SEARCH + WIN].astype(np.int32)
    gx = np.abs(a[:, 2:] - a[:, :-2])
    edges = np.linspace(0, gx.shape[0], nbands + 1).astype(int)
    hx = [gx[edges[i]:edges[i + 1]].sum(0).astype(np.float64) for i in range(nbands)]
    b = img[y0 - SEARCH - WIN:y1 + SEARCH + WIN, x0:x1].astype(np.int32)
    gy = np.abs(b[2:] - b[:-2])
    edges = np.linspace(0, gy.shape[1], nbands + 1).astype(int)
    hy = [gy[:, edges[i]:edges[i + 1]].sum(1).astype(np.float64) for i in range(nbands)]
    return hx, hy


def divergence_banded(ref, cur, dt, nbands=3, pct=75, y1_frac=0.58, return_slopes=False):
    """Like divergence(local=True), but each band has its own histograms, so an obstacle that covers
    only part of the view is not diluted by far background in the other bands."""
    hx0, hy0 = hists_banded(ref, nbands, y1_frac)
    hx1, hy1 = hists_banded(cur, nbands, y1_frac)
    slopes = []
    for a, b in list(zip(hx0, hx1)) + list(zip(hy0, hy1)):
        s = shifts(a, b)
        if not len(s):
            continue
        for lo in np.arange(s[:, 0].min(), s[:, 0].max() - LOCAL / 2, LOCAL / 2):
            v = fit_slope(s[(s[:, 0] >= lo) & (s[:, 0] < lo + LOCAL)], min_conf=0.3)
            if v is not None:
                slopes.append(v)
    if not slopes:
        return None
    b = np.percentile(slopes, pct)
    d = float(np.log1p(b) / dt) if b > -0.9 else None
    return (d, slopes) if return_slopes else d


def divergence_banded_lr(ref, cur, dt, nbands=3, pct=75):
    """divergence_banded() plus separate values for the LEFT and RIGHT half of the picture
    (from the column histograms' local pieces; piece centre < 0 = left). Returns (all, left, right)."""
    hx0, hy0 = hists_banded(ref, nbands)
    hx1, hy1 = hists_banded(cur, nbands)
    allv, left, right = [], [], []
    for k, (a, b) in enumerate(list(zip(hx0, hx1)) + list(zip(hy0, hy1))):
        s = shifts(a, b)
        if not len(s):
            continue
        for lo in np.arange(s[:, 0].min(), s[:, 0].max() - LOCAL / 2, LOCAL / 2):
            v = fit_slope(s[(s[:, 0] >= lo) & (s[:, 0] < lo + LOCAL)], min_conf=0.3)
            if v is None:
                continue
            allv.append(v)
            if k < nbands:                                   # column histograms: x position
                (left if lo + LOCAL / 2 < 0 else right).append(v)
    conv = lambda vals: (float(np.log1p(np.percentile(vals, pct)) / dt)
                         if vals and np.percentile(vals, pct) > -0.9 else None)
    return conv(allv), conv(left), conv(right)


NSLICE = 7          # slices across the picture, centres at -60, -40, ..., +60 px from the middle


def slice_profile(ref, cur, dt, nbands=3):
    """Expansion rate (1/s) in each of NSLICE vertical slices across the picture (max over the bands,
    so an obstacle in only part of a slice still counts). None where nothing could be measured.
    Same as the C ef_divergence_lr() profile output."""
    hx0, _ = hists_banded(ref, nbands)
    hx1, _ = hists_banded(cur, nbands)
    best = [None] * NSLICE
    for a, b in zip(hx0, hx1):
        s = shifts(a, b)
        if not len(s):
            continue
        for lo in np.arange(s[:, 0].min(), s[:, 0].max() - LOCAL / 2, LOCAL / 2):
            v = fit_slope(s[(s[:, 0] >= lo) & (s[:, 0] < lo + LOCAL)], min_conf=0.3)
            if v is None:
                continue
            k = int(round((lo + LOCAL / 2 + 60) / 20))
            if 0 <= k < NSLICE and (best[k] is None or v > best[k]):
                best[k] = v
    return [float(np.log1p(v) / dt) if v is not None and -0.9 < v <= 0.5 else None for v in best]
