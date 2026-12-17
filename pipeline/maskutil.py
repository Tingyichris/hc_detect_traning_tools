"""遮罩 / 多邊形 / RLE 互轉工具。

重點：YOLO-seg 一個物件只能是「一條」多邊形。
盤子遮罩若有洞（菜在盤子中間）或被切成好幾塊，用「零寬度細縫」把所有輪廓接成一條，
用 cv2.fillPoly（Ultralytics 訓練時也是用它）畫回去會得到同樣的遮罩。
"""
from __future__ import annotations

import cv2
import numpy as np


# ---------------- COCO RLE ----------------
def _rle_counts_from_string(s: str) -> list[int]:
    counts, p = [], 0
    while p < len(s):
        x = k = 0
        more = 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def rle_decode(rle: dict) -> np.ndarray:
    """COCO RLE（壓縮字串或未壓縮 list）→ uint8 遮罩 (h, w)。"""
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode()
    if isinstance(counts, str):
        counts = _rle_counts_from_string(counts)
    flat = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for n in counts:
        flat[pos:pos + n] = val
        pos += n
        val ^= 1
    return flat.reshape((w, h)).T.copy()   # COCO 是 column-major


def coco_seg_to_mask(seg, h: int, w: int) -> np.ndarray:
    if isinstance(seg, dict):
        return rle_decode(seg)
    m = np.zeros((h, w), np.uint8)
    for poly in seg or []:
        if len(poly) >= 6:
            cv2.fillPoly(m, [np.asarray(poly, np.float64).reshape(-1, 2).round().astype(np.int32)], 1)
    return m


# ---------------- mask → 單一多邊形 ----------------
def _join(base: np.ndarray, other: np.ndarray) -> np.ndarray:
    """用最近點之間的零寬度細縫，把 other 接進 base。"""
    d = ((base[:, None, :] - other[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    other = np.roll(other, -j, axis=0)
    return np.concatenate([base[:i + 1], other, other[:1], base[i:]], axis=0)


def mask_to_polygon(mask: np.ndarray, eps_px: float = 0.5, min_area: float = 20.0):
    """遮罩 → 一條多邊形 (N,2) 像素座標；外輪廓 + 洞 + 其他碎塊用細縫接起來。
    eps_px：輪廓簡化容許誤差（像素）。0.5 幾乎不損失精度但點數少很多。"""
    m = (mask > 0).astype(np.uint8)
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    parts = []
    for c in contours:
        if abs(cv2.contourArea(c)) < min_area:
            continue
        if eps_px > 0:
            c = cv2.approxPolyDP(c, eps_px, True)
        c = c.reshape(-1, 2)
        if len(c) >= 3:
            parts.append(c)
    if not parts:
        return None
    parts.sort(key=lambda c: -abs(cv2.contourArea(c.astype(np.int32))))
    poly = parts[0]
    for p in parts[1:]:
        poly = _join(poly, p)
    return poly.astype(np.float64)


def polygon_to_mask(poly_px: np.ndarray, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.asarray(poly_px).round().astype(np.int32)], 1)
    return m


def mask_bbox_xyxy(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0
