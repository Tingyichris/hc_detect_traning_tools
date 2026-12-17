"""盤子精修：模型給的遮罩太粗（例如舊模型只會畫方框）時，用顏色在框內找出真正的盤面。

原理：盤子是單一顏色、輸送帶是暗的、菜的顏色和盤子不同。
  1. 在外框內接橢圓的「外圈環帶」取樣（那裡幾乎都是盤緣）→ 估計盤子顏色
  2. 框內和盤子顏色接近的像素 = 盤面（菜、輸送帶、反光自然被排除）
  3. 形態學清雜點、只留和盤子相連的區塊、補小洞（大洞＝菜，保留）
  4. 結果不合理（太小、太大、和原本差太多）就放棄，維持原本遮罩並送審

用法（單獨使用）：
    python pipeline/refine.py 20261217_130758     # 精修某次錄影已存的標註（會先備份 json）
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def boxiness(mask: np.ndarray) -> float:
    """遮罩面積 / 外框面積。橢圓約 0.785，方框 1.0。"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0
    return len(xs) / float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))


def refine_plate(img: np.ndarray, mask: np.ndarray, others: np.ndarray | None = None,
                 tol: float = 2.8, min_tol: float = 14.0):
    """img: BGR；mask: 這個盤子目前的遮罩 (bool/uint8, 同 img 大小)；others: 其他盤子的遮罩（避免搶到隔壁盤）。
    回傳 (新遮罩 bool, 狀態字串)。狀態 'ok' 才代表有精修成功。"""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return mask.astype(bool), "too_small"
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    crop = img[y0:y1, x0:x1]
    lab = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    valid = crop.max(2) > 8                                    # ROI 外的純黑不算

    # 內接橢圓的外圈環帶（正規化半徑 0.70~0.95）
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    r = np.sqrt(((xx + 0.5 - bw / 2) / (bw / 2)) ** 2 + ((yy + 0.5 - bh / 2) / (bh / 2)) ** 2)
    inbox = mask[y0:y1, x0:x1] > 0
    ring = (r > 0.70) & (r < 0.95) & valid & inbox
    if others is not None:
        ring &= ~(others[y0:y1, x0:x1] > 0)
    if ring.sum() < 40:
        return mask.astype(bool), "no_ring"

    # 盤子顏色：環帶像素分 3 群，取最大的一群（盤緣佔多數，菜或輸送帶是少數）
    samp = lab[ring]
    if len(samp) > 4000:
        samp = samp[np.random.default_rng(0).choice(len(samp), 4000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, lbl, cen = cv2.kmeans(samp, 3, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    big = np.bincount(lbl.ravel(), minlength=3).argmax()
    pts = samp[lbl.ravel() == big]
    color = np.median(pts, 0)

    # 色差：a、b（色相）權重高，L（亮度，會受陰影/反光影響）權重低
    wgt = np.array([0.3, 1.0, 1.0], np.float32)
    spread = np.median(np.sqrt((((pts - color) * wgt) ** 2).sum(1)))
    thr = max(min_tol, tol * spread * 1.4826)
    dist = np.sqrt((((lab - color) * wgt) ** 2).sum(2))
    m = ((dist < thr) & valid).astype(np.uint8)

    # 允許比原本的框稍微大一點點（框可能切太緊），但不要跑出去太多
    k = max(3, int(round(min(bw, bh) * 0.04)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if others is not None:
        m[others[y0:y1, x0:x1] > 0] = 0

    # 只留和環帶相連的區塊（盤子），去掉框角落同色的雜訊
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask.astype(bool), "empty"
    keep = np.zeros(n, bool)
    ring_hits = np.bincount(cc[ring], minlength=n)
    tot = max(1, ring_hits[1:].sum())
    biggest = stats[1:, cv2.CC_STAT_AREA].max()
    for i in range(1, n):     # 菜可能把盤子切成幾塊，大塊都留；零碎小塊丟掉
        if ring_hits[i] > 0.08 * tot and stats[i, cv2.CC_STAT_AREA] > 0.20 * biggest:
            keep[i] = True
    m = keep[cc].astype(np.uint8)

    # 補小洞（反光、雜點）；大洞是菜，保留
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    area = m.sum()
    if hier is not None:
        for c, h in zip(cnts, hier[0]):
            if h[3] == -1:
                continue
            hole = np.zeros_like(m)
            cv2.drawContours(hole, [c], -1, 1, -1)
            hole_px = crop[hole > 0]
            bright = len(hole_px) and np.median(hole_px.max(1)) > 200 and np.median(hole_px.min(1)) > 170
            # 小洞、或整塊接近白色的反光 → 補回盤子；其他大洞是菜，保留
            if cv2.contourArea(c) < 0.03 * area or (bright and cv2.contourArea(c) < 0.10 * area):
                cv2.drawContours(m, [c], -1, 1, -1)
    # 邊緣稍微平滑
    m = cv2.medianBlur(m * 255, 5) > 127

    # 合理性檢查
    ell_area = np.pi * bw * bh / 4
    a = m.sum()
    if a < 0.25 * ell_area:
        return mask.astype(bool), "too_small"
    if a > 1.02 * bw * bh * 0.98 and boxiness(m) > 0.95:
        return mask.astype(bool), "still_box"
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = m
    return out, "ok"


def plate_like(img, m) -> bool:
    """自動補盤子前的檢查（寧可不補，也不要補錯）：
    外輪廓（凸包，菜挖掉的缺口不算）要像橢圓，顏色要和周圍的輸送帶明顯不同。"""
    m8 = m.astype(np.uint8)
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    hull = cv2.convexHull(np.concatenate(cnts))
    if len(hull) < 5:
        return False
    x, y, w, h = cv2.boundingRect(hull)
    ha = cv2.contourArea(hull)
    if not (0.70 <= ha / max(1, w * h) <= 0.86):             # 橢圓約 0.785；梯形、方塊會更高
        return False
    if m8.sum() < 0.45 * ha:                                   # 大半都不是盤子顏色 → 不可信
        return False
    hm = np.zeros_like(m8)
    cv2.drawContours(hm, [hull], -1, 1, -1)
    ell = np.zeros_like(m8)
    cv2.ellipse(ell, cv2.fitEllipse(hull), 1, -1)
    inter, union = (ell & hm).sum(), (ell | hm).sum()
    if union == 0 or inter / union < 0.78:                     # 外輪廓要接近橢圓（實測真盤子 >0.83、輸送帶 <0.55）
        return False
    k = max(5, int(0.12 * min(w, h)) | 1)
    ring = (cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - hm > 0) & (img.max(2) > 8)
    inner = cv2.erode(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    if ring.sum() < 30 or inner.sum() < 30:
        return False
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(np.median(lab[inner], 0) - np.median(lab[ring], 0))) > 25


def refine_all(img, masks: list[np.ndarray], mode: str = "auto", box_thr: float = 0.88):
    """一張圖的所有盤子一起精修。mode: auto（遮罩像方框才修）/ always / off。
    回傳 [(新遮罩, 狀態)]；狀態 'skip' 代表沒有修。"""
    if mode == "off" or not masks:
        return [(m.astype(bool), "skip") for m in masks]
    out = []
    for i, m in enumerate(masks):
        if mode == "auto" and boxiness(m) < box_thr:
            out.append((m.astype(bool), "skip"))
            continue
        others = np.zeros(m.shape, bool)
        for j, o in enumerate(masks):
            if j != i:
                others |= o.astype(bool)
        others &= ~m.astype(bool)
        out.append(refine_plate(img, m, others))
    return out


def refine_session(session_dir: Path, mode: str = "always"):
    """把已存的標註（jpg + json）重新精修，json 先備份成 .json.bak。"""
    from common import load_config, plate_geometry, read_json, write_json, make_labelme
    cfg = load_config()
    stat = {}
    for jp in sorted(session_dir.glob("*/*.json")):
        d = read_json(jp)
        img = cv2.imread(str(jp.with_suffix(".jpg")))
        if img is None:
            continue
        h, w = img.shape[:2]
        groups: dict = {}
        for s in d["shapes"]:
            if s["label"] == "plate" and len(s["points"]) >= 3:
                groups.setdefault(s.get("group_id"), []).append(s)
        if not groups:
            continue
        gids = list(groups)
        masks = []
        for g in gids:
            m = np.zeros((h, w), np.uint8)
            for s in groups[g]:
                cv2.fillPoly(m, [np.asarray(s["points"]).round().astype(np.int32)], 1)
            masks.append(m > 0)
        res = refine_all(img, masks, mode)
        new_shapes = [s for s in d["shapes"] if s["label"] not in ("plate", "food")]
        for g, (m, st) in zip(gids, res):
            stat[st] = stat.get(st, 0) + 1
            old_desc = groups[g][0].get("description", "")
            geo = plate_geometry(m.astype(np.uint8), cfg["food_hull_ratio"])
            if geo is None:
                continue
            p = {"tid": g if g is not None else 0, "conf": 1.0, "reasons": [], **geo}
            shp = make_labelme("", h, w, [p], [], {})["shapes"]
            for s in shp:
                if s["label"] == "plate":
                    s["description"] = old_desc if st != "ok" else ("色彩精修｜" + str(old_desc))
                if g is None:
                    s["group_id"] = None
            new_shapes += shp
        bak = jp.with_suffix(".json.bak")
        if not bak.exists():
            shutil.copy2(jp, bak)
        d["shapes"] = new_shapes
        write_json(jp, d)
    return stat


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("session", help="錄影資料夾名稱（work/sessions 底下）或完整路徑")
    ap.add_argument("--mode", default="always", choices=["auto", "always"])
    a = ap.parse_args()
    from common import load_config
    p = Path(a.session)
    if not p.exists():
        p = Path(load_config()["sessions_dir"]) / a.session
    print(refine_session(p, a.mode))
