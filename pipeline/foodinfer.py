"""從「挖掉菜的盤子」推算菜的形狀。

盤子多邊形本來就不含菜（菜蓋住的地方被挖掉），所以：
    菜 ≈ 盤子外圍（凸包）裡面，不屬於盤子的部分
再扣掉：別的盤子（輸送帶上盤子會互相擋到）、ROI 外的純黑區、已經畫好的菜。

推算的菜會標記 flags.auto_food = True，checked = False；看起來可疑的會附上 suspect 原因，
讓標註工具只把可疑的拿給人看。
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

AUTO_FOOD = "自動推算的菜"
VERSION = 1

SUSPECT_TEXT = {
    "small": "很小一塊，可能只是盤緣",
    "thin": "細長條，可能只是盤緣",
    "pieces": "碎成好幾塊",
    "eval": "評分用資料（val／test），請確認",
    "missing": "盤子看起來有菜，但推算不出菜的位置",
}


def _fill(pts, h, w):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.asarray(pts, float).round().astype(np.int32)], 1)
    return m


def _grow_up(img, seed, hull, blocked, side):
    """菜常常高出盤子後緣：從推算出的菜往外長，收進「和輸送帶背景顏色不同」且連在一起的像素。"""
    h, w = seed.shape
    k = max(3, int(side * 0.25))
    ring = cv2.dilate(hull, np.ones((k, k), np.uint8)) & (1 - hull) & (1 - blocked)
    if ring.sum() < 30:
        return seed
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = lab[ring > 0]
    med = np.median(bg, axis=0)
    dist = np.linalg.norm(lab - med, axis=2)
    spread = np.median(np.linalg.norm(bg - med, axis=1))
    fg = (dist > max(18.0, 3.0 * spread)).astype(np.uint8) & (1 - blocked) & (1 - hull)
    ys, xs = np.nonzero(hull)
    y0, y1, pw = ys.min(), ys.max(), xs.max() - xs.min()
    sy, sx = np.nonzero(seed)
    box = np.zeros_like(seed)       # 只往上方（盤子後緣那一側）長：高度最多盤子高度的一半，寬度不超出菜本身太多
    box[max(0, int(y0 - 0.5 * (y1 - y0))):y1 + 1, max(0, int(sx.min() - 0.1 * pw)):int(sx.max() + 0.1 * pw) + 1] = 1
    fg &= box
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    both = fg | seed
    n, cc = cv2.connectedComponents(cv2.morphologyEx(both, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    keep = np.unique(cc[seed > 0])
    keep = keep[keep > 0]
    out = (np.isin(cc, keep).astype(np.uint8) & (both | seed)) if len(keep) else seed
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (1 - blocked)


def infer_image(d: dict, img: np.ndarray, roles: dict, hull_thr: float = 0.93, eval_split: bool = False) -> dict:
    """在 LabelMe dict 裡加上推算的菜（直接修改 d）。回傳統計。已推算過的（meta.food_inferred）跳過。"""
    st = defaultdict(int)
    meta = d.setdefault("meta", {})
    if meta.get("food_inferred"):
        st["already"] += 1
        return st
    h, w = d["imageHeight"], d["imageWidth"]
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h))
    black = (img.max(axis=2) < 8).astype(np.uint8)

    groups: dict = defaultdict(lambda: {"plate": [], "food": []})
    for k, s in enumerate(d.get("shapes", [])):
        r = roles.get(s.get("label"))
        if r not in ("plate", "food") or len(s.get("points", [])) < 3 or s.get("shape_type", "polygon") != "polygon":
            continue
        gid = s.get("group_id")
        groups[("solo", k) if gid is None else gid][r].append(s)

    pm = {}
    for gid, g in groups.items():
        if not g["plate"]:
            continue
        m = np.zeros((h, w), np.uint8)
        for s in g["plate"]:
            m |= _fill(s["points"], h, w)
        pm[gid] = m
    all_plates = np.zeros((h, w), np.uint8)
    for m in pm.values():
        all_plates |= m

    new_shapes = []
    for gid, plate in pm.items():
        g = groups[gid]
        food0 = np.zeros((h, w), np.uint8)
        for s in g["food"]:
            food0 |= _fill(s["points"], h, w)
        plate = plate & (1 - food0)
        if plate.sum() < 50:
            continue
        cs, _ = cv2.findContours(plate | food0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros((h, w), np.uint8)
        cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(cs))], 1)
        hull_area = float(hull.sum())
        cand = hull & (1 - plate) & (1 - all_plates) & (1 - food0) & (1 - black)
        k = max(3, int(round(np.sqrt(hull_area) * 0.04)) | 1)          # 開運算去掉盤緣細縫，依盤子大小調整
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, cc, cst, _ = cv2.connectedComponentsWithStats(cand)
        comps = [i for i in range(1, n) if cst[i, cv2.CC_STAT_AREA] >= 0.015 * hull_area]
        plate_shapes = g["plate"]
        # 「看起來有菜卻推算不出來」：遠處小盤子的輪廓本來就鋸齒，不算；缺一大塊（< 0.85）才算
        looks_food = plate.sum() / max(1.0, hull_area) < min(hull_thr, 0.85) and hull_area > 1500
        if not comps:
            if looks_food and not g["food"]:
                for s in plate_shapes:
                    s.setdefault("flags", {})["food_suspect"] = ["missing"]
                st["suspect_missing"] += 1
            continue
        side = np.sqrt(hull_area)
        hull_cy = float(np.nonzero(hull)[0].mean())
        seed = np.isin(cc, comps).astype(np.uint8)
        grown = _grow_up(img, seed, hull, all_plates | black, side)
        n, cc, cst, _ = cv2.connectedComponentsWithStats(grown)
        comps = [i for i in range(1, n) if cst[i, cv2.CC_STAT_AREA] >= 0.015 * hull_area]
        for i in comps:
            cm = (cc == i).astype(np.uint8)
            cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cnts, key=cv2.contourArea)
            poly = cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2)
            if len(poly) < 3:
                continue
            area = float(cm.sum())
            m = cv2.moments(c)
            cy = m["m01"] / m["m00"] if m["m00"] else 0
            if area < 0.04 * hull_area and cy > hull_cy:
                st["dropped_rim"] += 1       # 盤子下半部的小缺口＝盤腳／盤緣的鋸齒，不是菜，直接略過
                continue
            why = []
            if area < 0.04 * hull_area:
                why.append("small")
            if min(cv2.minAreaRect(c)[1]) < 0.08 * side:
                why.append("thin")
            if len(comps) > 2:
                why.append("pieces")
            if eval_split:
                why.append("eval")
            new_shapes.append({"label": "food", "points": poly.astype(float).tolist(),
                               "group_id": None if isinstance(gid, tuple) else gid, "shape_type": "polygon",
                               "flags": {"auto_food": True, "checked": False, "suspect": why},
                               "description": AUTO_FOOD + ("：" + "、".join(SUSPECT_TEXT[r] for r in why) if why else "")})
            st["food"] += 1
            st["suspect"] += bool(why)
        for s in plate_shapes:
            s.setdefault("flags", {})["has_food"] = True
    d["shapes"] = d.get("shapes", []) + new_shapes
    meta["food_inferred"] = VERSION
    st["images"] += 1
    return st
