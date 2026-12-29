"""描邊：知道盤子大概在哪之後，把盤子和菜的輪廓描出來。可以選由誰描：

    mine    你自己訓練的模型（config 的 model）
    sam2    SAM 2（小，每盤約 2～3 秒）  models/sam2.1_t.pt
    sam2b   SAM 2（大，每盤約 5 秒，難的盤子用）  models/sam2.1_b.pt
    color   只用盤子的顏色（原本的智慧框選）

SAM 2 只會描、不會認：要先告訴它盤子和菜的大概位置（框）。
盤子的框：標註畫面上拉的框，或已經有的標記；
菜的框：已經有的標記；沒有就用你的模型找，再不行才用顏色推算。
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from common import box_iou, class_roles, plate_geometry
from foodinfer import infer_image
from refine import refine_all, refine_plate

ENGINES = {"mine": "我的權重", "sam2": "SAM 2", "sam2b": "SAM 2 大", "color": "只用顏色"}
SAM_FILES = {"sam2": "sam2.1_t.pt", "sam2b": "sam2.1_b.pt"}
SIDE = 1024                     # 盤子放大到這個大小才描，小盤子的邊緣才會準
_models: dict = {}
_cache: dict = {}               # 自己的模型一次看整張圖：同一張圖只跑一次
_lock = threading.Lock()        # 一次只跑一個，避免記憶體不夠


def sam_path(cfg, engine) -> Path:
    return Path(cfg["models_dir"]) / SAM_FILES[engine]


def available(cfg) -> list[dict]:
    """可以選的描邊方式（模型檔不在的不列出來）"""
    ok = {"mine": Path(cfg["model"]).exists(), "color": True, **{k: sam_path(cfg, k).exists() for k in SAM_FILES}}
    return [{"key": k, "name": n} for k, n in ENGINES.items() if ok[k]]


def _model(cfg, engine):
    path = Path(cfg["model"]) if engine == "mine" else sam_path(cfg, engine)
    if not path.exists():
        raise FileNotFoundError(f"找不到模型檔：{path}")
    key = (str(path), path.stat().st_mtime)
    if key not in _models:
        from ultralytics import SAM, YOLO
        for k in [k for k in _models if k[0] != str(Path(cfg["model"])) or k[0] == str(path)]:
            del _models[k]                     # 大小兩個 SAM 不同時佔記憶體；換版後丟掉舊的
        _models[key] = (YOLO if engine == "mine" else SAM)(str(path))
    return _models[key]


# ---------------- 遮罩小工具 ----------------
def _el(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _open(a, n):
    return cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, _el(n)) > 0


def _close(a, n):
    p = cv2.copyMakeBorder(a.astype(np.uint8), n, n, n, n, cv2.BORDER_CONSTANT)
    return cv2.morphologyEx(p, cv2.MORPH_CLOSE, _el(n))[n:-n, n:-n] > 0


def _grow(a, n):
    return cv2.dilate(a.astype(np.uint8), _el(n)) > 0


def _big(a, min_area):
    n, c, st, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8))
    return np.isin(c, [j for j in range(1, n) if st[j, 4] >= min_area])


def _filled(a):
    out = np.zeros(a.shape, np.uint8)
    cs, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out > 0


def _foot(a):
    """盤腳：盤緣以下突然變窄的部分補成完整一塊（遠的盤子，盤腳和盤面中間常有一道暗縫）；再下面細長的倒影切掉。"""
    if not a.any():
        return a
    ext = np.zeros(a.shape[0], int)
    for r in np.nonzero(a.any(1))[0]:
        x = np.nonzero(a[r])[0]
        ext[r] = x[-1] - x[0] + 1
    r0, rows = int(np.argmax(ext)), np.nonzero(ext)[0]
    wide, first, last = ext[r0], int(rows[0]), int(rows[-1])
    rf = next((r for r in range(r0, last + 1) if ext[r] < 0.8 * wide), None)
    if rf is None:
        return a
    if last - rf > 20:
        w0 = np.percentile(ext[rf + int(0.3 * (last - rf)):last + 1], 80)
        rf = next((r for r in range(rf, last + 1) if ext[r] <= 1.06 * w0), rf)
    f = a.copy()
    f[:rf] = False
    if f.sum() < 250:
        return a
    e = ext[rf:last + 1]
    fw = np.percentile(e[e > 0], 85)
    m = rf + int(np.argmax(e >= fw))
    low = [r for r in range(m, last + 1) if ext[r] < 0.62 * fw]
    if low and last - low[0] > 0.12 * (last - first) + 10 and (ext[low[0]:last + 1] < 0.62 * fw).mean() > 0.8:
        f[low[0]:] = False
        a = a.copy()
        a[low[0]:] = False
    ys, xs = np.nonzero(f)
    if len(xs) < 250:
        return a
    q = np.zeros(a.shape, np.uint8)
    cv2.fillPoly(q, [cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))], 1)
    return a | (q > 0)


def _box_mask(box, h, w):
    x0, y0, x1, y1 = box
    m = np.zeros((h, w), np.uint8)
    m[max(0, int(y0)):int(np.ceil(y1)), max(0, int(x0)):int(np.ceil(x1))] = 1
    return m


def _polys(mask, eps, min_area):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in sorted(cs, key=lambda c: -cv2.contourArea(c)):
        p = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
        if len(p) >= 3 and cv2.contourArea(c) >= min_area:
            out.append(p)
    return out


def _foods_from_plate(cfg, img, plate):
    """用「盤子缺的那一塊」推算菜（和切圖時一樣）。回傳菜的多邊形。"""
    g = plate_geometry(plate.astype(np.uint8), cfg.get("food_hull_ratio", 0.93))
    if g is None:
        return []
    h, w = plate.shape
    d = {"imageHeight": h, "imageWidth": w, "meta": {},
         "shapes": [{"label": "plate", "points": p.tolist(), "group_id": 1} for p in g["outers"]]}
    infer_image(d, img, {"plate": "plate", "food": "food"}, cfg.get("food_hull_ratio", 0.93))
    out = [np.asarray(p, float) for p in g["holes"]]            # 菜在盤子正中間：遮罩上的洞
    out += [np.asarray(s["points"], float) for s in d["shapes"] if s["label"] == "food"]
    x = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    keep = []
    for p in out:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [p.round().astype(np.int32)], 1)
        v = x[m > 0]
        small = m.sum() < 0.015 * plate.sum()
        glare = np.median(v[:, 2]) > 200 and np.percentile(v[:, 1], 75) < 70 and m.sum() < 0.12 * plate.sum()
        if not small and not glare:                             # 整塊白白的小區域是反光
            keep.append(p)
    return keep


def _merge(boxes, gap):
    """靠在一起的提示框合成一個（同一塊菜常被切成好幾片）"""
    bs = [list(map(float, b)) for b in boxes]
    i = 0
    while i < len(bs):
        j = i + 1
        while j < len(bs):
            a, b = bs[i], bs[j]
            if min(a[2], b[2]) - max(a[0], b[0]) > -gap and min(a[3], b[3]) - max(a[1], b[1]) > -gap:
                bs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                del bs[j]
                i, j = 0, 0
            j += 1
        i += 1
    return bs


# ---------------- 三種描法：回傳 (盤子多邊形, 菜多邊形) 或 None ----------------
def _by_color(cfg, img, box, others=None):
    h, w = img.shape[:2]
    m, st = refine_plate(img, _box_mask(box, h, w), others)
    if st != "ok":
        return None
    return _polys(m, 0.5, 20), _foods_from_plate(cfg, img, m)


def _by_mine(cfg, img, box, key=None):
    h, w = img.shape[:2]
    ck = (key, cfg["model"], Path(cfg["model"]).stat().st_mtime) if key else None
    if ck is None or ck not in _cache:
        r = _model(cfg, "mine").predict(img, imgsz=cfg["imgsz"], conf=cfg["conf_low"], device=cfg["device"],
                                        retina_masks=True, verbose=False)[0]
        roles, ms = class_roles(cfg), []
        if r.masks is not None:
            for m, c in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.int().tolist()):
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                if m.any():
                    ms.append((roles.get(str(r.names.get(c)), "plate"), m))
        plates = [m for ro, m in ms if ro == "plate"]
        plates = [m for m, _ in refine_all(img, plates, cfg.get("refine", "auto"), cfg.get("refine_box_thr", 0.88))]
        res = (plates, [m for ro, m in ms if ro == "food"])
        _cache.clear()
        if ck:
            _cache[ck] = res
    else:
        res = _cache[ck]
    plates, foods = res

    def bb(m):
        ys, xs = np.nonzero(m)
        return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else [0, 0, 0, 0]
    if not plates:
        return None
    m = max(plates, key=lambda m: box_iou(bb(m), box))
    if box_iou(bb(m), box) < 0.4:
        return None                               # 我的模型在這裡沒有找到盤子
    hull = np.zeros((h, w), np.uint8)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(cs))], 1)
    mine = [f for f in foods if (f & (hull > 0)).sum() > 0.5 * f.sum()]      # 模型自己認得菜就用它的
    fp = [p for f in mine for p in _polys(f, 0.5, 20)] if mine else _foods_from_plate(cfg, img, m)
    return _polys(m, 0.5, 20), fp


def _by_sam(cfg, img, box, foods, engine, key=None):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    q = 0.2 * max(x1 - x0, y1 - y0)
    a, b, c, e = int(max(0, x0 - q)), int(max(0, y0 - q)), int(min(w, x1 + q)), int(min(h, y1 + q))
    crop = img[b:e, a:c]
    s = SIDE / max(crop.shape[:2])
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    bh, bw = big.shape[:2]
    color, st = refine_plate(img, _box_mask(box, h, w))
    off = np.array([a, b, a, b])

    def to_big(v, pad=0):
        v = (np.asarray(v, float) - off) * s + np.array([-pad, -pad, pad, pad])
        return np.clip(v, 0, [bw - 1, bh - 1, bw - 1, bh - 1])

    model = _model(cfg, engine)

    def ask(bs):                                  # 同一張圖只讀一次，再問幾個框都很快
        r = model.predictor(bboxes=[v.tolist() for v in bs])[0]
        return r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else np.zeros((0, bh, bw), bool)
    if model.predictor is None:
        model(big, bboxes=[to_big(box).tolist()], device=cfg["device"], verbose=False)     # 第一次：把模型準備好
    model.predictor.set_image(big)
    try:
        pb = to_big(box)
        m0 = ask([pb])
        m0 = m0[0] if len(m0) else np.zeros((bh, bw), bool)
        if not foods:                             # 沒有現成的菜：先問自己的模型，再看顏色，最後看 SAM 描的盤子缺哪一塊
            mine = _by_mine(cfg, img, box, key) if Path(cfg["model"]).exists() else None
            cand = mine[1] if mine else []
            if not cand and st == "ok":
                cand = _foods_from_plate(cfg, img, color)
            if not cand and m0.any():
                small = np.zeros((h, w), np.uint8)
                small[b:e, a:c] = cv2.resize(m0.astype(np.uint8), (c - a, e - b), interpolation=cv2.INTER_AREA)
                cand = _foods_from_plate(cfg, img, small)
            foods = _merge([[*p.min(0), *p.max(0)] for p in cand], 0.04 * (x1 - x0))
            foods = [f for f in foods if (f[2] - f[0]) * (f[3] - f[1]) < 0.75 * (x1 - x0) * (y1 - y0)
                     or f[2] - f[0] < 0.8 * (x1 - x0)]             # 幾乎整盤那麼大：不是菜
        fb = [v for v in (to_big(f, 8) for f in foods) if v[2] - v[0] > 4 and v[3] - v[1] > 4]
        ms, boxes = [m0] + (list(ask(fb)) if fb else []), [pb] + fb
    finally:
        model.predictor.reset_image()
    food = np.zeros((bh, bw), bool)
    for m, v in zip(ms[1:], boxes[1:]):
        m = _open(m & (_box_mask([v[0] - 12, v[1] - 12, v[2] + 13, v[3] + 13], bh, bw) > 0), 9)
        food |= _big(m, max(400, 0.1 * m.sum()))
    food = _filled(_close(food, 11))
    plate = _open(ms[0], 13)
    if food.any() and (plate & food).sum() > 0.7 * plate.sum():
        plate[:] = False                          # 盤子的框描成菜了：盤子改用顏色
    if st == "ok":                                # 反光、陰影讓 SAM 漏掉的盤面，用顏色補（只補緊鄰的）
        col = cv2.resize(color[b:e, a:c].astype(np.uint8), (bw, bh), interpolation=cv2.INTER_LINEAR) > 0
        plate |= _open(col & (_grow(plate, 45) if plate.any() else True), 11)
    plate = _foot(plate | food) & ~food
    plate = _open(np.pad(plate, 60, mode="edge"), 45)[60:-60, 60:-60] & plate | (plate & _grow(food, 25))
    plate = _filled(_close(plate | food, 21)) & ~food
    plate = _big(plate, max(1500, 0.03 * plate.sum()))
    if plate.sum() < 0.1 * (boxes[0][2] - boxes[0][0]) * (boxes[0][3] - boxes[0][1]):
        return None
    back = lambda ps: [np.clip((p + 0.5) / s + [a, b] - 0.5, 0, [w - 1, h - 1]) for p in ps]  # noqa: E731
    return back(_polys(plate, 2.0, 12 * s * s)), back(_polys(food, 2.0, 12 * s * s))


def outline(cfg, img, box, engine="sam2", foods=None, others=None, key=None):
    """描一盤。box：盤子的框（圖上座標）；foods：菜的框（沒有就自己推算）；key：同一張圖重複用時給檔名＋時間。
    回傳 (盤子多邊形, 菜多邊形)；描不出來回傳 None。"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    box = [max(0.0, min(x0, x1)), max(0.0, min(y0, y1)), min(float(w), max(x0, x1)), min(float(h), max(y0, y1))]
    if box[2] - box[0] < 6 or box[3] - box[1] < 6:
        return None
    if engine not in ENGINES:
        raise ValueError(f"不認得的描邊方式：{engine}")
    with _lock:
        if engine == "color":
            r = _by_color(cfg, img, box, others)
        elif engine == "mine":
            r = _by_mine(cfg, img, box, key)
        else:
            r = _by_sam(cfg, img, box, foods, engine, key)
    return r if r and r[0] else None


def make_shapes(res, gid, engine, label="plate", plate_flags=None, food_flags=None, desc=None):
    """描好的結果 → 標註檔的 shapes。盤子原本的 flags（菜名等）照舊。"""
    plates, foods = res
    desc = desc or f"{ENGINES[engine]} 描的"
    pf = {**(plate_flags or {}), "has_food": bool(foods)}
    r = lambda p: np.round(p, 1).tolist()  # noqa: E731
    return ([{"label": label, "points": r(p), "group_id": gid, "shape_type": "polygon", "flags": dict(pf),
              "description": desc} for p in plates]
            + [{"label": "food", "points": r(p), "group_id": gid, "shape_type": "polygon", "flags": dict(food_flags or {}),
                "description": f"{ENGINES[engine]} 描的菜"} for p in foods])


def _bbox(shapes):
    p = np.concatenate([np.asarray(s["points"], float).reshape(-1, 2) for s in shapes])
    return [*p.min(0), *p.max(0)]


def redo_labelme(cfg, d, img, engine) -> tuple[int, int]:
    """切圖標註用：整張圖每一盤都重描（盤子是哪幾盤、送審原因、品項都不變）。回傳（重描幾盤, 描不出來幾盤）。"""
    roles, groups = class_roles(cfg), {}
    for s in d["shapes"]:
        ro = roles.get(s["label"])
        if ro in ("plate", "food") and s.get("group_id") is not None:
            groups.setdefault(s["group_id"], {"plate": [], "food": []})[ro].append(s)
    ok = bad = 0
    for gid, g in groups.items():
        if not g["plate"]:
            continue
        p0 = g["plate"][0]
        res = outline(cfg, img, _bbox(g["plate"]), engine, [_bbox([s]) for s in g["food"]])
        if res is None or (g["food"] and not res[1]):
            bad += 1                                # 描不出來就留原本的，不要弄丟
            continue
        fl = {"auto_food": True, "checked": False, "suspect": []}
        new = make_shapes(res, gid, engine, p0["label"], p0.get("flags"), fl,
                          f"{p0.get('description') or ''}｜{ENGINES[engine]} 描邊")
        old = {id(s) for s in g["plate"] + g["food"]}
        d["shapes"] = [s for s in d["shapes"] if id(s) not in old] + new
        ok += 1
    d.setdefault("meta", {})["outline"] = engine
    return ok, bad
