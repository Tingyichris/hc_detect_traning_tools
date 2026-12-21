"""pipeline 共用工具：設定、ROI、盤子幾何、LabelMe/X-AnyLabeling JSON 讀寫、疊圖。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

PIPELINE_DIR = Path(__file__).resolve().parent

REASON_TEXT = {
    "manual": "手動送審",
    "missing": "可能漏偵測（上一格這裡有盤子）",
    "new_mid": "盤子在畫面中間突然出現（可能誤判或晚偵測）",
    "area_jump": "面積突變（遮罩可能缺角或溢出）",
    "aspect_jump": "外框長寬比突變",
    "box_mismatch": "遮罩與模型預測框不一致",
    "fragmented": "遮罩斷成多塊",
    "low_conf": "信心偏低",
    "refine_failed": "顏色精修失敗（盤面可能還是方框，請修正）",
}
REASON_PRIORITY = {"manual": 3, "missing": 3, "new_mid": 2, "area_jump": 2, "aspect_jump": 2,
                   "box_mismatch": 2, "fragmented": 2, "refine_failed": 2, "low_conf": 1}


# ---------------- 設定 ----------------
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PIPELINE_DIR / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def enabled_classes(cfg) -> dict[str, int]:
    """要輸出的類別 → YOLO 編號。依 config 的 id 排序後重新編成 0,1,2…（YOLO 規定編號要連續）。"""
    ks = [c["key"] for c in class_list(cfg) if c["enabled"]]
    return {k: i for i, k in enumerate(ks)}


def class_list(cfg) -> list[dict]:
    """所有類別（含關閉的），依 id 排序：[{key, id, name, role, enabled, color}]"""
    out = []
    for k, v in (cfg.get("classes") or {}).items():
        v = v or {}
        role = v.get("role") or {"plate": "plate", "food": "food"}.get(k, "other")
        out.append({"key": k, "id": int(v.get("id", 99)), "name": str(v.get("name") or k), "role": role,
                    "enabled": bool(v.get("enabled")), "color": v.get("color")})
    return sorted(out, key=lambda c: c["id"])


def class_roles(cfg) -> dict[str, str]:
    return {c["key"]: c["role"] for c in class_list(cfg)}


def add_class(cfg_path, key: str, name: str, role: str, color: str | None = None) -> dict:
    """在 config.yaml 的 classes: 區塊最後加一行（保留註解）。回傳新類別。"""
    import re
    key = key.strip()
    if not key or not re.fullmatch(r"[^\s:{}\[\],#'\"]+", key) or key.startswith("_"):
        raise ValueError("類別代號不能有空白或 : { } [ ] , # 引號，也不能用 _ 開頭")
    if role not in ("plate", "food", "other"):
        raise ValueError("類型要是 plate / food / other")
    p = Path(cfg_path)
    lines = p.read_text(encoding="utf-8").splitlines()
    cfg = yaml.safe_load("\n".join(lines))
    if key in (cfg.get("classes") or {}):
        raise ValueError(f"已經有「{key}」這個類別")
    nid = max([c["id"] for c in class_list(cfg)] + [-1]) + 1
    i = next(k for k, ln in enumerate(lines) if ln.rstrip() == "classes:")
    j = i + 1
    while j < len(lines) and (lines[j].startswith((" ", "\t")) or not lines[j].strip()):
        j += 1
    while lines[j - 1].strip() == "":
        j -= 1
    nm = name.strip().replace('"', "") or key
    extra = f", color: \"{color}\"" if color else ""
    lines.insert(j, f"  {key}: {{id: {nid}, enabled: true, name: \"{nm}\", role: {role}{extra}}}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"key": key, "id": nid, "name": nm, "role": role, "enabled": True, "color": color}


# ---------------- ROI（和 plate_detect 一樣：裁到範圍外框、外面塗黑） ----------------
def load_roi_polygon(path, w: int, h: int):
    """讀 plate_detect 格式的 ROI（JSON，0~1 正規化的多邊形頂點）→ 像素座標 int32 陣列。"""
    pts = json.loads(Path(path).read_text(encoding="utf-8"))
    poly = np.array([[round(float(x) * w), round(float(y) * h)] for x, y, *_ in pts], np.int32)
    poly[:, 0] = poly[:, 0].clip(0, w - 1)
    poly[:, 1] = poly[:, 1].clip(0, h - 1)
    return poly if len(poly) >= 3 else None


def save_roi_polygon(path, points, w: int, h: int):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([[float(x) / w, float(y) / h] for x, y in points], indent=2),
                          encoding="utf-8")


class Roi:
    """roi_file 可以是 plate_detect 的 JSON（建議），或舊的黑白遮罩 PNG。"""

    def __init__(self, path: str | None, crop: bool = True):
        self.path = Path(path) if path else None
        self.crop = crop
        self._size = None
        self.mask = None          # 依實際畫面大小產生
        self.ok = bool(self.path and self.path.exists())

    def _build(self, w, h):
        if self.path.suffix.lower() == ".json":
            poly = load_roi_polygon(self.path, w, h)
            m = np.zeros((h, w), np.uint8)
            if poly is not None:
                cv2.fillPoly(m, [poly], 255)
        else:
            m = cv2.imread(str(self.path), cv2.IMREAD_GRAYSCALE)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        self.mask = m
        ys, xs = np.nonzero(m > 127)
        self.box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, w, h)
        self._size = (w, h)

    def apply(self, frame: np.ndarray):
        """回傳 (處理後畫面, (x0, y0) 偏移)。偏移用來把座標換回原始鏡頭座標。"""
        if not self.ok:
            return frame, (0, 0)
        h, w = frame.shape[:2]
        if self._size != (w, h):
            self._build(w, h)
        out = cv2.bitwise_and(frame, frame, mask=(self.mask > 127).astype(np.uint8))
        if not self.crop:
            return out, (0, 0)
        x0, y0, x1, y1 = self.box
        return out[y0:y1, x0:x1].copy(), (x0, y0)


# ---------------- 亮度／對比前處理（和 plate_detect 的 clean_contrast 完全相同） ----------------
def enhance(img: np.ndarray, pre: dict | None) -> np.ndarray:
    """先調亮度再調對比（BGR 上做，不動色相）。ROI 外的純黑像素維持 0。"""
    if not pre or pre.get("mode", "none") == "none":
        return img
    valid = np.any(img != 0, axis=2)
    x = np.clip(img.astype(np.float32) + float(pre.get("brightness", 0)), 0, 255)
    c = float(pre.get("contrast", 0))
    f = 259.0 * (c + 255.0) / (255.0 * (259.0 - c))
    out = np.clip(f * (x - 128.0) + 128.0, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out


# ---------------- 中文字（OpenCV 不能直接畫中文，用 Pillow） ----------------
_FONTS: dict = {}


def _font(size):
    if size not in _FONTS:
        from PIL import ImageFont
        for f in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/mingliu.ttc"):
            try:
                _FONTS[size] = ImageFont.truetype(f, size)
                break
            except OSError:
                continue
        else:
            _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def put_text(img: np.ndarray, lines, org, size=18, color=(255, 255, 255), line_gap=6) -> np.ndarray:
    """在 img 上寫中文（可多行）。color 是 BGR。直接改 img 並回傳。"""
    from PIL import Image, ImageDraw
    if isinstance(lines, str):
        lines = [lines]
    x, y = org
    hgt = (size + line_gap) * len(lines)
    wid = max(int(_font(size).getlength(t)) for t in lines) + 4
    y0, y1 = max(0, y), min(img.shape[0], y + hgt)
    x0, x1 = max(0, x), min(img.shape[1], x + wid)
    if y1 <= y0 or x1 <= x0:
        return img
    patch = Image.fromarray(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(patch)
    for k, t in enumerate(lines):
        d.text((x - x0, y - y0 + k * (size + line_gap)), t, font=_font(size), fill=color[::-1])
    img[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)
    return img


# ---------------- 畫面去重複 ----------------
def dhash(img: np.ndarray, size: int = 8) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ---------------- 盤子幾何 ----------------
def plate_geometry(mask: np.ndarray, hull_ratio_thr: float = 0.93, min_area: float = 20.0):
    """盤子遮罩（已挖掉菜）→ 外輪廓（可能多塊）、洞（菜在盤中間）、水平外框、疑似有菜。"""
    m = (mask > 0).astype(np.uint8)
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outers, holes = [], []
    for c, h in zip(contours, hier[0]):
        if abs(cv2.contourArea(c)) < min_area:
            continue
        p = cv2.approxPolyDP(c, 0.5, True).reshape(-1, 2)
        if len(p) < 3:
            continue
        (holes if h[3] != -1 else outers).append(p)
    if not outers:
        return None
    outers.sort(key=lambda p: -cv2.contourArea(p.astype(np.int32)))
    ys, xs = np.nonzero(m)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    area = int(m.sum())
    hull = cv2.convexHull(np.concatenate(outers).astype(np.int32))
    hull_area = max(1.0, cv2.contourArea(hull))
    return {"outers": outers, "holes": holes, "bbox": bbox, "area": area,
            "has_food": bool(area / hull_area < hull_ratio_thr or holes)}


def box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def touches_border(bbox, w, h, margin) -> bool:
    return bbox[0] <= margin or bbox[1] <= margin or bbox[2] >= w - margin or bbox[3] >= h - margin


# ---------------- LabelMe / X-AnyLabeling JSON ----------------
def make_labelme(image_name: str, h: int, w: int, plates: list[dict], missing: list[dict], meta: dict) -> dict:
    """plates: [{tid, conf, outers, holes, bbox, has_food, reasons}]；missing: [{tid, bbox}]"""
    shapes = []
    for p in plates:
        desc = f"信心 {p['conf']:.2f}" + ("｜色彩精修" if p.get("refine") == "ok" else "")
        if p.get("auto_missing"):
            desc = "⚠ 模型這一格沒偵測到，這是用顏色自動補上的盤子：形狀對就保留，這裡沒有盤子就刪掉"
        elif p["reasons"]:
            desc = "⚠ " + "；".join(REASON_TEXT[r] for r in p["reasons"]) + f"（{desc}）"
        for poly in p["outers"]:
            shapes.append({"label": p.get("label", "plate"), "points": poly.astype(float).tolist(), "group_id": int(p["tid"]),
                           "shape_type": "polygon", "flags": {"has_food": p["has_food"]},
                           "description": desc})
        for hole in p["holes"]:
            shapes.append({"label": "food", "points": hole.astype(float).tolist(), "group_id": int(p["tid"]),
                           "shape_type": "polygon", "flags": {},
                           "description": "盤子中間的菜（從遮罩的洞自動產生）"})
    for mi in missing:
        x0, y0, x1, y1 = mi["bbox"]
        shapes.append({"label": "_check", "points": [[x0, y0], [x1, y1]], "group_id": None,
                       "shape_type": "rectangle", "flags": {},
                       "description": "⚠ 上一格這裡有盤子，這格沒偵測到。有盤子就補畫 plate；確認後刪掉這個框"})
    return {"version": "5.0.0", "flags": {"reviewed": False, "discard": False}, "shapes": shapes,
            "imagePath": image_name, "imageData": None, "imageHeight": h, "imageWidth": w, "meta": meta}


def labelme_instances(d: dict, h: int, w: int, roles: dict | None = None):
    """LabelMe JSON → [(類別, 主遮罩 或 None, [(菜類別, 菜遮罩)...])]
    盤子類：同一個 group_id 的多塊合併，並挖掉同組的菜類；其他類：每個形狀各自一個物件。"""
    roles = roles or {"plate": "plate", "food": "food"}
    groups = defaultdict(lambda: {"plate": [], "food": []})
    out = []

    def fill(pts):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.asarray(pts, float).round().astype(np.int32)], 1)
        return m

    for k, s in enumerate(d.get("shapes", [])):
        role = roles.get(s["label"])
        if role is None or len(s["points"]) < 3 or s.get("shape_type", "polygon") != "polygon":
            continue
        if role == "other":
            out.append((s["label"], fill(s["points"]), []))
            continue
        if role == "food" and (s.get("flags") or {}).get("not_food"):
            continue                # 品項頁標成「不是菜」的（碎片、盤緣）：不輸出
        gid = s.get("group_id")
        gid = ("solo", k) if gid is None else gid
        groups[gid][role].append(s)
    for g in groups.values():
        foods = [(s["label"], fill(s["points"])) for s in g["food"]]
        if not g["plate"]:          # 沒有盤子的菜（自己成一組）
            out.append((None, None, foods))
            continue
        labs = [s["label"] for s in g["plate"]]
        pm = np.zeros((h, w), np.uint8)
        for s in g["plate"]:
            pm |= fill(s["points"])
        for _, fm in foods:
            pm[fm > 0] = 0
        out.append((max(set(labs), key=labs.count), pm, foods))
    return out


# ---------------- 疊圖（即時畫面與審查報告共用） ----------------
GREEN, YELLOW, BLUE, RED = (80, 220, 80), (0, 220, 255), (255, 160, 0), (0, 0, 255)


def draw_shapes(img: np.ndarray, shapes: list[dict], thick: int = 2) -> np.ndarray:
    out = img.copy()
    boxes = defaultdict(list)
    for s in shapes:
        pts = np.asarray(s["points"], float).round().astype(np.int32)
        flagged = str(s.get("description", "")).startswith("⚠")
        if s["shape_type"] == "rectangle":
            cv2.rectangle(out, tuple(pts[0]), tuple(pts[1]), RED, thick + 1)
            cv2.putText(out, "?", (int(pts[0][0]) + 4, int(pts[0][1]) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED, 2)
            continue
        col = YELLOW if s["label"] == "food" else (RED if flagged else GREEN)
        cv2.polylines(out, [pts], True, col, thick)
        if s["label"] == "plate":
            boxes[s.get("group_id")].append(pts)
    for gid, plist in boxes.items():
        allp = np.concatenate(plist)
        x0, y0 = allp.min(0)
        x1, y1 = allp.max(0)
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), BLUE, 1)
        if gid is not None:
            cv2.putText(out, f"#{gid}", (int(x0), max(12, int(y0) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 1)
    return out


def write_json(path: Path, d: dict):
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
