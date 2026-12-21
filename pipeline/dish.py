"""品項（這盤是哪一道菜）與盤色：共用的計算。

品項掛在「盤子」上：同一組（group_id）的盤子形狀 flags 裡記
    dish     = 菜單代號（例如 d003），"_none" = 不是菜／空盤
    dish_by  = "human"（人確認過）
菜單、盤色名稱存在 work/dish/menu.json；特徵、縮圖是從標註檔算出來的快取（work/dish/），隨時可以重算。

特徵：只切「菜」的部分（盤子塗灰），用 DINOv2 ViT-S/14（本機快取的權重，不連網）。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import class_roles, read_json, write_json

NONE = "_none"                 # 不是菜／空盤
CROP = 224
MIN_FOOD_PX = 300
DUP_SIM = 0.95                 # 同一段錄影裡相似度這麼高 → 同一盤被拍了很多次，合成一組
LOCK = threading.RLock()


# ---------------- 路徑、菜單 ----------------
def dish_dir(cfg) -> Path:
    d = Path(cfg["sessions_dir"]).parent / "dish"
    d.mkdir(parents=True, exist_ok=True)
    return d


def menu_path(cfg) -> Path:
    return dish_dir(cfg) / "menu.json"


def load_menu(cfg) -> dict:
    try:
        m = json.loads(menu_path(cfg).read_text(encoding="utf-8"))
    except Exception:
        m = {}
    m.setdefault("dishes", [])
    m.setdefault("colors", [])
    m.setdefault("seq", {"d": 0, "c": 0})
    return m


def save_menu(cfg, m: dict):
    p = menu_path(cfg)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def new_id(m: dict, kind: str) -> str:
    m["seq"][kind] = m["seq"].get(kind, 0) + 1
    return f"{kind}{m['seq'][kind]:03d}"


# ---------------- 從標註檔切出菜 ----------------
def groups_of(d: dict, roles: dict) -> dict:
    g = defaultdict(lambda: {"plate": [], "food": []})
    for k, s in enumerate(d.get("shapes", [])):
        r = roles.get(s.get("label"))
        if r not in ("plate", "food") or len(s.get("points", [])) < 3 or s.get("shape_type", "polygon") != "polygon":
            continue
        gid = s.get("group_id")
        g[f"s{k}" if gid is None else str(gid)][r].append(s)
    return {k: v for k, v in g.items() if v["plate"]}


def _fill(shapes, h, w):
    m = np.zeros((h, w), np.uint8)
    for s in shapes:
        cv2.fillPoly(m, [np.asarray(s["points"], float).round().astype(np.int32)], 1)
    return m


def group_masks(g: dict, h: int, w: int):
    """→ (盤子遮罩（挖掉菜）, 菜遮罩)。沒有畫菜但盤子缺一塊的，用凸包補（和實驗時一樣）。"""
    pm, fm = _fill(g["plate"], h, w), _fill(g["food"], h, w)
    pm[fm > 0] = 0
    if not fm.any() and pm.any():
        cs, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(pm)
        cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(cs))], 1)
        fm = cv2.morphologyEx(hull & (1 - pm), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return pm, fm


def food_crop(img: np.ndarray, fm: np.ndarray):
    """只留菜（其他塗灰），補成正方形 224×224。太小回傳 None。也回傳塊數與清晰度。"""
    fm = (fm > 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(fm)
    if n < 2:
        return None
    order = 1 + np.argsort(-st[1:, cv2.CC_STAT_AREA])
    keep = [k for k in order if st[k, cv2.CC_STAT_AREA] >= 0.15 * st[order[0], cv2.CC_STAT_AREA]]
    m = np.isin(cc, keep).astype(np.uint8)
    if m.sum() < MIN_FOOD_PX:
        return None
    x, y, w, h = cv2.boundingRect(m)
    if w < 16 or h < 16:
        return None
    c = img[y:y + h, x:x + w].copy()
    gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F)[m[y:y + h, x:x + w] > 0].var())
    c[m[y:y + h, x:x + w] == 0] = 128
    side = max(w, h)
    sq = np.full((side, side, 3), 128, np.uint8)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = c
    return cv2.resize(sq, (CROP, CROP), interpolation=cv2.INTER_AREA), len(keep), sharp


def context_thumb(img: np.ndarray, m: np.ndarray, size: int = 160) -> bytes:
    """給人看的縮圖：整盤（含盤子、旁邊一點點），保留原本顏色。"""
    x, y, w, h = cv2.boundingRect((m > 0).astype(np.uint8))
    pad = int(0.12 * max(w, h)) + 4
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    c = img[y0:y1, x0:x1]
    s = size / max(c.shape[:2])
    c = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def plate_lab(img: np.ndarray, pm: np.ndarray):
    """盤子本身（挖掉菜、往內縮一點避開邊緣）的中位數顏色，Lab。"""
    k = max(3, int(np.sqrt(pm.sum()) * 0.05) | 1)
    core = cv2.erode(pm, np.ones((k, k), np.uint8))
    if core.sum() < 80:
        core = pm
    if core.sum() < 30:
        return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[core > 0]
    return [float(v) for v in np.median(lab, axis=0)]


def geo_hash(rel: str, g: dict) -> str:
    pts = [[s.get("label"), np.round(np.asarray(s["points"], float), 1).tolist()] for s in g["plate"] + g["food"]]
    return hashlib.sha1((rel + json.dumps(pts)).encode()).hexdigest()[:16]


def group_dish(g: dict):
    for s in g["plate"]:
        fl = s.get("flags") or {}
        if fl.get("dish"):
            return fl["dish"], fl.get("dish_by", "human")
    return None, None


def group_guess(g: dict):
    for s in g["plate"]:
        fl = s.get("flags") or {}
        if fl.get("dish_guess"):
            return fl["dish_guess"], float(fl.get("dish_conf", 0))
    return None, 0.0


# ---------------- DINOv2 ----------------
_MODEL = None


def embedder():
    global _MODEL
    if _MODEL is None:
        import torch
        hub = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        if hub.exists():
            _MODEL = torch.hub.load(str(hub), "dinov2_vits14", source="local").eval()
        else:                                    # 第一次用：下載一次（之後都用本機快取）
            _MODEL = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    return _MODEL


def embed(crops: list[np.ndarray]) -> np.ndarray:
    import torch
    if not crops:
        return np.zeros((0, 384), np.float32)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), 32):
            b = [((c[:, :, ::-1] / 255.0 - mean) / std).transpose(2, 0, 1) for c in crops[i:i + 32]]
            out.append(embedder()(torch.tensor(np.array(b), dtype=torch.float32)).numpy())
    f = np.concatenate(out).astype(np.float32)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)


# ---------------- 索引（快取） ----------------
class Index:
    """每一盤「有菜的盤子」一筆：key = 標註檔相對路徑#group_id。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["sessions_dir"])
        self.dir = dish_dir(cfg)
        (self.dir / "thumbs").mkdir(exist_ok=True)
        self.entries: dict[str, dict] = {}
        self.feats: dict[str, np.ndarray] = {}
        self.progress = {"done": 0, "total": 0, "stage": ""}
        self._load()

    def _load(self):
        try:
            meta = json.loads((self.dir / "index.json").read_text(encoding="utf-8"))
            F = np.load(self.dir / "feats.npy")
            for e, f in zip(meta, F):
                self.entries[e["key"]] = e
                self.feats[e["key"]] = f.astype(np.float32)
        except Exception:
            self.entries, self.feats = {}, {}

    def save(self):
        keys = list(self.entries)
        meta = [self.entries[k] for k in keys]
        F = np.array([self.feats[k] for k in keys], np.float16) if keys else np.zeros((0, 384), np.float16)
        np.save(self.dir / "feats.npy", F)
        tmp = self.dir / "index.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.dir / "index.json")

    def label_files(self):
        for jp in self.root.glob("*/*/*.json"):
            if jp.name != "session.json":
                yield jp

    def refresh(self):
        """重新掃描標註檔：沒改過的檔案沿用；改過的重算。"""
        roles = class_roles(self.cfg)
        by_rel = defaultdict(list)
        for k, e in self.entries.items():
            by_rel[e["rel"]].append(k)
        seen, todo = set(), []
        files = list(self.label_files())
        self.progress.update(stage="scan", done=0, total=len(files))
        for i, jp in enumerate(files):
            self.progress["done"] = i
            rel = jp.relative_to(self.root).as_posix()
            mt = jp.stat().st_mtime
            olds = by_rel.get(rel, [])
            if olds and all(self.entries[k].get("mtime") == mt for k in olds):
                seen.update(olds)
                continue
            try:
                d = read_json(jp)
            except Exception:
                continue
            discard = bool(d.get("flags", {}).get("discard"))
            for gid, g in groups_of(d, roles).items():
                if not g["food"] and not any((s.get("flags") or {}).get("has_food") for s in g["plate"]):
                    continue
                key = f"{rel}#{gid}"
                geo = geo_hash(rel, g)
                dish, by = group_dish(g)
                guess, gconf = group_guess(g)
                e = self.entries.get(key)
                upd = {"mtime": mt, "dish": dish, "by": by, "mguess": guess, "mconf": gconf, "discard": discard,
                       "not_food": any((s.get("flags") or {}).get("not_food") for s in g["food"]),
                       "color_ok": any((s.get("flags") or {}).get("color_ok") for s in g["plate"])}
                if e and e.get("geo") == geo and key in self.feats:
                    e.update(upd)
                    seen.add(key)
                    continue
                todo.append((jp, rel, gid, geo, upd))
            # 這個檔案裡沒有出現的舊 key（盤子被刪掉了）在最後清掉
        new_keys = {f"{rel}#{gid}" for _, rel, gid, _, _ in todo}
        for k in list(self.entries):
            if k not in seen and k not in new_keys:
                self.entries.pop(k, None)
                self.feats.pop(k, None)
        self._compute(todo, roles)
        self.save()
        self.progress.update(stage="ready", done=self.progress["total"])

    def _compute(self, todo, roles):
        self.progress.update(stage="embed", done=0, total=len(todo))
        by_file = defaultdict(list)
        for t in todo:
            by_file[t[0]].append(t)
        batch = []

        def flush():
            if not batch:
                return
            F = embed([b[1] for b in batch])
            for (key, _, e), f in zip(batch, F):
                self.entries[key] = e
                self.feats[key] = f
            self.progress["done"] += len(batch)
            batch.clear()

        for jp, items in by_file.items():
            img = cv2.imread(str(jp.with_suffix(".jpg")))
            if img is None:
                self.progress["done"] += len(items)
                continue
            d = read_json(jp)
            h, w = d["imageHeight"], d["imageWidth"]
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            gs = groups_of(d, roles)
            for _, rel, gid, geo, upd in items:
                g = gs.get(gid)
                if not g:
                    continue
                pm, fm = group_masks(g, h, w)
                r = food_crop(img, fm)
                if r is None:
                    self.progress["done"] += 1
                    continue
                crop, pieces, sharp = r
                (self.dir / "thumbs" / f"{geo}.jpg").write_bytes(context_thumb(img, pm | fm))
                parts = rel.split("/")
                e = {"key": f"{rel}#{gid}", "rel": rel, "gid": gid, "geo": geo, "session": parts[0],
                     "bucket": parts[1], "name": Path(parts[-1]).stem, "pieces": pieces, "sharp": round(sharp, 1),
                     "lab": plate_lab(img, pm), "area": int(fm.sum()), **upd}
                batch.append((e["key"], crop, e))
                if len(batch) >= 32:
                    flush()
        flush()


# ---------------- 依標註寫回品項 ----------------
KEEP = object()


def write_group(root: Path, roles: dict, rel: str, gid: str, dish=KEEP, extra: dict | None = None):
    """把品項寫進這一盤所有盤子形狀的 flags；NONE = 不是菜（同組的菜標 not_food，建資料集時不輸出）。
    extra：其他要改的 flags（值是 None = 拿掉）。回傳新的檔案修改時間。"""
    jp = root / rel
    with LOCK:
        d = read_json(jp)
        g = groups_of(d, roles).get(gid)
        if not g:
            return None
        for s in g["plate"]:
            fl = s.setdefault("flags", {})
            if dish is not KEEP:
                if dish:
                    fl["dish"], fl["dish_by"] = dish, "human"
                else:
                    fl.pop("dish", None)
                    fl.pop("dish_by", None)
            for k, v in (extra or {}).items():
                if v is None:
                    fl.pop(k, None)
                else:
                    fl[k] = v
        if dish is not KEEP:
            for s in g["food"]:
                fl = s.setdefault("flags", {})
                if dish == NONE:
                    fl["not_food"] = True
                else:
                    fl.pop("not_food", None)
        d["imageData"] = None
        write_json(jp, d)
        return jp.stat().st_mtime


# ---------------- 分組、預測、分群 ----------------
def units_of(entries: list[dict], F: np.ndarray) -> list[list[int]]:
    """同一段錄影裡幾乎一樣的盤（同一盤被拍很多次）合成一組。品項不同的不合。"""
    parent = list(range(len(entries)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_sess = defaultdict(list)
    for i, e in enumerate(entries):
        by_sess[e["session"]].append(i)
    for idx in by_sess.values():
        idx = np.array(idx)
        for s in range(0, len(idx), 1500):
            blk = idx[s:s + 1500]
            S = F[blk] @ F[idx].T
            ii, jj = np.nonzero(S >= DUP_SIM)
            for a, b in zip(blk[ii], idx[jj]):
                if a < b and entries[a].get("dish") == entries[b].get("dish"):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[rb] = ra
    groups = defaultdict(list)
    for i in range(len(entries)):
        groups[find(i)].append(i)
    return list(groups.values())


def vote(sims: np.ndarray, labels: list[str], k: int = 5):
    if not len(sims):
        return None, 0.0
    top = np.argsort(-sims)[:k]
    sc = Counter()
    for t in top:
        sc[labels[t]] += float(sims[t])
    best = sc.most_common(1)[0][0]
    return best, float(max(sims[t] for t in top if labels[t] == best))


def auto_threshold(GF: np.ndarray, glab: list[str], gunit: list[int], target_err: float = 0.02,
                   default: float = 0.8):
    """用已命名的資料自己找門檻：信心高於門檻的猜測，錯誤率要低於 2%。資料太少就用預設值。"""
    n = len(glab)
    if n < 30 or len(set(glab)) < 2:
        return default, None
    S = GF @ GF.T
    res = []
    gunit = np.array(gunit)
    for i in range(n):
        s = S[i].copy()
        s[gunit == gunit[i]] = -1                   # 同一組（同一盤）不能拿來比，不然是作弊
        p, c = vote(s, glab)
        if p is not None:
            res.append((c, p == glab[i]))
    if len(res) < 20:
        return default, None
    res.sort(key=lambda r: -r[0])
    best, ok = None, 0
    for k, (c, good) in enumerate(res, 1):
        ok += good
        if k >= 10 and 1 - ok / k <= target_err:
            best = c
    if best is None:
        return max(default, res[0][0]), 0.0
    cover = sum(1 for c, _ in res if c >= best) / len(res)
    return float(best), round(cover, 3)


def cluster(F: np.ndarray, k: int) -> list[int]:
    if len(F) <= 1:
        return [0] * len(F)
    from scipy.cluster.hierarchy import fcluster, linkage
    k = max(1, min(k, len(F)))
    return [int(x) for x in fcluster(linkage(F, "ward"), k, "maxclust")]


def color_dist(a, b) -> float:
    return float(np.sqrt(0.5 * (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def assign_color(lab, colors: list[dict], max_d: float = 14.0):
    if lab is None or not colors:
        return None
    d = [(color_dist(lab, c["lab"]), c["id"]) for c in colors if c.get("lab")]
    if not d:
        return None
    best = min(d)
    return best[1] if best[0] <= max_d else None


# ---------------- 「品項」頁要顯示的內容 ----------------
def build_view(idx: Index, cfg) -> dict:
    menu = load_menu(cfg)
    names = {d["id"]: d["name"] for d in menu["dishes"]}
    names[NONE] = "不是菜／空盤"
    min_img = int(cfg.get("dish_min_images", 30))
    min_sharp = float(cfg.get("dish_min_sharpness", 0) or 0)
    keys = [k for k, e in idx.entries.items() if not e.get("discard")]
    E = [idx.entries[k] for k in keys]
    if not E:
        return {"thr": None, "menu": [], "colors": [], "units": {}, "sections": [], "byDish": {}, "counts": {}}
    F = np.array([idx.feats[k] for k in keys], np.float32)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    groups = units_of(E, F)
    unit_of = {}
    for u, g in enumerate(groups):
        for i in g:
            unit_of[i] = u

    # 圖庫：人確認過的
    gi = [i for i, e in enumerate(E) if e.get("dish") and e["dish"] in names]
    glab = [E[i]["dish"] for i in gi]
    GF = F[gi] if gi else np.zeros((0, F.shape[1]), np.float32)
    thr, cover = auto_threshold(GF, glab, [unit_of[i] for i in gi], default=float(cfg.get("dish_conf_thr", 0.8)))
    low = thr - 0.1

    # 盤色
    named_colors = [c for c in menu["colors"] if c.get("lab")]
    ecolor = [assign_color(e.get("lab"), named_colors) for e in E]

    units = {}
    for u, g in enumerate(groups):
        g = sorted(g, key=lambda i: -E[i].get("sharp", 0))           # 最清楚的當代表
        rep = E[g[0]]
        c = F[g].mean(0)
        c /= max(np.linalg.norm(c), 1e-9)
        dish = rep.get("dish") if rep.get("dish") in names else None
        guess, conf = (None, 0.0)
        if not dish:
            if len(gi):
                guess, conf = vote(GF @ c, glab)
            elif rep.get("mguess") in names:
                guess, conf = rep["mguess"], rep.get("mconf", 0.0)
        cols = Counter(ecolor[i] for i in g if ecolor[i])
        units[rep["key"]] = {"id": rep["key"], "members": [E[i]["key"] for i in g], "thumb": rep["geo"],
                             "dish": dish, "guess": guess, "conf": round(conf, 3), "session": rep["session"],
                             "bucket": rep["bucket"], "rel": rep["rel"], "pieces": rep.get("pieces", 1),
                             "sharp": rep.get("sharp", 0), "color": cols.most_common(1)[0][0] if cols else None,
                             "color_ok": any(E[i].get("color_ok") for i in g), "_c": c}

    # 每道菜最常見的盤色 → 對不上的列為可疑
    dish_color = {}
    per = defaultdict(Counter)
    for i in gi:
        if ecolor[i] and E[i]["dish"] != NONE:
            per[E[i]["dish"]][ecolor[i]] += 1
    for dsh, cnt in per.items():
        col, n = cnt.most_common(1)[0]
        if sum(cnt.values()) >= 5 and n / sum(cnt.values()) >= 0.8:
            dish_color[dsh] = col
    suspect = []
    for u in units.values():
        d = u["dish"] or (u["guess"] if u["conf"] >= low else None)
        if d in dish_color and u["color"] and u["color"] != dish_color[d] and not u["color_ok"]:
            u["why"] = "盤色和品項對不上"
            suspect.append(u["id"])
    sus = set(suspect)

    sections = []
    if suspect:
        sections.append({"kind": "suspect", "title": "盤色和品項對不上", "units": suspect})
    free = [u for u in units.values() if not u["dish"] and u["id"] not in sus]
    unnamed = [u for u in free if u["conf"] < low or not u["guess"]]
    if unnamed:
        k = max(1, min(60, round(len(unnamed) / 12)))
        lab = cluster(np.array([u["_c"] for u in unnamed]), k)
        cl = defaultdict(list)
        for u, l in zip(unnamed, lab):
            cl[l].append(u)
        for n, (_, us) in enumerate(sorted(cl.items(), key=lambda kv: -sum(len(u["members"]) for u in kv[1])), 1):
            cen = np.mean([u["_c"] for u in us], 0)
            us.sort(key=lambda u: -float(u["_c"] @ cen))
            sections.append({"kind": "unnamed", "title": f"未命名第 {n} 群", "units": [u["id"] for u in us]})
    for kind, cond, title in (("unsure", lambda u: low <= u["conf"] < thr, "系統猜「{}」，不確定"),
                              ("sure", lambda u: u["conf"] >= thr, "系統很有把握：{}")):
        by = defaultdict(list)
        for u in free:
            if u["guess"] and cond(u):
                by[u["guess"]].append(u)
        for gname, us in sorted(by.items(), key=lambda kv: -len(kv[1])):
            us.sort(key=lambda u: u["conf"])
            sections.append({"kind": kind, "title": title.format(names.get(gname, gname)), "guess": gname,
                             "units": [u["id"] for u in us]})

    by_dish = defaultdict(list)
    for u in units.values():
        if u["dish"]:
            by_dish[u["dish"]].append(u["id"])
    cnt_img = Counter()
    for i in gi:
        if E[i].get("sharp", 0) >= min_sharp:
            cnt_img[E[i]["dish"]] += 1
    menu_out = [{"id": d["id"], "name": d["name"], "count": cnt_img[d["id"]], "units": len(by_dish[d["id"]]),
                 "low": cnt_img[d["id"]] < min_img, "color": dish_color.get(d["id"])} for d in menu["dishes"]]
    menu_out.sort(key=lambda m: m["name"])

    # 盤色：已命名的顏色各幾盤；還沒命名的自動分群
    col_cnt = Counter(c for c in ecolor if c)
    colors = [{"id": c["id"], "name": c["name"], "lab": c["lab"], "count": col_cnt[c["id"]]} for c in menu["colors"]]
    rest = [i for i, e in enumerate(E) if e.get("lab") and not ecolor[i]]
    color_groups = []
    if len(rest) >= 5:
        L = np.array([E[i]["lab"] for i in rest], np.float32) * np.array([np.sqrt(0.5), 1, 1], np.float32)
        lab = cluster(L, min(12, max(1, len(rest) // 10)))
        cg = defaultdict(list)
        for i, l in zip(rest, lab):
            cg[l].append(i)
        for l, ii in sorted(cg.items(), key=lambda kv: -len(kv[1])):
            if len(ii) < 5:
                continue
            med = np.median(np.array([E[i]["lab"] for i in ii]), 0).tolist()
            color_groups.append({"lab": [round(v, 1) for v in med], "count": len(ii),
                                 "samples": [E[i]["geo"] for i in ii[:: max(1, len(ii) // 12)][:12]]})

    for u in units.values():
        u.pop("_c", None)
    todo = sum(1 for s in sections if s["kind"] in ("suspect", "unnamed", "unsure") for _ in s["units"])
    return {"thr": round(thr, 3), "cover": cover, "minSharp": min_sharp, "minImages": min_img, "menu": menu_out, "colors": colors, "colorGroups": color_groups,
            "units": units, "sections": sections, "byDish": by_dish,
            "counts": {"todo": todo, "unnamed_groups": sum(1 for s in sections if s["kind"] == "unnamed"),
                       "named": len(menu["dishes"]), "plates": len(E), "confirmed": len(gi)}}


def write_summary(cfg, view: dict):
    try:
        (dish_dir(cfg) / "summary.json").write_text(json.dumps(view.get("counts", {})), encoding="utf-8")
    except Exception:
        pass


def pending_count(cfg) -> int | None:
    """主控台用：品項還要人看的盤數（品項頁上次算的結果；還沒開過品項頁 = None）。"""
    try:
        return int(json.loads((dish_dir(cfg) / "summary.json").read_text(encoding="utf-8")).get("todo", 0))
    except Exception:
        return None


# ---------------- 錄影預標：用品項模型猜（有 models/current_dish.pt 才用） ----------------
class DishClassifier:
    """猜的結果記在盤子 flags 的 dish_guess／dish_conf（不是 dish）：人確認前不算數，品項頁會拿來排序、問你。"""

    def __init__(self, cfg):
        self.model = None
        self.roles = class_roles(cfg)
        p = Path(cfg["models_dir"]) / "current_dish.pt"
        if p.exists():
            from ultralytics import YOLO
            self.model = YOLO(str(p))
            print(f"品項模型：{p.name}（錄影時會順便猜每盤是什麼菜）")

    def __call__(self, d: dict, img: np.ndarray) -> int:
        if self.model is None:
            return 0
        h, w = d["imageHeight"], d["imageWidth"]
        todo = []
        for gid, g in groups_of(d, self.roles).items():
            if not g["food"] and not any((s.get("flags") or {}).get("has_food") for s in g["plate"]):
                continue                      # 和品項頁一樣：有菜的盤子才猜
            _, fm = group_masks(g, h, w)
            r = food_crop(img, fm)
            if r is not None:
                todo.append((g, r[0]))
        if not todo:
            return 0
        res = self.model.predict([c for _, c in todo], imgsz=CROP, verbose=False)
        for (g, _), r in zip(todo, res):
            k = int(r.probs.top1)
            for s in g["plate"]:
                fl = s.setdefault("flags", {})
                fl["dish_guess"], fl["dish_conf"] = str(r.names[k]), round(float(r.probs.top1conf), 3)
        return len(todo)
