"""品項（這盤是哪一道菜）：共用的計算。

品項掛在「盤子」上：同一組（group_id）的盤子形狀 flags 裡記
    dish     = 菜單代號（例如 d003），"_none" = 不是菜／空盤
    dish_by  = "human"（人確認過）
菜單存在 work/dish/menu.json；特徵、縮圖是從標註檔算出來的快取（work/dish/），隨時可以重算。

特徵：只切「菜」的部分（盤子塗灰），用 DINOv2 ViT-S/14（本機快取的權重，不連網）。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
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


def group_masks(g: dict, h: int, w: int, gs: dict):
    """→ (盤子遮罩（挖掉菜）, 菜遮罩)。沒有畫菜但盤子缺一塊的，用凸包補（和實驗時一樣）。
    gs：同一張圖的所有盤。補出來的地方如果是別盤的東西（被前面那盤的菜擋住），就不算這盤的菜。"""
    pm, fm = _fill(g["plate"], h, w), _fill(g["food"], h, w)
    pm[fm > 0] = 0
    if not fm.any() and pm.any():
        cs, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(pm)
        cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(cs))], 1)
        fm = cv2.morphologyEx(hull & (1 - pm), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        area = int(fm.sum())
        for o in gs.values():
            if o is not g:
                fm[_fill(o["plate"] + o["food"], h, w) > 0] = 0
        if fm.sum() < 0.5 * area:            # 缺的那塊大多是別盤擋住的 → 這盤看不到自己的菜
            fm[:] = 0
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


THUMBS = "thumbs2"          # 縮圖資料夾（v2：描出菜的輪廓）；改樣式時換名字，舊的會自動重畫


def context_thumb(img: np.ndarray, m: np.ndarray, size: int = 160, food: np.ndarray | None = None) -> bytes:
    """給人看的縮圖：整盤（含盤子、旁邊一點點），保留原本顏色；food 有給就用黃線描出切菜的範圍，
    一眼看得出菜有沒有切完整（沒審過標註也能放心取名字）。"""
    x, y, w, h = cv2.boundingRect((m > 0).astype(np.uint8))
    pad = int(0.12 * max(w, h)) + 4
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    c = img[y0:y1, x0:x1].copy()
    s = size / max(c.shape[:2])
    if food is not None and food.any():
        cs, _ = cv2.findContours((food[y0:y1, x0:x1] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(c, cs, -1, (0, 230, 255), max(1, round(1.6 / s)), cv2.LINE_AA)
    c = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


RULE = 2        # 「哪裡算菜」的規則版本；改規則時加 1，舊索引會重新檢查一次


def geo_hash(rel: str, g: dict, gs: dict) -> str:
    ss = g["plate"] + g["food"]
    if not g["food"]:                        # 菜是用缺口推的：會受旁邊的盤影響，旁邊改了也要重算
        ss = ss + [s for o in gs.values() if o is not g for s in o["plate"] + o["food"]]
    pts = [[s.get("label"), np.round(np.asarray(s["points"], float), 1).tolist()] for s in ss]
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
        (self.dir / THUMBS).mkdir(exist_ok=True)
        self.entries: dict[str, dict] = {}
        self.feats: dict[str, np.ndarray] = {}
        self.progress = {"done": 0, "total": 0, "stage": ""}
        self._load()

    def _load(self):
        try:
            meta = json.loads((self.dir / "index.json").read_text(encoding="utf-8"))
            F = np.load(self.dir / "feats.npy")
            for e, f in zip(meta, F):
                if e.get("rule") != RULE:
                    e["mtime"] = None                # 規則改過：重新檢查（輪廓沒變的不會重算特徵）
                self.entries[e["key"]] = e
                self.feats[e["key"]] = f.astype(np.float32)
        except Exception:
            self.entries, self.feats = {}, {}
        self._fill_edited()

    def _fill_edited(self):
        """舊索引沒記「什麼時候改過輪廓」：用縮圖的時間補（比同一段錄影最早那批晚 10 分鐘以上 = 後來改過）。"""
        miss = defaultdict(list)
        for e in self.entries.values():
            if "edited" not in e:
                p = self.dir / THUMBS / f"{e['geo']}.jpg"
                miss[e["session"]].append((p.stat().st_mtime if p.exists() else 0, e))
        for es in miss.values():
            t0 = min((t for t, _ in es if t), default=0)
            for t, e in es:
                e["edited"] = t if t > t0 + 600 else 0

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
            self._scan_file(jp, rel, mt, roles, seen, todo)
            # 這個檔案裡沒有出現的舊 key（盤子被刪掉了）在最後清掉
        new_keys = {f"{rel}#{gid}" for _, rel, gid, _, _ in todo}
        for k in list(self.entries):
            if k not in seen and k not in new_keys:
                self.entries.pop(k, None)
                self.feats.pop(k, None)
        self._compute(todo, roles)
        self._fill_thumbs(roles)
        self.save()
        self.progress.update(stage="ready", done=self.progress["total"])

    def _scan_file(self, jp, rel, mt, roles, seen, todo):
        try:
            d = read_json(jp)
        except Exception:
            return
        discard = bool(d.get("flags", {}).get("discard"))
        gs = groups_of(d, roles)
        for gid, g in gs.items():
            if not g["food"] and not any((s.get("flags") or {}).get("has_food") for s in g["plate"]):
                continue
            key = f"{rel}#{gid}"
            geo = geo_hash(rel, g, gs)
            dish, by = group_dish(g)
            guess, gconf = group_guess(g)
            e = self.entries.get(key)
            upd = {"mtime": mt, "rule": RULE, "dish": dish, "by": by, "mguess": guess, "mconf": gconf, "discard": discard,
                   "not_food": any((s.get("flags") or {}).get("not_food") for s in g["food"])}
            if e and e.get("geo") == geo and key in self.feats:
                e.update(upd)
                seen.add(key)
                continue
            again = any(x["rel"] == rel for x in self.entries.values())      # 這張圖以前算過 → 是後來改的
            todo.append((jp, rel, gid, geo, {**upd, "edited": time.time() if again and g["food"] else 0}))

    def refresh_one(self, rel: str) -> list[str]:
        """只重算一個標註檔（從品項頁雙擊去修輪廓、修完回來時用）。回傳這個檔案現在的 key。"""
        roles = class_roles(self.cfg)
        jp = self.root / rel
        olds = [k for k, e in self.entries.items() if e["rel"] == rel]
        seen, todo = set(), []
        if jp.exists():
            self._scan_file(jp, rel, jp.stat().st_mtime, roles, seen, todo)
        new_keys = {f"{rel}#{gid}" for _, _, gid, _, _ in todo}
        for k in olds:
            if k not in seen and k not in new_keys:
                self.entries.pop(k, None)
                self.feats.pop(k, None)
        self._compute(todo, roles)
        self.save()
        return [k for k, e in self.entries.items() if e["rel"] == rel]

    def _fill_thumbs(self, roles):
        """縮圖不見了（或縮圖樣式換新版）就補畫；不用重算特徵，很快。"""
        miss = defaultdict(list)
        for k, e in self.entries.items():
            if not (self.dir / THUMBS / f"{e['geo']}.jpg").exists():
                miss[e["rel"]].append(e)
        if not miss:
            return
        self.progress.update(stage="thumb", done=0, total=sum(len(v) for v in miss.values()))
        for rel, es in miss.items():
            jp = self.root / rel
            img = cv2.imread(str(jp.with_suffix(".jpg")))
            try:
                d = read_json(jp)
            except Exception:
                d = None
            if img is not None and d:
                h, w = d["imageHeight"], d["imageWidth"]
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                gs = groups_of(d, roles)
                for e in es:
                    g = gs.get(e["gid"])
                    if g:
                        pm, fm = group_masks(g, h, w, gs)
                        (self.dir / THUMBS / f"{e['geo']}.jpg").write_bytes(context_thumb(img, pm | fm, food=fm))
            self.progress["done"] += len(es)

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
                pm, fm = group_masks(g, h, w, gs)
                r = food_crop(img, fm)
                if r is None:                    # 改完後菜太小、切不出來：舊的那筆拿掉，不然會一直顯示舊縮圖
                    self.entries.pop(f"{rel}#{gid}", None)
                    self.feats.pop(f"{rel}#{gid}", None)
                    self.progress["done"] += 1
                    continue
                crop, pieces, sharp = r
                (self.dir / THUMBS / f"{geo}.jpg").write_bytes(context_thumb(img, pm | fm, food=fm))
                parts = rel.split("/")
                e = {"key": f"{rel}#{gid}", "rel": rel, "gid": gid, "geo": geo, "session": parts[0],
                     "bucket": parts[1], "name": Path(parts[-1]).stem, "pieces": pieces, "sharp": round(sharp, 1),
                     "area": int(fm.sum()), **upd}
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


def rep_rank(e: dict):
    """一格有好幾盤（連拍）時，縮圖用哪一盤：最近修過輪廓的優先（不然會看到沒修的舊輪廓），都沒修過就用最清楚的。"""
    return e.get("edited", 0), e.get("sharp", 0)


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


# ---------------- 「品項」頁要顯示的內容 ----------------
LOW_FLOOR = 0.6


def build_view(idx: Index, cfg) -> dict:
    menu = load_menu(cfg)
    names = {d["id"]: d["name"] for d in menu["dishes"]}
    names[NONE] = "不是菜／空盤"
    min_img = int(cfg.get("dish_min_images", 30))
    min_sharp = float(cfg.get("dish_min_sharpness", 0) or 0)
    keys = [k for k, e in idx.entries.items() if not e.get("discard")]
    E = [idx.entries[k] for k in keys]
    if not E:
        return {"thr": None, "menu": [], "units": {}, "sections": [], "byDish": {}, "counts": {}}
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
    # 門檻要用「別天的錄影」來試：同一段錄影光線一樣，會太樂觀，換一天就全部掉到門檻下
    gsess = [E[i]["rel"].split("/")[0] for i in gi]
    calib = gsess if len(set(gsess)) >= 2 else [unit_of[i] for i in gi]
    thr, cover = auto_threshold(GF, glab, calib, default=float(cfg.get("dish_conf_thr", 0.8)))
    low = min(thr - 0.1, LOW_FLOOR)       # 低於這個才算「認不出來」；中間的都附上猜測讓你按是／否

    units = {}
    for u, g in enumerate(groups):
        g = sorted(g, key=lambda i: rep_rank(E[i]), reverse=True)    # 第一個當代表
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
        units[rep["key"]] = {"id": rep["key"], "members": [E[i]["key"] for i in g], "thumb": rep["geo"],
                             "dish": dish, "guess": guess, "conf": round(conf, 3), "session": rep["session"],
                             "bucket": rep["bucket"], "rel": rep["rel"], "pieces": rep.get("pieces", 1),
                             "sharp": rep.get("sharp", 0), "edited": sum(bool(E[i].get("edited")) for i in g),
                             "_c": c}

    sections = []
    free = [u for u in units.values() if not u["dish"]]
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
            gc = Counter()
            for u in us:
                if u["guess"]:
                    gc[u["guess"]] += len(u["members"])
            tot = sum(len(u["members"]) for u in us)
            sec = {"kind": "unnamed", "title": f"未命名第 {n} 群", "units": [u["id"] for u in us]}
            if gc:
                g0, n0 = gc.most_common(1)[0]
                if n0 / tot >= 0.6:                 # 這群大多像哪道菜（給「都是 X」按鈕用）；太雜就不建議
                    sec["guess"], sec["share"] = g0, round(n0 / tot, 2)
            sections.append(sec)
    for kind, cond, title in (("unsure", lambda u: low <= u["conf"] < thr, "系統猜「{}」，不確定"),
                              ("sure", lambda u: u["conf"] >= thr, "系統很有把握：{}")):
        by = defaultdict(list)
        for u in free:
            if u["guess"] and cond(u):
                by[u["guess"]].append(u)
        for gname, us in sorted(by.items(), key=lambda kv: -len(kv[1])):
            us.sort(key=lambda u: -u["conf"])          # 最像的排前面，越後面越可能猜錯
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
                 "low": cnt_img[d["id"]] < min_img} for d in menu["dishes"]]
    menu_out.sort(key=lambda m: m["name"])

    for u in units.values():
        u.pop("_c", None)
    todo = sum(1 for s in sections if s["kind"] in ("unnamed", "unsure") for _ in s["units"])
    return {"thr": round(thr, 3), "cover": cover, "minSharp": min_sharp, "minImages": min_img, "menu": menu_out,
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
        gs = groups_of(d, self.roles)
        for gid, g in gs.items():
            if not g["food"] and not any((s.get("flags") or {}).get("has_food") for s in g["plate"]):
                continue                      # 和品項頁一樣：有菜的盤子才猜
            _, fm = group_masks(g, h, w, gs)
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
