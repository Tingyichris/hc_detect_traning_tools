"""算盤子顏色：從資料集裡已經標好的盤子，自動算出這家店有哪幾種盤子顏色和它們的範圍。

獨立的工具，和標註工具分開。啟動：雙擊 D:/AI_train/算盤子顏色.bat
不用框盤子：盤子在哪裡，標註裡本來就有。流程：
  讀資料集 zip → 量每個盤子靠外的一圈 → 依色相自動分組 → 在網頁確認名稱 → 存成顏色檔（data/colors/店名_盤子顏色.json）
顏色檔要在跑偵測的那台機器匯入：plate_detect 的「匯入盤子顏色.bat」，或 python device/import_colors.py 顏色檔
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import webbrowser
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from common import load_config

HUES = 180
MIN_PLATES = 12           # 一種顏色至少要有幾個盤子才自成一組
MAX_GAP = 16              # 離每一組的中心都超過這麼遠：不硬塞，放到「其他」
RIM_INNER = 0.62          # 只看外圈，避開盤子中間的菜
DARK = 45                 # 比這暗的是陰影或輸送帶
CHECK_PER_GROUP = 150
NAMES = {"red": "紅", "orange": "橘", "yellow": "黃", "green": "綠", "light_green": "淺綠", "blue": "藍",
         "light_blue": "淺藍", "purple": "紫", "pink": "粉紅", "brown": "棕"}
EXTRA_NAMES = {"white": "白", "gray": "灰", "black": "黑", "unknown": "未知"}


# ---------------- 量盤子 ----------------
def circ_gap(a, b):
    d = np.abs(np.asarray(a, float) - b) % HUES
    return np.minimum(d, HUES - d)


def circ_median(h):
    h = np.asarray(h, float)
    c = np.angle(np.exp(2j * np.pi * h / HUES).mean()) * HUES / (2 * np.pi)
    return float((c + np.median((h - c + HUES / 2) % HUES - HUES / 2)) % HUES)


def main_hue(h):
    """只留最主要的色相（去掉沾到的菜、反光）"""
    n = np.bincount(h, minlength=HUES).astype(float)
    s = sum(np.roll(n, k) for k in range(-4, 5))
    return h[circ_gap(h, int(np.argmax(s))) <= 15]


def measure(img, poly):
    """一個盤子 → {hue, hues, lab, light}；hue 是 None 表示沒有色相（白、灰、黑）。太小或太暗回傳 None。"""
    x, y, w, h = cv2.boundingRect(poly)
    if w < 40 or h < 14:
        return None
    crop, p = img[y:y + h, x:x + w], poly - (x, y)
    rim = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(rim, [p], 255)
    hull = cv2.convexHull(p)[:, 0].astype(float)
    c = hull.mean(0)
    cv2.fillPoly(rim, [np.int32((hull - c) * RIM_INNER + c)], 0)
    H, L, S = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HLS))
    H = H % HUES                                 # OpenCV 偶爾會給 180，其實就是 0（紅）
    lit = (rim > 0) & (L > DARK)
    if lit.sum() < 30:
        return None
    col = lit & (S >= 25) & (L <= 245)
    if col.sum() < 0.5 * lit.sum():
        return {"hue": None, "light": float(np.median(L[lit]))}
    keep = main_hue(H[col])
    return {"hue": circ_median(keep), "light": float(np.median(L[lit])),
            "hues": np.random.default_rng(0).choice(keep, 60).astype(np.uint8)}


def read_plates(zip_path: Path, progress=lambda a, b: None) -> list[dict]:
    out, lock = [], threading.Lock()
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        yaml_names = z.read("data.yaml").decode("utf-8")
        m = re.search(r"^\s*(\d+):\s*plate\s*$", yaml_names, re.M)
        plate_id = m.group(1) if m else "0"
        imgs = sorted(n for n in names if n.startswith("images/") and n.lower().endswith((".jpg", ".png")))
        done = [0]

        def one(n):
            lb = "labels/" + n[len("images/"):].rsplit(".", 1)[0] + ".txt"
            res = []
            if lb in names:
                with lock:                       # ZipFile 不能同時讀
                    raw, txt = z.read(n), z.read(lb).decode()
                polys = [ln.split()[1:] for ln in txt.splitlines() if ln.split(" ", 1)[0] == plate_id]
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if polys else None
                if img is not None:
                    ih, iw = img.shape[:2]
                    for v in polys:
                        poly = np.int32(np.array(v, float).reshape(-1, 2) * (iw, ih))
                        r = measure(img, poly)
                        if r is None:
                            continue
                        x, y, w, h = cv2.boundingRect(poly)
                        pad = max(4, w // 12)
                        x0, y0 = max(0, x - pad), max(0, y - pad)
                        c = img[y0:y + h + pad, x0:x + w + pad]
                        f = min(1.0, 240 / c.shape[1])
                        if f < 1:
                            c = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                        r.update(jpg=cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(),
                                 poly=np.int32((poly - (x0, y0)) * f), width=w)
                        res.append(r)
            with lock:
                done[0] += 1
                if done[0] % 20 == 0:
                    progress(done[0], len(imgs))
            return res
        with ThreadPoolExecutor(min(6, max(2, (os.cpu_count() or 4) // 2))) as ex:
            for r in ex.map(one, imgs):
                out += r
    return out


# ---------------- 分組 ----------------
def group_hues(plates, idx):
    """依色相分組，不用先告訴它有幾種顏色 → ([每組的盤子編號], [哪一組都不像的])"""
    if not idx:
        return [], []
    hue = np.array([plates[i]["hue"] for i in idx])
    n = np.bincount(np.round(hue).astype(int) % HUES, minlength=HUES).astype(float)
    s = sum(np.roll(n, k) * w for k, w in ((-2, 1), (-1, 2), (0, 3), (1, 2), (2, 1))) / 9

    def valley(a, b):                            # 兩個高峰之間（短的那一邊）最低的地方
        d = (b - a) % HUES
        a, d = (a, d) if d <= HUES / 2 else (b, HUES - d)
        return min(s[(a + k) % HUES] for k in range(d + 1))
    peaks = []
    for h in sorted(range(HUES), key=lambda h: -s[h]):
        if s[h] < 1:
            break
        if all(valley(h, q) < 0.5 * s[h] for q in peaks):
            peaks.append(h)
    while True:
        gaps = np.stack([circ_gap(hue, q) for q in peaks]) if peaks else np.full((1, len(hue)), 999.0)
        near, dist = gaps.argmin(0), gaps.min(0)
        size = [int(((near == k) & (dist <= MAX_GAP)).sum()) for k in range(len(peaks))]
        small = [k for k in range(len(peaks)) if size[k] < MIN_PLATES]
        if not small:
            break
        peaks.pop(min(small, key=lambda k: size[k]))
    if not peaks:
        return [], list(idx)
    groups = [[i for i, k, d in zip(idx, near, dist) if k == g and d <= MAX_GAP] for g in range(len(peaks))]
    return groups, [i for i, d in zip(idx, dist) if d > MAX_GAP]


def split_group(plates, idx):
    """把一組拆成色相較低、較高的兩組"""
    hue = np.array([plates[i]["hue"] for i in idx])
    c = circ_median(hue)
    off = (hue - c + HUES / 2) % HUES - HUES / 2
    if np.ptp(off) < 2:
        raise ValueError("這組的顏色幾乎一樣，拆不開")
    a, b = np.percentile(off, (10, 90))
    for _ in range(30):
        hi = np.abs(off - b) < np.abs(off - a)
        if hi.all() or not hi.any():
            raise ValueError("這組的顏色幾乎一樣，拆不開")
        a, b = off[~hi].mean(), off[hi].mean()
    return [i for i, k in zip(idx, hi) if not k], [i for i, k in zip(idx, hi) if k]


def mask_ranges(m):
    out, start = [], None
    for h in range(HUES + 1):
        on = h < HUES and m[h]
        if on and start is None:
            start = h
        elif not on and start is not None:
            out.append([start, h - 1])
            start = None
    return out


def make_ranges(plates, named: dict[str, list[int]]) -> dict[str, list]:
    """每種顏色的 H 範圍（去掉頭尾 5%）；相鄰的顏色重疊時，每個色相只給比較像的那一種。"""
    dens, mask = {}, {}
    for nm, idx in named.items():
        h = np.concatenate([plates[i]["hues"] for i in idx]).astype(float)
        c = circ_median(h)
        lo, hi = np.percentile((h - c + HUES / 2) % HUES - HUES / 2, (5, 95))
        off = (np.arange(HUES) - c + HUES / 2) % HUES - HUES / 2
        mask[nm] = (off >= np.floor(lo)) & (off <= np.ceil(hi))
        n = np.bincount(h.astype(int), minlength=HUES).astype(float)
        dens[nm] = sum(np.roll(n, k) for k in range(-2, 3)) / len(h)
    if not named:
        return {}
    ks = list(named)
    best = np.argmax(np.stack([np.where(mask[k], dens[k], -1) for k in ks]), 0)
    return {k: mask_ranges(mask[k] & (best == j)) for j, k in enumerate(ks)}


# ---------------- 偵測程式（用它的判斷方式預先檢查） ----------------
def device_dir(cfg) -> Path | None:
    p = cfg.get("production_constants")
    return Path(p).resolve().parents[1] if p and Path(p).exists() else None


def production(cfg):
    """正式系統的顏色判斷程式（plate_detector.color）；沒有就回傳 None，只是不能預先檢查"""
    d = device_dir(cfg)
    if d is None:
        return None
    if str(d) not in sys.path:
        sys.path.append(str(d))
    try:
        from plate_detector import color
        return color
    except Exception as e:  # noqa: BLE001
        print(f"⚠ 讀不到正式系統的顏色判斷：{e}")
        return None


def current_colors(cfg) -> dict:
    """正式系統現在用的顏色 {名稱: {hue_ranges, lab_center}}：有店家設定檔就用它，沒有就是內建的"""
    d = device_dir(cfg)
    if d and (d / "detector_config" / "plate_colors.json").exists():
        try:
            return json.loads((d / "detector_config" / "plate_colors.json").read_text(encoding="utf-8"))["colors"]
        except Exception:  # noqa: BLE001
            pass
    c = production(cfg)
    if c is None:
        return {}
    if not hasattr(c, "_builtin"):
        c._builtin = {k: {"hue_ranges": [list(r) for r in v], "lab_center": list(c.LAB_COLOR_CENTERS[k])}
                      for k, v in c.HLS_HUE_RANGES.items()}
    return c._builtin


CHECK_LOCK = threading.Lock()


def classify(prod, plates, idx, colors: dict) -> list[str]:
    """用正式系統的程式、指定的顏色設定，判斷這些盤子"""
    with CHECK_LOCK:
        old = dict(prod.HLS_HUE_RANGES), dict(prod.LAB_COLOR_CENTERS)
        try:
            for tgt, key in ((prod.HLS_HUE_RANGES, "hue_ranges"), (prod.LAB_COLOR_CENTERS, "lab_center")):
                tgt.clear()
                tgt.update({k: [tuple(r) for r in v[key]] if key == "hue_ranges" else tuple(v[key])
                            for k, v in colors.items()})
            def one(i):
                img = cv2.imdecode(np.frombuffer(plates[i]["jpg"], np.uint8), 1)
                return prod.classify_plate_hls(img, plates[i]["poly"])[0]
            with ThreadPoolExecutor(min(6, max(2, (os.cpu_count() or 4) // 2))) as ex:
                return list(ex.map(one, idx))
        finally:
            for tgt, o in zip((prod.HLS_HUE_RANGES, prod.LAB_COLOR_CENTERS), old):
                tgt.clear()
                tgt.update(o)


def lab_center(prod, plates, idx) -> list[float]:
    a, b = [], []
    for i in idx:
        img, p = cv2.imdecode(np.frombuffer(plates[i]["jpg"], np.uint8), 1), plates[i]["poly"]
        seg, ring = prod.create_plate_ring_mask(img.shape, p)
        px = prod.select_color_sample_mask(seg, ring) & (cv2.cvtColor(img, cv2.COLOR_BGR2HLS)[:, :, 1] > DARK)
        if px.any():
            lab = cv2.cvtColor(prod.enhance_for_color_classification(img, seg), cv2.COLOR_BGR2LAB)
            a.append(np.median(lab[:, :, 1][px]))
            b.append(np.median(lab[:, :, 2][px]))
    return [float(round(np.median(a))), float(round(np.median(b)))]


def save_file(cfg, store: str, dataset: str, colors: dict) -> Path:
    """存成顏色檔；同一家店再存一次會換成新的，舊的改名留著"""
    store = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "", store).strip(" .")
    if not store:
        raise ValueError("請先填店名")
    out = Path(cfg["releases_dir"]).parent / "colors" / f"{store}_盤子顏色.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.replace(out.with_name(f"{out.stem}_舊_{datetime.now():%Y%m%d_%H%M%S}.json"))
    out.write_text(json.dumps({"store": store, "dataset": dataset,
                               "created": datetime.now().isoformat(timespec="seconds"),
                               "colors": {k: {**v, "label": NAMES[k]} for k, v in colors.items()}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ---------------- 網頁用 ----------------
class Page:
    lock = threading.RLock()
    dataset = ""
    busy = False
    error = ""
    done = (0, 0)
    plates: list[dict] = []
    groups: list[dict] = []       # {id, idx, name, kind: color / plain / other}
    next_id = 0


def datasets(cfg) -> list[str]:
    ps = [p for p in Path(cfg["releases_dir"]).glob("dataset_v*.zip") if re.fullmatch(r"dataset_v\d+", p.stem)]
    return [p.stem for p in sorted(ps, key=lambda p: -int(p.stem.split("_v")[1]))]


def _new(idx, kind, name=""):
    Page.next_id += 1
    return {"id": Page.next_id, "idx": idx, "kind": kind, "name": name}


def guess_name(hue, cur: dict) -> str:
    for nm, v in cur.items():
        if nm in NAMES and any(a <= hue <= b for a, b in v["hue_ranges"]):
            return nm
    for lim, nm in ((3, "red"), (14, "orange"), (27, "yellow"), (40, "light_green"), (85, "green"), (100, "light_blue"),
                    (130, "blue"), (155, "purple"), (HUES, "red")):
        if hue <= lim:
            return nm
    return "red"


def build_groups(cfg):
    P = Page.plates
    cur = current_colors(cfg)
    gs, rest = group_hues(P, [i for i, p in enumerate(P) if p["hue"] is not None])
    gs.sort(key=len, reverse=True)
    out = [_new(g, "color", guess_name(circ_median([P[i]["hue"] for i in g]), cur)) for g in gs]
    plain = [i for i, p in enumerate(P) if p["hue"] is None]
    for lo, hi, nm in ((170, 256, "white"), (66, 170, "gray"), (0, 66, "black")):
        g = [i for i in plain if lo <= P[i]["light"] < hi]
        if g:
            out.append(_new(g, "plain", nm))
    if rest:
        out.append(_new(rest, "other"))
    Page.groups = out


def start(cfg, dataset: str = ""):
    """在背景讀資料集（幾千張約十幾秒）"""
    ds = datasets(cfg)
    if not ds:
        raise ValueError("還沒有資料集，請先建立資料集")
    dataset = dataset or ds[0]
    if dataset not in ds:
        raise ValueError("沒有這版資料集")
    with Page.lock:
        if Page.busy or (Page.dataset == dataset and Page.plates and not Page.error):
            return
        Page.busy, Page.error, Page.dataset, Page.done, Page.plates, Page.groups = True, "", dataset, (0, 0), [], []

    def work():
        try:
            Page.plates = read_plates(Path(cfg["releases_dir"]) / f"{dataset}.zip",
                                      lambda a, b: setattr(Page, "done", (a, b)))
            with Page.lock:
                build_groups(cfg)
        except Exception as e:  # noqa: BLE001
            Page.error = str(e)
        Page.busy = False
    threading.Thread(target=work, daemon=True).start()


def proposal(cfg) -> dict:
    """目前的命名 → 每種顏色的設定（同名的組會合併）"""
    named: dict[str, list[int]] = {}
    for g in Page.groups:
        if g["kind"] == "color" and g["name"]:
            named.setdefault(g["name"], []).extend(g["idx"])
    prod = production(cfg)
    rng = make_ranges(Page.plates, named)
    out = {}
    for nm, idx in named.items():
        if not rng[nm]:
            continue                             # 完全被別的顏色蓋住（畫面會顯示認不出來）
        some = random.Random(0).sample(idx, min(CHECK_PER_GROUP, len(idx)))
        out[nm] = {"hue_ranges": rng[nm], "lab_center": lab_center(prod, Page.plates, some) if prod else [128.0, 128.0],
                   "plates": len(idx)}
    return out


def view(cfg) -> dict:
    with Page.lock:
        base = {"ok": True, "datasets": datasets(cfg), "dataset": Page.dataset, "busy": Page.busy,
                "done": Page.done, "error": Page.error, "names": NAMES}
        if Page.busy or not Page.plates:
            return base
        P, prop, cur, prod = Page.plates, proposal(cfg), current_colors(cfg), production(cfg)
        tot, now_ok, new_ok, gs = 0, 0, 0, []
        for g in Page.groups:
            idx = g["idx"]
            some = random.Random(1).sample(idx, min(CHECK_PER_GROUP, len(idx)))
            show = sorted(some, key=lambda i: -P[i]["width"])[:40]
            r = {"id": g["id"], "kind": g["kind"], "name": g["name"], "n": len(idx),
                 "thumbs": random.Random(2).sample(show, min(8, len(show)))}
            if g["kind"] == "color":
                r["hue"] = round(circ_median([P[i]["hue"] for i in idx])) % HUES
                r["ranges"] = prop.get(g["name"], {}).get("hue_ranges", [])
            if prod and prop:
                a, b = classify(prod, P, some, cur), classify(prod, P, some, prop)
                r["now"], r["new"] = Counter(a).most_common(4), Counter(b).most_common(4)
                r["checked"] = len(some)
                if g["kind"] == "color" and g["name"]:
                    w = len(idx) / len(some)
                    tot += len(idx)
                    now_ok += a.count(g["name"]) * w
                    new_ok += b.count(g["name"]) * w
            gs.append(r)
        base.update(groups=gs, labels={**NAMES, **EXTRA_NAMES}, plates=len(P),
                    now=round(100 * now_ok / tot) if tot else None, new=round(100 * new_ok / tot) if tot else None)
        return base


def api(cfg, req: dict) -> dict:
    act = req.get("act")
    if act == "load":
        start(cfg, req.get("dataset", ""))
        return view(cfg)
    msg = ""
    with Page.lock:
        if Page.busy or not Page.plates:
            raise ValueError("資料還沒讀完")
        g = next((g for g in Page.groups if g["id"] == req.get("id")), None)
        if act == "name":
            if g is None or g["kind"] != "color" or req.get("name", "") not in ("", *NAMES):
                raise ValueError("名稱不對")
            g["name"] = req.get("name", "")
        elif act == "split":
            if g is None or g["kind"] != "color":
                raise ValueError("這組不能拆")
            a, b = split_group(Page.plates, g["idx"])
            k, cur = Page.groups.index(g), current_colors(cfg)
            pair = [_new(x, "color", guess_name(circ_median([Page.plates[i]["hue"] for i in x]), cur)) for x in (a, b)]
            if pair[0]["name"] == pair[1]["name"]:
                pair[1]["name"] = ""             # 留給人選，不然兩組又會合起來
            Page.groups[k:k + 1] = pair
        elif act == "reset":
            build_groups(cfg)
        elif act == "save":
            colors = proposal(cfg)
            if not colors:
                raise ValueError("還沒有選任何顏色名稱")
            out = save_file(cfg, str(req.get("store", "")), Page.dataset, colors)
            msg = f"已存成顏色檔：{out}"
            if os.name == "nt" and not req.get("quiet"):
                import subprocess
                subprocess.Popen(["explorer", "/select,", str(out)])
        else:
            raise ValueError("不認得的動作")
    return {**view(cfg), "msg": msg}


class Handler(BaseHTTPRequestHandler):
    cfg: dict = {}
    last = time.time()

    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json; charset=utf-8", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _run(self, fn):
        Handler.last = time.time()
        try:
            fn()
        except ConnectionError:
            pass
        except Exception as e:  # noqa: BLE001
            self._send({"ok": False, "msg": str(e)}, code=400)

    def do_GET(self):
        def go():
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            web = Path(__file__).resolve().parent / "web"
            if u.path == "/":
                self._send((web / "colors.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/theme.css":
                self._send((web / "theme.css").read_bytes(), "text/css; charset=utf-8")
            elif u.path == "/api/colors":
                self._send(view(self.cfg))
            elif u.path == "/api/ping":
                self._send({"ok": True})
            elif u.path == "/color_thumb" and q.get("d") == Page.dataset:
                self._send(Page.plates[int(q["i"])]["jpg"], "image/jpeg")
            else:
                self._send({"ok": False, "msg": "not found"}, code=404)
        self._run(go)

    def do_POST(self):
        self._run(lambda: self._send(api(self.cfg, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--port", type=int, default=0, help="0 = 自動找空的 port")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    Handler.cfg = load_config(args.config)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"算盤子顏色：{url}\n（網頁關掉後約 1 分鐘會自動結束）", flush=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while time.time() - Handler.last < 75:       # 瀏覽器在背景分頁時，計時器最慢 1 分鐘才動一次
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    srv.shutdown()


if __name__ == "__main__":
    main()
