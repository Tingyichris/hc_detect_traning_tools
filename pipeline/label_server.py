"""網頁版標註工具的本機伺服器（只聽 127.0.0.1，不連網）。

用法：
    python pipeline/label_server.py                 # 開瀏覽器標註「待審」畫面
    python pipeline/label_server.py --no-browser    # 只開伺服器
瀏覽器分頁關掉約 30 秒後，伺服器會自動結束。
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from common import (PIPELINE_DIR, REASON_PRIORITY, REASON_TEXT, add_class, class_list, class_roles, load_config,
                    plate_geometry, read_json, write_json)
import dish as D
import outliner as OL
from foodinfer import SUSPECT_TEXT
from refine import plate_like, refine_plate

WEB = Path(__file__).resolve().parent / "web"
AUTO_HOLE = "盤子中間的菜"


class State:
    cfg: dict = {}
    root: Path = Path(".")
    last_ping = time.time()
    pinged = False
    cfg_path: Path = PIPELINE_DIR / "config.yaml"


def role(label) -> str | None:
    return "check" if label == "_check" else class_roles(State.cfg).get(label)


def food_todo(d: dict) -> list[str]:
    """這張圖還要人看的「推算的菜」原因（可疑的、評分用的；確認過的不算）"""
    why = []
    for s in d.get("shapes", []):
        fl = s.get("flags") or {}
        if fl.get("auto_food") and not fl.get("checked"):
            why += fl.get("suspect") or []
        why += fl.get("food_suspect") or []
    return list(dict.fromkeys(why))


def item_info(jp: Path, bucket: str | None = None) -> dict:
    d = read_json(jp)
    f = d.get("flags", {})
    if bucket == "food":                    # 檢查推算的菜（升級加入菜之後，只做一次）
        why = food_todo(d)
        status = "discard" if f.get("discard") else ("todo" if why else "done")
        return {"id": jp.relative_to(State.root).as_posix(), "session": jp.parent.parent.name,
                "bucket": jp.parent.name, "name": jp.stem, "status": status,
                "reasons": [SUSPECT_TEXT.get(r, r) for r in why],
                "priority": 2 if [r for r in why if r != "eval"] else 1,
                "plates": sum(1 for s in d.get("shapes", []) if role(s.get("label")) == "plate")}
    has_check = any(s.get("label") == "_check" for s in d.get("shapes", []))
    reasons = d.get("meta", {}).get("reasons", [])
    if f.get("discard"):
        status = "discard"
    elif f.get("reviewed") and not has_check:
        status = "done"
    else:
        status = "todo"
    rel = jp.relative_to(State.root).as_posix()
    return {"id": rel, "session": jp.parent.parent.name, "bucket": jp.parent.name, "name": jp.stem,
            "status": status, "reasons": [REASON_TEXT.get(r, r) for r in reasons],
            "priority": max([REASON_PRIORITY.get(r, 1) for r in reasons] or [1]),
            "plates": sum(1 for s in d.get("shapes", []) if role(s.get("label")) == "plate")}


def has_auto_food(jp: Path) -> bool:
    t = jp.read_text(encoding="utf-8")
    return '"auto_food"' in t or '"food_suspect"' in t


def list_items(bucket: str):
    out = []
    pat = "*/*/*.json" if bucket == "food" else f"*/{bucket}/*.json"
    for jp in State.root.glob(pat):
        try:
            if bucket == "food" and not has_auto_food(jp):
                continue
            out.append(item_info(jp, bucket))
        except Exception:
            continue
    # 待審優先、再依優先度、錄影、檔名
    out.sort(key=lambda i: (i["status"] != "todo", -i["priority"], i["session"], i["name"]))
    return out


def safe_path(rel: str) -> Path:
    p = (State.root / unquote(rel)).resolve()
    if State.root.resolve() not in p.parents:
        raise ValueError("bad path")
    return p


def shapes_from_mask(m: np.ndarray, gid, has_manual_food=False, desc="人工修改", label="plate"):
    g = plate_geometry(m.astype(np.uint8), State.cfg.get("food_hull_ratio", 0.93))
    if g is None:
        return []
    if role(label) != "plate":
        label = "plate"
    out = [{"label": label, "points": p.astype(float).tolist(), "group_id": gid, "shape_type": "polygon",
            "flags": {"has_food": bool(g["has_food"] or has_manual_food)}, "description": desc}
           for p in g["outers"]]
    out += [{"label": "food", "points": h.astype(float).tolist(), "group_id": gid, "shape_type": "polygon",
             "flags": {}, "description": AUTO_HOLE} for h in g["holes"]]
    return out


def group_mask(shapes, h, w):
    m = np.zeros((h, w), np.uint8)
    for s in shapes:
        if role(s.get("label")) in ("plate", "other") and len(s["points"]) >= 3:
            cv2.fillPoly(m, [np.asarray(s["points"]).round().astype(np.int32)], 1)
    for s in shapes:
        if role(s.get("label")) == "food" and len(s["points"]) >= 3:
            cv2.fillPoly(m, [np.asarray(s["points"]).round().astype(np.int32)], 0)
    return m


def api_outline(req):
    """重新描一盤（或智慧框選拉的框）：engine 決定由誰描（SAM 2、我的權重、只用顏色）。
    box：盤子的框；foods：現有的菜的框（沒有就由程式自己找）；flags：盤子原本的 flags（菜名等，照舊）。"""
    engine = req.get("engine", "sam2")
    if engine not in {e["key"] for e in OL.available(State.cfg)}:
        return {"ok": False, "msg": f"「{OL.ENGINES.get(engine, engine)}」的模型檔不在 models 資料夾"}
    ip = safe_path(req["id"]).with_suffix(".jpg")
    img = cv2.imread(str(ip))
    h, w = img.shape[:2]
    others = group_mask(req.get("others", []), h, w) > 0
    res = OL.outline(State.cfg, img, req["box"], engine, req.get("foods"), others, (str(ip), ip.stat().st_mtime))
    if res is None:
        return {"ok": False, "msg": "我的權重在這裡沒有找到盤子" if engine == "mine" else "描不出盤子"}
    return {"ok": True, "state": "ok",
            "shapes": OL.make_shapes(res, req.get("group_id"), engine, req.get("label", "plate"), req.get("flags"))}


def api_smart(req):
    """智慧框選：在框內找出盤面（挖掉菜）。engine 沒給或是 color＝用顏色找。"""
    if req.get("engine", "color") != "color":
        return api_outline(req)
    jp = safe_path(req["id"])
    img = cv2.imread(str(jp.with_suffix(".jpg")))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in req["box"]]
    x0, x1 = sorted((max(0, x0), min(w, x1)))
    y0, y1 = sorted((max(0, y0), min(h, y1)))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return {"ok": False, "msg": "框太小"}
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = 1
    others = group_mask(req.get("others", []), h, w) > 0
    new, st = refine_plate(img, m, others)
    if st == "ok" and not plate_like(img, new):
        st = "doubt"                      # 找到的形狀不太像盤子（可能框到輸送帶），還是給你，但提醒
    if st not in ("ok", "doubt"):
        # 退而求其次：框的內接橢圓
        new = np.zeros((h, w), np.uint8)
        cv2.ellipse(new, ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2), 0, 0, 360, 1, -1)
        new[others] = 0
    return {"ok": True, "state": st,
            "shapes": shapes_from_mask(new, req.get("group_id"), desc="智慧框選", label=req.get("label", "plate"))}


def api_brush(req):
    """筆刷：在這一組的遮罩上加/擦，回傳新的多邊形。"""
    jp = safe_path(req["id"])
    d = read_json(jp)
    h, w = d["imageHeight"], d["imageWidth"]
    shapes = req.get("shapes", [])
    manual = [s for s in shapes if role(s.get("label")) == "food"
              and not str(s.get("description", "")).startswith(AUTO_HOLE)]
    plab = next((s["label"] for s in shapes if role(s.get("label")) == "plate"), req.get("label", "plate"))
    m = group_mask(shapes, h, w)
    for st in req.get("strokes", []):
        pts = np.asarray(st["pts"], float).round().astype(np.int32)
        r = max(1, int(round(st["r"])))
        val = 1 if st.get("add", True) else 0
        for k in range(len(pts)):
            cv2.circle(m, tuple(pts[k]), r, val, -1)
            if k:
                cv2.line(m, tuple(pts[k - 1]), tuple(pts[k]), val, 2 * r)
    others = group_mask(req.get("others", []), h, w) > 0
    m[others] = 0
    out = shapes_from_mask(m, req.get("group_id"), bool(manual), label=plab)
    if out:
        mm = np.zeros((h, w), np.uint8)
        for s in manual:
            cv2.fillPoly(mm, [np.asarray(s["points"]).round().astype(np.int32)], 1)
        keep = []
        for s in out:   # 已經被手畫的菜蓋住的自動洞，不重複
            if s["label"] == "food" and s.get("description") == AUTO_HOLE:
                hm = np.zeros((h, w), np.uint8)
                cv2.fillPoly(hm, [np.asarray(s["points"]).round().astype(np.int32)], 1)
                if (hm & mm).sum() > 0.5 * max(1, hm.sum()):
                    continue
            keep.append(s)
        out = keep + manual
    return {"ok": True, "shapes": out}


DISH_FLAGS = ("dish", "dish_by", "dish_guess", "dish_conf")


def _bbox(shapes):
    pts = np.concatenate([np.asarray(s["points"], float).reshape(-1, 2) for s in shapes]) if shapes else np.zeros((1, 2))
    return (*pts.min(0), *pts.max(0))


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def api_save(req):
    jp = safe_path(req["id"])
    d = read_json(jp)
    # 品項頁可能在標註頁打開之後才改了品項：網頁送來的盤子沒有品項時，沿用檔案裡的
    old = {}
    for s in d.get("shapes", []):
        if role(s.get("label")) == "plate" and s.get("group_id") is not None:
            fl = s.get("flags") or {}
            old.setdefault(s["group_id"], {}).update({k: fl[k] for k in DISH_FLAGS if k in fl})
    # 盤子整個重畫（智慧框選、刪掉再畫）會拿到新的群組號碼：跟原本位置幾乎一樣的舊盤子，品項也帶過來
    new_gids = {s.get("group_id") for s in req["shapes"] if role(s.get("label")) == "plate"}
    gone = [(g, _bbox([s for s in d.get("shapes", []) if s.get("group_id") == g and role(s.get("label")) == "plate"]))
            for g in old if g not in new_gids and old[g].get("dish")]
    for s in req["shapes"]:
        if role(s.get("label")) != "plate":
            continue
        g = s.get("group_id")
        if g not in old and gone and not (s.get("flags") or {}).get("dish"):
            b = _bbox([t for t in req["shapes"] if t.get("group_id") == g and role(t.get("label")) == "plate"] or [s])
            best = max(gone, key=lambda x: _iou(b, x[1]))
            if _iou(b, best[1]) >= 0.5:
                old[g] = old[best[0]]
                gone.remove(best)
        if g in old:
            fl = s.setdefault("flags", {})
            for k, v in old[g].items():
                fl.setdefault(k, v)
    d["shapes"] = req["shapes"]
    flags = d.setdefault("flags", {})
    for k in ("reviewed", "discard"):
        if k in req.get("flags", {}):
            flags[k] = bool(req["flags"][k])
    rf = req.get("flags", {})
    if rf.get("food_checked") or (rf.get("reviewed") and not rf.get("discard")):
        for s in d["shapes"]:                       # 人看過了：推算的菜算確認過
            fl = s.get("flags") or {}
            if fl.get("auto_food"):
                fl["checked"] = True
            fl.pop("food_suspect", None)
    if flags.get("reviewed") and not flags.get("discard"):
        for s in d["shapes"]:
            desc = str(s.get("description", ""))
            if desc.startswith("⚠"):
                s["description"] = "已人工確認：" + desc.lstrip("⚠ ")
    d["imageData"] = None
    write_json(jp, d)
    Dish.edits.append(jp.relative_to(State.root.resolve()).as_posix())
    Dish.dirty = True           # 品項頁下次整頁讀取時要重算，不能拿記憶體裡的舊縮圖
    return {"ok": True, "item": item_info(jp, req.get("bucket"))}


# ---------------- 品項頁 ----------------
class Dish:
    idx: D.Index | None = None
    view: dict | None = None
    building = False
    dirty = False          # 取過名字後還沒重算（主控台的待確認數、重開頁面看到的都要更新）
    timer: threading.Timer | None = None
    error = ""
    edits: list[str] = []  # 標註頁存過的檔案，依順序；品項頁記得看到第幾筆，回到畫面時只補後面的
    lock = threading.Lock()
    idx_lock = threading.Lock()     # 背景重算和「只重算一張」不要同時動索引


def _dish_changed():
    """取名字、合併、刪除後呼叫：停手 3 秒後在背景重算一次（連續操作只算最後一次）"""
    with Dish.lock:
        Dish.dirty = True
        if Dish.timer:
            Dish.timer.cancel()
        Dish.timer = threading.Timer(3.0, _dish_rebuild_quiet)
        Dish.timer.daemon = True
        Dish.timer.start()


def _dish_rebuild_quiet():
    with Dish.lock:
        if Dish.building or not Dish.dirty:
            return
        Dish.building = True
        Dish.dirty = False
    _dish_build()


def _dish_build():
    try:
        with Dish.idx_lock:
            if Dish.idx is None:
                Dish.idx = D.Index(State.cfg)
            Dish.idx.refresh()
            Dish.idx.progress["stage"] = "view"
            view = D.build_view(Dish.idx, State.cfg)
        Dish.view = view
        D.write_summary(State.cfg, view)
        Dish.error = ""
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        Dish.error = str(e)
    finally:
        Dish.building = False


def api_dish_view(q):
    with Dish.lock:
        if q.get("refresh") or Dish.view is None or (Dish.dirty and not Dish.building):
            if not Dish.building:
                Dish.building = True
                Dish.dirty = False
                Dish.view = None
                threading.Thread(target=_dish_build, daemon=True).start()
        if Dish.building and Dish.view is not None:
            Dish.view = None        # 正在背景重算：重開的頁面等新的，不給舊的
    if Dish.building or Dish.view is None:
        pr = Dish.idx.progress if Dish.idx else {"stage": "load", "done": 0, "total": 0}
        return {"building": True, "progress": pr, "error": Dish.error}
    return {"building": False, "seq": len(Dish.edits), "view": Dish.view, "menu": D.load_menu(State.cfg)}


def api_dish_patch(req):
    """從標註頁修完輪廓回來：只重算改過的那幾張圖，不重新分群。
    rels：改過的標註檔（第一個是雙擊打開的那張）；uid：雙擊的那一格；
    units：品項頁上跟這些圖有關的那幾格（id、members，第一個成員是目前的代表）。
    回傳每格更新後的成員、縮圖、品項；盤子重畫後換了新號碼的，補進原本那一格（位置不變）。"""
    rels = list(dict.fromkeys(req["rels"]))
    for rel in rels:
        safe_path(rel)
    with Dish.idx_lock:
        if Dish.idx is None:
            Dish.idx = D.Index(State.cfg)
        now = [k for rel in rels for k in Dish.idx.refresh_one(rel)]
        ents = dict(Dish.idx.entries)
    live = lambda k: k in ents and not ents[k].get("discard")  # noqa: E731
    known = {k for u in req.get("units", []) for k in u.get("members", [])}
    fresh = [k for k in now if k not in known and live(k)]
    rel_of = lambda k: k.rsplit("#", 1)[0]  # noqa: E731

    def info(uid, mem):
        if not mem:
            return {"id": uid, "members": []}
        # 同一盤連拍合併成一格時，縮圖要顯示剛修的那張（不是最清楚的那張），才看得到修改結果
        cand = [k for k in mem if rel_of(k) == rels[0]] if uid == req.get("uid") else []
        rk = max(cand or mem, key=lambda k: D.rep_rank(ents[k]))
        rep = ents[rk]
        return {"id": uid, "members": [rk] + [k for k in mem if k != rk], "thumb": rep["geo"],
                "pieces": rep.get("pieces", 1), "sharp": rep.get("sharp", 0), "dish": rep.get("dish"),
                "edited": sum(bool(ents[k].get("edited")) for k in mem),
                "rel": rep["rel"], "bucket": rep["bucket"], "session": rep["session"]}

    out = []
    for u in req.get("units", []):
        mem = [k for k in u.get("members", []) if live(k)]
        lost = {rel_of(k) for k in u.get("members", []) if k not in mem}
        add = [k for k in fresh if rel_of(k) in lost]
        fresh = [k for k in fresh if k not in add]
        out.append(info(u["id"], mem + add))
    return {"ok": True, "units": out, "extra": [info(k, [k]) for k in fresh]}


def api_dish_export(req):
    """品項頁挑好的盤子 → 圖和標記複製到新資料夾，並打開它。
    同一張圖上其他盤的標記一律保留：不然會以為那些盤還沒畫、又畫一次，匯入後就重複了。"""
    from export_dish import export
    keys = {str(k) for k in req.get("keys", [])}
    for k in keys:
        safe_path(k.rsplit("#", 1)[0])
    if not keys:
        return {"ok": False, "msg": "沒有選圖"}
    names = {d["id"]: d["name"] for d in D.load_menu(State.cfg)["dishes"]}
    ents = Dish.idx.entries if Dish.idx else {}
    ids = list(dict.fromkeys(e["dish"] for e in (ents.get(k, {}) for k in sorted(keys)) if e.get("dish") in names))
    out, r = export(State.cfg, ids, names, keep_all=True, only=keys)
    if out is None:
        return {"ok": False, "msg": "選的圖都找不到了，按「重新猜」更新畫面再試"}
    if req.get("open", True):
        import os
        os.startfile(str(out))
    return {"ok": True, "folder": str(out), "images": r["st"]["張"], "plates": sum(r["plates"].values())}


def _entry_write(key, dish=D.KEEP, extra=None):
    rel, gid = key.rsplit("#", 1)
    safe_path(rel)
    mt = D.write_group(State.root, class_roles(State.cfg), rel, gid, dish, extra)
    e = Dish.idx.entries.get(key) if Dish.idx else None
    if e is not None and mt:
        if dish is not D.KEEP:
            e["dish"], e["by"] = dish, "human" if dish else None
            e["not_food"] = dish == D.NONE
        # 同一個檔案的其他盤也要更新修改時間，下次掃描才不會整個重算
        for k2, e2 in Dish.idx.entries.items():
            if e2["rel"] == rel:
                e2["mtime"] = mt
    return mt


def api_dish_assign(req):
    """changes: [{key, dish}]；dish = 菜單代號、"_none"（不是菜）或 null（拿掉品項）"""
    n = 0
    for c in req.get("changes", []):
        if _entry_write(c["key"], c.get("dish") or None):
            n += 1
    if Dish.idx:
        Dish.idx.save()
    if n:
        _dish_changed()
    return {"ok": True, "n": n}


def api_dish_menu(req):
    cfg = State.cfg
    with D.LOCK:
        m = D.load_menu(cfg)
        op = req.get("op")
        name = str(req.get("name", "")).strip()
        if op == "add":
            if not name:
                return {"ok": False, "msg": "請輸入菜名"}
            ex = next((d for d in m["dishes"] if d["name"] == name), None)
            if ex:
                return {"ok": True, "dish": ex, "menu": m}
            dsh = {"id": D.new_id(m, "d"), "name": name}
            m["dishes"].append(dsh)
            D.save_menu(cfg, m)
            return {"ok": True, "dish": dsh, "menu": m}
        if op == "rename":
            if not name:
                return {"ok": False, "msg": "請輸入菜名"}
            if any(d["name"] == name and d["id"] != req["id"] for d in m["dishes"]):
                return {"ok": False, "msg": f"已經有「{name}」了，要合併請把它拖到那道菜上"}
            for d in m["dishes"]:
                if d["id"] == req["id"]:
                    d["name"] = name
            D.save_menu(cfg, m)
            return {"ok": True, "menu": m}
        if op == "merge":
            src, dst = req["src"], req["dst"]
            if src == dst or not any(d["id"] == dst for d in m["dishes"]):
                return {"ok": False, "msg": "合併對象不存在"}
            keys = [k for k, e in (Dish.idx.entries.items() if Dish.idx else []) if e.get("dish") == src]
            for k in keys:
                _entry_write(k, dst)
            m["dishes"] = [d for d in m["dishes"] if d["id"] != src]
            D.save_menu(cfg, m)
            if Dish.idx:
                Dish.idx.save()
            _dish_changed()
            return {"ok": True, "menu": m, "n": len(keys)}
        if op == "delete":
            if Dish.idx and any(e.get("dish") == req["id"] for e in Dish.idx.entries.values()):
                return {"ok": False, "msg": "這道菜還有標過的盤子，請先搬走或合併"}
            m["dishes"] = [d for d in m["dishes"] if d["id"] != req["id"]]
            D.save_menu(cfg, m)
            return {"ok": True, "menu": m}
    return {"ok": False, "msg": "不認得的操作"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        State.last_ping = time.time()
        State.pinged = True
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (WEB / "annotator.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/theme.css":
                return self._send(200, (WEB / "theme.css").read_bytes(), "text/css; charset=utf-8")
            if u.path == "/dish":
                return self._send(200, (WEB / "dish.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/dish/view":
                return self._json(api_dish_view(q))
            if u.path == "/api/dish/edits":
                n = len(Dish.edits)
                return self._json({"seq": n, "rels": list(dict.fromkeys(Dish.edits[int(q.get("since", 0)):n]))})
            if u.path == "/thumb":
                g = q.get("g", "")
                if not g.isalnum():
                    raise ValueError("bad thumb")
                return self._send(200, (D.dish_dir(State.cfg) / D.THUMBS / f"{g}.jpg").read_bytes(), "image/jpeg")
            if u.path == "/api/list":
                return self._json({"items": list_items(q.get("bucket", "review"))})
            if u.path == "/api/item":
                jp = safe_path(q["id"])
                return self._json({"data": read_json(jp), "item": item_info(jp, q.get("bucket"))})
            if u.path == "/img":
                return self._send(200, safe_path(q["id"]).with_suffix(".jpg").read_bytes(), "image/jpeg")
            if u.path == "/api/ping":
                return self._json({"ok": True})
            if u.path == "/api/info":
                State.cfg = load_config(State.cfg_path)       # 重新讀，拿到最新的類別
                return self._json({"reasons": REASON_TEXT, "classes": class_list(State.cfg),
                                   "engines": OL.available(State.cfg)})
        except Exception as e:  # noqa: BLE001
            return self._json({"ok": False, "msg": str(e)}, 400)
        self._json({"ok": False, "msg": "not found"}, 404)

    def do_POST(self):
        State.last_ping = time.time()
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if urlparse(self.path).path == "/api/class":     # 新增類別（寫進 config.yaml）
                try:
                    c = add_class(State.cfg_path, req.get("key") or req.get("name", ""), req.get("name", ""),
                                  req.get("role", "other"), req.get("color"))
                except ValueError as e:
                    return self._json({"ok": False, "msg": str(e)})
                State.cfg = load_config(State.cfg_path)
                return self._json({"ok": True, "cls": c, "classes": class_list(State.cfg)})
            if urlparse(self.path).path == "/api/shutdown":     # 主控台要開始別的工作時會叫它關掉
                State.quit = True
                return self._json({"ok": True})
            fn = {"/api/save": api_save, "/api/smart": api_smart, "/api/brush": api_brush, "/api/outline": api_outline,
                  "/api/dish/assign": api_dish_assign, "/api/dish/menu": api_dish_menu,
                  "/api/dish/patch": api_dish_patch, "/api/dish/export": api_dish_export}.get(urlparse(self.path).path)
            if fn is None:
                return self._json({"ok": False, "msg": "not found"}, 404)
            return self._json(fn(req))
        except Exception as e:  # noqa: BLE001
            return self._json({"ok": False, "msg": str(e)}, 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--port", type=int, default=0, help="0 = 自動找空的 port")
    ap.add_argument("--bucket", default="review", choices=["review", "confident", "empty", "food"])
    ap.add_argument("--page", default="label", choices=["label", "dish"], help="dish = 直接打開「品項」頁")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--idle", type=int, default=30, help="瀏覽器關掉幾秒後自動結束")
    args = ap.parse_args()
    State.cfg_path = Path(args.config) if args.config else State.cfg_path
    State.cfg = load_config(State.cfg_path)
    State.root = Path(State.cfg["sessions_dir"])
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    url = f"{base}/dish" if args.page == "dish" else f"{base}/?bucket={args.bucket}"
    print(f"標註工具：{url}")
    print("（瀏覽器分頁關掉後約 30 秒會自動結束）")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(2)
            if getattr(State, "quit", False):
                time.sleep(1)                      # 讓瀏覽器最後一筆存檔寫完
                break
            if State.pinged and time.time() - State.last_ping > args.idle:
                break
            if not State.pinged and time.time() - State.last_ping > 300:   # 5 分鐘都沒打開
                break
    except KeyboardInterrupt:
        pass
    srv.shutdown()
    try:
        from review_report import build_report
        _, pending = build_report(State.cfg)
        print(f"標註工具已關閉，還有 {pending} 張待審")
    except Exception as e:  # noqa: BLE001
        print(f"標註工具已關閉（報告更新失敗：{e}）")


if __name__ == "__main__":
    main()
