"""內建標註審查工具：不用另外安裝任何軟體，直接檢查、修改自動標註。

用法：
    python pipeline/review_tool.py                  # 依優先順序打開所有「待審」畫面
    python pipeline/review_tool.py --all            # 連已經審過的也一起看
    python pipeline/review_tool.py --bucket confident   # 抽查「高信心自動通過」的畫面
    python pipeline/review_tool.py --session 20261217_101500   # 只看某一次錄影

顏色：綠＝盤子　黃＝菜（從盤子挖掉的部分）　紅＝模型覺得有問題的盤子　紅色 ? 框＝可能漏掉的盤子　藍＝外框（自動算）

滑鼠：
    左鍵點形狀        選取
    拖曳選取形狀的點  移動那個點
    雙擊選取形狀的邊  在那裡加一個點
    右鍵點在點上      刪掉那個點
按鍵（先點一下視窗）：
    N  新增盤子（左鍵沿盤子邊緣點一圈 → Enter 完成，Esc 取消）
    F  在選取的盤子上畫「菜」（盤子會自動挖掉這塊）
    B  筆刷模式：左鍵塗＝加到選取的盤子、右鍵塗＝擦掉（[ ] 調筆刷大小，再按 B 回到一般模式）
    Del / X  刪除選取的形狀      C  刪掉所有紅色 ? 框（確認沒有漏掉的盤子後）
    Z  復原      Tab  換選下一個形狀      + / -  縮放      H  顯示/隱藏說明
    空白鍵  確認這張沒問題 → 存檔並跳下一張
    K  丟棄這張（不拿去訓練）      A / ←  上一張      D / →  下一張      Q  存檔離開
修改會直接存回同一個 json（LabelMe 格式），build_dataset.py 會讀它。
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import cv2
import numpy as np

from common import REASON_PRIORITY, REASON_TEXT, load_config, plate_geometry, put_text, read_json, write_json

WIN = "review"
KEY_LEFT, KEY_RIGHT, KEY_DEL = 2424832, 2555904, 3014656
GREEN, YELLOW, RED, BLUE, CYAN = (80, 220, 80), (0, 220, 255), (0, 0, 255), (255, 160, 0), (255, 255, 0)
TOP = 52
AUTO_HOLE = "盤子中間的菜"
HELP = [
    "滑鼠：左鍵點形狀＝選取　拖曳選取形狀的點＝移動　雙擊邊線＝加點　右鍵點在點上＝刪點",
    "N 新增盤子（左鍵點一圈 → Enter 完成，Esc 取消）　F 在選取的盤子上畫菜　Del/X 刪除選取　C 刪掉所有紅色 ? 框",
    "B 筆刷（左鍵塗＝加到選取的盤子，右鍵塗＝擦掉，[ ] 大小）　Z 復原　Tab 換選下一個　+/- 縮放　H 隱藏說明",
    "空白鍵＝確認這張並下一張　K 丟棄這張　A/← 上一張　D/→ 下一張　Q 存檔離開",
]


def collect(cfg, bucket, include_done, session):
    items = []
    for sdir in sorted(Path(cfg["sessions_dir"]).glob("*")):
        if session and sdir.name != session:
            continue
        for jp in sorted((sdir / bucket).glob("*.json")):
            d = read_json(jp)
            f = d.get("flags", {})
            has_check = any(s["label"] == "_check" for s in d.get("shapes", []))
            done = f.get("discard") or (f.get("reviewed") and not has_check)
            if done and not include_done:
                continue
            reasons = d.get("meta", {}).get("reasons", [])
            pri = max([REASON_PRIORITY.get(r, 1) for r in reasons] or [1])
            items.append((-pri, sdir.name, jp.name, jp))
    items.sort()
    return [i[-1] for i in items]


def _pts(s):
    return np.asarray(s["points"], np.float64)


def _area(s):
    p = _pts(s)
    if s["shape_type"] == "rectangle":
        return abs((p[1, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
    return abs(cv2.contourArea(p.astype(np.float32)))


def _inside(s, x, y):
    p = _pts(s)
    if s["shape_type"] == "rectangle":
        return min(p[:, 0]) <= x <= max(p[:, 0]) and min(p[:, 1]) <= y <= max(p[:, 1])
    if len(p) < 3:
        return False
    return cv2.pointPolygonTest(p.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), False) >= 0


class Editor:
    def __init__(self, cfg, paths):
        self.cfg, self.paths = cfg, paths
        self.show_help, self.brush, self.mouse = True, 12, (0, 0)
        self.stats = {"confirmed": 0, "discarded": 0, "edited": 0}
        self.load(0)

    # ---------- 檔案 ----------
    def load(self, i):
        self.i = i
        self.jp = self.paths[i]
        self.d = read_json(self.jp)
        self.img = cv2.imread(str(self.jp.with_suffix(".jpg")))
        if self.img is None:
            self.img = np.zeros((self.d.get("imageHeight", 480), self.d.get("imageWidth", 640), 3), np.uint8)
        h, w = self.img.shape[:2]
        self.scale = float(np.clip(min(1500 / w, 800 / h), 0.5, 3.0))
        self.shapes = self.d.get("shapes", [])
        self.undo_stack, self.sel, self.drag = [], None, None
        self.mode, self.draw_pts, self.draw_label, self.stroke = "edit", [], None, None
        self.dirty = False
        self.msg = ""

    def save(self, reviewed=None, discard=None):
        flags = self.d.setdefault("flags", {})
        if reviewed is not None:
            flags["reviewed"] = reviewed
        if discard is not None:
            flags["discard"] = discard
        if reviewed and not discard:
            for s in self.shapes:          # 審過了，拿掉警告記號
                desc = str(s.get("description", ""))
                if desc.startswith("⚠"):
                    s["description"] = "已人工確認：" + desc.lstrip("⚠ ")
        self.d["shapes"] = self.shapes
        self.d["imageData"] = None
        write_json(self.jp, self.d)
        if self.dirty:
            self.stats["edited"] += 1
        self.dirty = False

    def go(self, i):
        if self.dirty:
            self.save()
        if i >= len(self.paths):
            self.msg = "全部看完了！按 Q 離開（或 A 回上一張）"
            return
        self.load(max(0, i))

    # ---------- 編輯工具 ----------
    def push(self):
        self.undo_stack.append(copy.deepcopy(self.shapes))
        self.undo_stack = self.undo_stack[-60:]
        self.dirty = True

    def new_gid(self):
        ids = [s.get("group_id") for s in self.shapes if isinstance(s.get("group_id"), int)]
        return max(ids + [0]) + 1

    def group_mask(self, gid):
        h, w = self.img.shape[:2]
        m = np.zeros((h, w), np.uint8)
        for s in self.shapes:
            if s.get("group_id") == gid and s["label"] == "plate" and len(s["points"]) >= 3:
                cv2.fillPoly(m, [_pts(s).round().astype(np.int32)], 1)
        for s in self.shapes:
            if s.get("group_id") == gid and s["label"] == "food" and len(s["points"]) >= 3:
                cv2.fillPoly(m, [_pts(s).round().astype(np.int32)], 0)
        return m

    def set_group_from_mask(self, gid, m):
        """筆刷畫完：用新的遮罩重建這組的盤子多邊形（手畫的菜保留）。"""
        h, w = m.shape
        manual = [s for s in self.shapes if s.get("group_id") == gid and s["label"] == "food"
                  and not str(s.get("description", "")).startswith(AUTO_HOLE)]
        manual_m = np.zeros((h, w), np.uint8)
        for s in manual:
            cv2.fillPoly(manual_m, [_pts(s).round().astype(np.int32)], 1)
        keep = [s for s in self.shapes if not (s.get("group_id") == gid and (
            s["label"] == "plate" or (s["label"] == "food" and str(s.get("description", "")).startswith(AUTO_HOLE))))]
        g = plate_geometry(m, self.cfg.get("food_hull_ratio", 0.93))
        if g is not None:
            for poly in g["outers"]:
                keep.append({"label": "plate", "points": poly.astype(float).tolist(), "group_id": gid,
                             "shape_type": "polygon", "flags": {"has_food": bool(g["has_food"] or manual)},
                             "description": "人工修改"})
            for hole in g["holes"]:
                hm = np.zeros((h, w), np.uint8)
                cv2.fillPoly(hm, [hole.astype(np.int32)], 1)
                if (hm & manual_m).sum() > 0.5 * max(1, hm.sum()):   # 已經有手畫的菜蓋住
                    continue
                keep.append({"label": "food", "points": hole.astype(float).tolist(), "group_id": gid,
                             "shape_type": "polygon", "flags": {}, "description": AUTO_HOLE + "（筆刷修改後）"})
        elif manual:
            keep = [s for s in keep if s not in manual]
        self.shapes = keep
        self.sel = next((k for k, s in enumerate(self.shapes) if s.get("group_id") == gid and s["label"] == "plate"), None)

    def delete_sel(self):
        if self.sel is None:
            self.msg = "先用左鍵點選要刪的形狀"
            return
        self.push()
        s = self.shapes.pop(self.sel)
        gid = s.get("group_id")
        if s["label"] == "plate" and gid is not None and not any(
                t.get("group_id") == gid and t["label"] == "plate" for t in self.shapes):
            self.shapes = [t for t in self.shapes if t.get("group_id") != gid]   # 盤子沒了，菜也一起刪
        self.sel = None

    def finish_draw(self):
        if len(self.draw_pts) < 3:
            self.msg = "至少要點 3 個點"
            return
        self.push()
        if self.draw_label == "plate":
            gid = self.new_gid()
            self.shapes.append({"label": "plate", "points": [list(map(float, p)) for p in self.draw_pts],
                                "group_id": gid, "shape_type": "polygon", "flags": {"has_food": False},
                                "description": "人工新增"})
        else:
            gid = self.food_gid
            self.shapes.append({"label": "food", "points": [list(map(float, p)) for p in self.draw_pts],
                                "group_id": gid, "shape_type": "polygon", "flags": {},
                                "description": "人工畫的菜"})
            for s in self.shapes:
                if s.get("group_id") == gid and s["label"] == "plate":
                    s.setdefault("flags", {})["has_food"] = True
        self.sel = len(self.shapes) - 1
        self.mode, self.draw_pts = "edit", []

    # ---------- 滑鼠 ----------
    def to_img(self, x, y):
        return x / self.scale, (y - TOP) / self.scale

    def nearest_vertex(self, si, ix, iy):
        p = _pts(self.shapes[si])
        dist = np.hypot(p[:, 0] - ix, p[:, 1] - iy)
        k = int(dist.argmin())
        return k, dist[k]

    def pick(self, ix, iy):
        hits = [(_area(s), k) for k, s in enumerate(self.shapes) if _inside(s, ix, iy)]
        return min(hits)[1] if hits else None

    def on_mouse(self, event, x, y, flags, _):
        ix, iy = self.to_img(x, y)
        self.mouse = (x, y)
        h, w = self.img.shape[:2]
        tol = 8 / self.scale
        inside_img = 0 <= ix < w and 0 <= iy < h

        if self.mode == "draw":
            if event == cv2.EVENT_LBUTTONDOWN and inside_img:
                self.draw_pts.append((ix, iy))
            elif event == cv2.EVENT_RBUTTONDOWN and self.draw_pts:
                self.draw_pts.pop()
            return

        if self.mode == "brush":
            if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) and inside_img:
                s = self.shapes[self.sel] if self.sel is not None else None
                if s is not None and s["label"] == "_check":
                    self.msg = "紅色 ? 框不能用筆刷，請先選一個盤子"
                    return
                self.push()
                if s is None:
                    gid = self.new_gid()
                elif s.get("group_id") is None:
                    gid = s["group_id"] = self.new_gid()
                else:
                    gid = s["group_id"]
                val = 1 if event == cv2.EVENT_LBUTTONDOWN else 0
                self.stroke = {"gid": gid, "mask": self.group_mask(gid), "val": val, "last": (ix, iy)}
                cv2.circle(self.stroke["mask"], (round(ix), round(iy)), self.brush, val, -1)
            elif event == cv2.EVENT_MOUSEMOVE and self.stroke:
                cv2.line(self.stroke["mask"], tuple(map(round, self.stroke["last"])), (round(ix), round(iy)),
                         self.stroke["val"], self.brush * 2)
                self.stroke["last"] = (ix, iy)
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) and self.stroke:
                self.set_group_from_mask(self.stroke["gid"], self.stroke["mask"])
                self.stroke = None
            return

        # 一般模式
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.sel is not None:
                k, dist = self.nearest_vertex(self.sel, ix, iy)
                if dist <= tol:
                    self.push()
                    self.drag = k
                    return
            self.sel = self.pick(ix, iy)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None and self.sel is not None:
            self.shapes[self.sel]["points"][self.drag] = [float(np.clip(ix, 0, w)), float(np.clip(iy, 0, h))]
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif event == cv2.EVENT_LBUTTONDBLCLK and self.sel is not None:
            s = self.shapes[self.sel]
            if s["shape_type"] != "polygon":
                return
            p = _pts(s)
            q = np.roll(p, -1, axis=0)
            d = q - p
            t = np.clip(((ix - p[:, 0]) * d[:, 0] + (iy - p[:, 1]) * d[:, 1]) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
            dist = np.hypot(p[:, 0] + t * d[:, 0] - ix, p[:, 1] + t * d[:, 1] - iy)
            k = int(dist.argmin())
            if dist[k] <= tol:
                self.push()
                s["points"].insert(k + 1, [float(ix), float(iy)])
        elif event == cv2.EVENT_RBUTTONDOWN and self.sel is not None:
            s = self.shapes[self.sel]
            k, dist = self.nearest_vertex(self.sel, ix, iy)
            if dist <= tol and s["shape_type"] == "polygon":
                if len(s["points"]) <= 3:
                    self.msg = "只剩 3 個點了，要刪整個形狀請按 Del 或 X"
                else:
                    self.push()
                    s["points"].pop(k)

    # ---------- 按鍵 ----------
    def on_key(self, k):
        """回傳 False 代表要離開。"""
        if 0 <= k < 256 and chr(k).isalpha():
            k = ord(chr(k).lower())
        if k == 27:                                   # Esc
            if self.mode in ("draw", "brush"):
                self.mode, self.draw_pts, self.stroke = "edit", [], None
            else:
                self.sel = None
        elif k in (13, 10) and self.mode == "draw":
            self.finish_draw()
        elif k == ord("q"):
            if self.dirty:
                self.save()
            return False
        elif k == ord(" "):
            if any(s["label"] == "_check" for s in self.shapes):
                self.msg = "還有紅色 ? 框：有漏掉的盤子就按 N 補畫；確認後按 C 刪掉 ? 框，再按空白鍵"
            else:
                self.save(reviewed=True, discard=False)
                self.stats["confirmed"] += 1
                self.go(self.i + 1)
        elif k == ord("k"):
            self.save(reviewed=True, discard=True)
            self.stats["discarded"] += 1
            self.go(self.i + 1)
        elif k in (ord("d"), KEY_RIGHT):
            self.go(self.i + 1)
        elif k in (ord("a"), KEY_LEFT):
            self.go(self.i - 1)
        elif k == ord("n"):
            self.mode, self.draw_pts, self.draw_label, self.sel = "draw", [], "plate", None
        elif k == ord("f"):
            s = self.shapes[self.sel] if self.sel is not None else None
            if s is None or s["label"] == "_check":
                self.msg = "先用左鍵點選菜所在的盤子，再按 F"
            else:
                if s.get("group_id") is None:
                    s["group_id"] = self.new_gid()
                self.food_gid = s["group_id"]
                self.mode, self.draw_pts, self.draw_label = "draw", [], "food"
        elif k == ord("b"):
            self.mode = "edit" if self.mode == "brush" else "brush"
            self.stroke = None
        elif k == ord("["):
            self.brush = max(2, int(self.brush / 1.3))
        elif k == ord("]"):
            self.brush = min(200, int(self.brush * 1.3) + 1)
        elif k in (KEY_DEL, ord("x"), 8):
            self.delete_sel()
        elif k == ord("c"):
            if any(s["label"] == "_check" for s in self.shapes):
                self.push()
                self.shapes = [s for s in self.shapes if s["label"] != "_check"]
                self.sel = None
        elif k == ord("z"):
            if self.undo_stack:
                self.shapes = self.undo_stack.pop()
                self.sel, self.drag = None, None
            else:
                self.msg = "沒有可以復原的步驟"
        elif k == 9:                                  # Tab
            if self.shapes:
                self.sel = 0 if self.sel is None else (self.sel + 1) % len(self.shapes)
        elif k in (ord("+"), ord("=")):
            self.scale = min(6.0, self.scale * 1.25)
        elif k in (ord("-"), ord("_")):
            self.scale = max(0.3, self.scale / 1.25)
        elif k == ord("h"):
            self.show_help = not self.show_help
        return True

    # ---------- 畫面 ----------
    def render(self):
        h, w = self.img.shape[:2]
        sc = self.scale
        W, H = int(round(w * sc)), int(round(h * sc))
        base = cv2.resize(self.img, (W, H), interpolation=cv2.INTER_LINEAR if sc > 1 else cv2.INTER_AREA)

        if self.stroke is not None:                    # 筆刷進行中：直接顯示遮罩
            m = cv2.resize(self.stroke["mask"], (W, H), interpolation=cv2.INTER_NEAREST) > 0
            tint = base.copy()
            tint[m] = (0.5 * tint[m] + 0.5 * np.array(GREEN)).astype(np.uint8)
            base = tint

        fill = base.copy()
        groups: dict = {}
        for k, s in enumerate(self.shapes):
            p = (_pts(s) * sc).round().astype(np.int32)
            if s["shape_type"] == "rectangle":
                cv2.rectangle(base, tuple(p[0]), tuple(p[1]), RED, 3 if k == self.sel else 2)
                cv2.putText(base, "?", (int(min(p[:, 0])) + 4, int(min(p[:, 1])) + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2)
                continue
            flagged = str(s.get("description", "")).startswith("⚠")
            col = YELLOW if s["label"] == "food" else (RED if flagged else GREEN)
            if k == self.sel:
                cv2.fillPoly(fill, [p], col)
            cv2.polylines(base, [p], True, col, 2 if k != self.sel else 3, cv2.LINE_AA)
            if s["label"] == "plate":
                groups.setdefault(s.get("group_id"), []).append(p)
        base = cv2.addWeighted(fill, 0.25, base, 0.75, 0)
        for gid, plist in groups.items():
            allp = np.concatenate(plist)
            (x0, y0), (x1, y1) = allp.min(0), allp.max(0)
            cv2.rectangle(base, (int(x0), int(y0)), (int(x1), int(y1)), BLUE, 1)
            if gid is not None:
                cv2.putText(base, f"#{gid}", (int(x0), max(14, int(y0) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 1)
        if self.sel is not None and self.mode == "edit":
            for q in (_pts(self.shapes[self.sel]) * sc).round().astype(np.int32):
                cv2.circle(base, tuple(q), 3, CYAN, -1)
        if self.mode == "draw" and self.draw_pts:
            p = (np.array(self.draw_pts) * sc).round().astype(np.int32)
            cv2.polylines(base, [np.vstack([p, [self.mouse[0], self.mouse[1] - TOP]])], False, CYAN, 2)
            for q in p:
                cv2.circle(base, tuple(q), 4, CYAN, -1)
        if self.mode == "brush":
            cv2.circle(base, (self.mouse[0], self.mouse[1] - TOP), max(1, int(self.brush * sc)), CYAN, 1)

        # 上方狀態列、下方說明
        cw = max(W, 1180)
        help_h = (len(HELP) * 22 + 10) if self.show_help else 26
        canvas = np.full((TOP + H + help_h, cw, 3), 40, np.uint8)
        canvas[TOP:TOP + H, :W] = base
        f = self.d.get("flags", {})
        state = "已丟棄" if f.get("discard") else ("已確認" if f.get("reviewed") else "待審")
        reasons = "、".join(REASON_TEXT.get(r, r) for r in self.d.get("meta", {}).get("reasons", [])) or "—"
        mode = {"edit": "一般", "draw": "畫盤子" if self.draw_label == "plate" else "畫菜",
                "brush": f"筆刷（大小 {self.brush}）"}[self.mode]
        put_text(canvas, f"[{self.i + 1}/{len(self.paths)}] {self.jp.parent.parent.name}/{self.jp.name}　"
                         f"狀態：{state}　模式：{mode}　{'（有未存修改）' if self.dirty else ''}", (8, 4), 16)
        line2 = self.msg or f"送審原因：{reasons}"
        if not self.msg and self.sel is not None and self.sel < len(self.shapes):
            s = self.shapes[self.sel]
            line2 = f"選取：{s['label']} #{s.get('group_id')}　{s.get('description', '')}"
        put_text(canvas, line2, (8, 27), 16, (0, 220, 255) if self.msg else (220, 220, 220))
        if self.show_help:
            put_text(canvas, HELP, (8, TOP + H + 6), 15, (230, 230, 230), line_gap=7)
        else:
            put_text(canvas, "H 顯示操作說明", (8, TOP + H + 4), 15, (200, 200, 200))
        return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--bucket", default="review", choices=["review", "confident", "empty"])
    ap.add_argument("--all", action="store_true", help="連已經審過的也一起看")
    ap.add_argument("--session", help="只看某一次錄影（資料夾名稱）")
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = collect(cfg, args.bucket, args.all or args.bucket != "review", args.session)
    if not paths:
        print("沒有需要審查的畫面 🎉" if args.bucket == "review" else "這個資料夾沒有畫面")
        return
    print(f"共 {len(paths)} 張。操作說明在視窗下方。")
    ed = Editor(cfg, paths)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, ed.on_mouse)
    while True:
        cv2.imshow(WIN, ed.render())
        k = cv2.waitKeyEx(15)
        if k != -1:
            ed.msg = ""                 # 每按一次鍵，清掉上一則提示
            if not ed.on_key(k):
                break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:   # 按了右上角 X
            if ed.dirty:
                ed.save()
            break
    cv2.destroyAllWindows()
    s = ed.stats
    print(f"確認 {s['confirmed']} 張、丟棄 {s['discarded']} 張、修改過 {s['edited']} 張")
    try:
        from review_report import build_report
        _, pending = build_report(cfg)
        print(f"還有 {pending} 張待審")
    except Exception as e:      # 報告只是附帶，失敗不影響存檔
        print(f"（審查報告更新失敗：{e}）")


if __name__ == "__main__":
    main()
