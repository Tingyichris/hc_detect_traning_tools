"""盤子標註主控台：把所有步驟放在同一個視窗（簡約風格）。

啟動：雙擊桌面的「盤子標註工具」，或 D:/AI_train/盤子標註工具.bat
各步驟實際上還是呼叫 pipeline/ 裡的程式（錄影、審查會另外開畫面視窗），
執行過程的文字在「紀錄」裡。
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent
CFG_PATH = PIPE / "config.yaml"
sys.path.insert(0, str(PIPE))

from common import load_config, read_json  # noqa: E402

PY = Path(sys.executable).with_name("python.exe")
PY = PY if PY.exists() else Path(sys.executable)
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# ---- 簡約配色：黑白灰＋一個強調色 ----
BG = "#FFFFFF"
FG = "#111111"
MUTED = "#8A8A8A"
LINE = "#EEEEEE"
HOVER = "#F5F5F5"
ACCENT = "#111111"        # 主要按鈕（黑底白字）
ALERT = "#D9480F"         # 待審張數
FAM = "Microsoft JhengHei UI"


# ---------------- 設定檔：只改值、保留註解 ----------------
def set_cfg_value(key: str, value: str):
    text = CFG_PATH.read_text(encoding="utf-8")
    pat = re.compile(rf"^(\s*{re.escape(key)}:\s*)([^#\n]*?)(\s*#.*)?$", re.M)
    if not pat.search(text):
        raise KeyError(key)
    text = pat.sub(lambda m: m.group(1) + value + (m.group(3) or ""), text, count=1)
    CFG_PATH.write_text(text, encoding="utf-8")


def count_pending(cfg) -> int:
    n = 0
    for jp in Path(cfg["sessions_dir"]).glob("*/review/*.json"):
        try:
            d = read_json(jp)
        except Exception:
            continue
        f = d.get("flags", {})
        has_check = any(s.get("label") == "_check" for s in d.get("shapes", []))
        if not (f.get("discard") or (f.get("reviewed") and not has_check)):
            n += 1
    return n


# ---------------- 扁平元件 ----------------
class Flat(tk.Label):
    """扁平按鈕。kind: primary（黑底）/ secondary（細框）/ link（純文字）"""

    def __init__(self, parent, text, command, kind="secondary", size=10):
        self.kind, self.command, self.enabled = kind, command, True
        if kind == "primary":
            self.c = dict(bg=ACCENT, fg="#FFFFFF", hover="#333333")
            kw = dict(padx=16, pady=6, font=(FAM, size, "bold"))
        elif kind == "secondary":
            self.c = dict(bg=BG, fg=FG, hover=HOVER)
            kw = dict(padx=12, pady=5, font=(FAM, size), highlightthickness=1, highlightbackground="#DDDDDD")
        else:
            self.c = dict(bg=BG, fg=MUTED, hover=BG)
            kw = dict(padx=4, pady=5, font=(FAM, size, "underline"))
        super().__init__(parent, text=text, bg=self.c["bg"], fg=self.c["fg"], cursor="hand2", **kw)
        self.bind("<Enter>", lambda e: self.enabled and self.configure(
            bg=self.c["hover"], fg=FG if kind == "link" else self.c["fg"]))
        self.bind("<Leave>", lambda e: self.configure(bg=self.c["bg"], fg=self.c["fg"] if self.enabled else "#BBBBBB"))
        self.bind("<Button-1>", lambda e: self.enabled and self.command())

    def set_enabled(self, on: bool):
        self.enabled = on
        if self.kind == "primary":
            self.configure(bg=ACCENT if on else "#CCCCCC")
        else:
            self.configure(fg=self.c["fg"] if on else "#BBBBBB")
        self.configure(cursor="hand2" if on else "arrow")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("盤子標註")
        self.configure(bg=BG)
        self.k = self.winfo_fpixels("1i") / 96.0
        self.geometry(f"{int(800 * self.k)}x{int(770 * self.k)}")
        self.minsize(int(680 * self.k), int(560 * self.k))

        self.proc: subprocess.Popen | None = None
        self.task_name = ""
        self.q: queue.Queue = queue.Queue()
        self.task_buttons: list[Flat] = []
        self.log_open = False
        self.queue_tasks: list = []          # 等著依序執行的工作
        self.new_videos: list[str] = []      # 這次錄影錄好的影片

        self._build_header()
        self._build_steps()
        self._build_footer()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self._drain)
        self.refresh()
        self.after(10000, self._auto_refresh)

    # ---------- 標題列 ----------
    def _build_header(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=28, pady=(22, 0))
        tk.Label(top, text="盤子標註", bg=BG, fg=FG, font=(FAM, 18, "bold")).pack(side="left")
        Flat(top, "設定", self.open_settings, kind="link").pack(side="right")
        Flat(top, "教學", lambda: self.open_path(ROOT / "docs" / "使用教學.html"), kind="link").pack(side="right")

        st = tk.Frame(self, bg=BG)
        st.pack(fill="x", padx=28, pady=(4, 14))
        self.v_status = tk.StringVar()
        tk.Label(st, textvariable=self.v_status, bg=BG, fg=MUTED, font=(FAM, 9)).pack(side="left")
        self.cam_btn = Flat(st, "", self.pick_camera, kind="link", size=9)
        self.cam_btn.pack(side="left")
        self.v_pending = tk.StringVar()
        self.pending_lbl = tk.Label(st, textvariable=self.v_pending, bg=BG, fg=ALERT, font=(FAM, 9, "bold"))
        self.pending_lbl.pack(side="right")
        tk.Frame(self, bg=LINE, height=1).pack(fill="x", padx=28)

    # ---------- 步驟列表 ----------
    def _row(self, parent, num, title, hint):
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=0)
        inner = tk.Frame(row, bg=BG)
        inner.pack(fill="x", pady=9)
        tk.Label(inner, text=num, bg=BG, fg="#C8C8C8", font=(FAM, 15), width=2, anchor="w").pack(side="left", anchor="n")
        txt = tk.Frame(inner, bg=BG)
        txt.pack(side="left", fill="x", expand=True, padx=(6, 12))
        tk.Label(txt, text=title, bg=BG, fg=FG, font=(FAM, 11, "bold"), anchor="w").pack(fill="x")
        tk.Label(txt, text=hint, bg=BG, fg=MUTED, font=(FAM, 9), anchor="w", justify="left",
                 wraplength=int(440 * self.k)).pack(fill="x")
        acts = tk.Frame(inner, bg=BG)
        acts.pack(side="right", anchor="n")
        links = tk.Frame(txt, bg=BG)
        links.pack(fill="x", anchor="w")
        tk.Frame(row, bg=LINE, height=1).pack(fill="x")
        return acts, links

    def _add(self, parent, text, cmd, kind="secondary", task=True, side="left"):
        b = Flat(parent, text, cmd, kind=kind)
        b.pack(side=side, padx=(0, 6) if side == "left" else (6, 0))
        if task:
            self.task_buttons.append(b)
        return b

    def _build_steps(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="x", padx=28)

        from upgrade_food import is_done
        self.upgraded = is_done(load_config(CFG_PATH))
        if not self.upgraded:
            a, l = self._row(body, "★", "升級：加入「菜」（只做一次）",
                             "把原本的 COCO 轉進來、從盤子推算出每盤上的菜、打開「菜」的開關。約 10 分鐘，中斷了可以再按一次接著做。")
            self._add(a, "開始升級", self.run_upgrade, kind="primary", side="right")
            self.upgrade_row = a.master.master

        a, l = self._row(body, "1", "輸送帶範圍", "已套用 plate_detect 的 ROI 與亮度／對比。鏡頭移動過才需要重畫。")
        self._add(a, "重畫", lambda: self.run("重畫 ROI", ["make_roi.py", "--source", self.cam]), side="right")
        self._add(a, "預覽", lambda: self.run("預覽處理後畫面", ["make_roi.py", "--show", "--source", self.cam]),
                  side="right")

        a, l = self._row(body, "2", "錄影", "只錄影不跑模型，畫面最順。R 開始/停止　[ ] 調曝光（拖影就按 [）　Q 結束")
        self._add(a, "開始錄影", lambda: self.run("錄影", ["record.py", "--source", self.cam]),
                  kind="primary", side="right")
        self._add(l, "邊錄邊標（舊方式）", lambda: self.run("邊錄邊標", ["live_capture.py", "--source", self.cam]),
                  kind="link")

        a, l = self._row(body, "3", "切圖標註", "影片每 0.33 秒挑最清楚的一格，模型自動標註並挑出要審查的")
        self._add(a, "選擇影片", self.pick_videos, side="right")
        self._add(l, "處理最新的影片", self.latest_video, kind="link")
        self._add(l, "影片資料夾", lambda: self.open_path(self.cfg["videos_dir"]), kind="link", task=False)
        import outliner
        c0 = load_config(CFG_PATH)
        if any(e["key"] == "sam2" for e in outliner.available(c0)):       # 有放 SAM 2 模型檔才出現
            self.v_outline = tk.StringVar(value="sam2" if c0.get("outline_model") == "sam2" else "mine")
            tk.Label(l, text="描邊：", bg=BG, fg=MUTED, font=(FAM, 9)).pack(side="left", padx=(8, 0))
            for val, name in (("mine", "我的權重（快）"), ("sam2", "SAM 2（細，慢）")):
                tk.Radiobutton(l, text=name, value=val, variable=self.v_outline, command=self.set_outline, bg=BG, fg=FG,
                               activebackground=BG, selectcolor=BG, font=(FAM, 9), bd=0, highlightthickness=0,
                               cursor="hand2").pack(side="left")

        a, l = self._row(body, "4", "審查標註", "在瀏覽器開啟標註工具：多邊形、智慧框選、筆刷、縮放。空白鍵確認、K 丟棄、? 看快捷鍵")
        self.btn_review = self._add(a, "開始審查", lambda: self.run("標註工具", ["label_server.py"]),
                                    kind="primary", side="right")
        self._add(l, "抽查高信心", lambda: self.run("標註工具（高信心）", ["label_server.py", "--bucket", "confident"]),
                  kind="link")
        self.review_links = l
        if self.upgraded:
            self._add_food_link()
        self._add(l, "審查報告", lambda: self.run("審查報告", ["review_report.py"]), kind="link")
        self._add(l, "舊版工具", lambda: self.run("審查標註（舊版）", ["review_tool.py"]), kind="link")

        a, l = self._row(body, "5", "建立資料集", "原始標註＋審好的資料 → dataset_vNNN.zip")
        self._add(a, "建立", lambda: self.run("建立資料集", ["build_dataset.py"]), side="right")
        self._add(l, "開啟資料夾", lambda: self.open_path(self.cfg["releases_dir"]), kind="link", task=False)
        self._add(l, "匯出某道菜", self.export_dish, kind="link")
        self._add(l, "匯入標記", self.import_labels, kind="link")

        a, l = self._row(body, "6", "訓練", "在 Colab 執行 notebook，best.pt 會自動存到 Google Drive，不用下載")
        self._add(l, "notebook 位置", lambda: self.open_path(ROOT), kind="link", task=False)
        self._add(l, "Google Drive", self.open_drive, kind="link", task=False)

        a, l = self._row(body, "7", "換版", "新模型在固定驗證集上比較好才換上，舊的自動備份")
        self._add(a, "換上最新模型", lambda: self.run("比較並換版", ["promote.py"]), side="right")
        self._add(l, "自己選檔案", self.run_promote, kind="link")
        self._add(l, "只評估", self.run_evaluate, kind="link")
        self._add(l, "模型資料夾", lambda: self.open_path(ROOT / "models"), kind="link", task=False)
        self._add(l, "錄影資料夾", lambda: self.open_path(self.cfg["sessions_dir"]), kind="link", task=False)

    def set_outline(self):
        v = self.v_outline.get()
        set_cfg_value("outline_model", v)
        self.cfg["outline_model"] = v
        self.log("切圖時改由 SAM 2 描邊（盤子還是由你的模型找）。每盤約 3 秒，影片長的話會跑很久。\n" if v == "sam2"
                 else "切圖時由你的權重描邊。\n")

    # ---------- 底部：狀態＋可收合的紀錄 ----------
    def _build_footer(self):
        self.footer = tk.Frame(self, bg=BG)
        self.footer.pack(fill="both", expand=True, padx=28, pady=(10, 18))
        bar = tk.Frame(self.footer, bg=BG)
        bar.pack(fill="x")
        self.dot = tk.Label(bar, text="●", bg=BG, fg="#CCCCCC", font=(FAM, 9))
        self.dot.pack(side="left")
        self.v_task = tk.StringVar(value="待命")
        tk.Label(bar, textvariable=self.v_task, bg=BG, fg=MUTED, font=(FAM, 9)).pack(side="left", padx=(4, 0))
        self.toggle = Flat(bar, "顯示紀錄", self.toggle_log, kind="link", size=9)
        self.toggle.pack(side="right")
        self.btn_stop = Flat(bar, "停止", self.stop, kind="link", size=9)
        self.btn_stop.pack(side="right", padx=(0, 8))
        self.btn_stop.set_enabled(False)

        self.logbox = tk.Frame(self.footer, bg=BG)
        self.txt = tk.Text(self.logbox, height=8, wrap="word", font=("Consolas", 9), bg="#FAFAFA", fg="#333333",
                           relief="flat", bd=0, padx=10, pady=8, highlightthickness=1, highlightbackground=LINE)
        sb = tk.Scrollbar(self.logbox, command=self.txt.yview, relief="flat", bd=0, width=10)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def toggle_log(self):
        self.log_open = not self.log_open
        if self.log_open:
            self.logbox.pack(fill="both", expand=True, pady=(8, 0))
            self.toggle.configure(text="隱藏紀錄")
        else:
            self.logbox.pack_forget()
            self.toggle.configure(text="顯示紀錄")

    def log(self, s: str):
        for ln in s.splitlines():
            if ln.startswith("VIDEO:"):
                self.new_videos.append(ln[6:].strip())
            if ln.startswith("EXPORT:"):
                self.export_out = ln[7:].strip()
            if ln.startswith("標註工具：http"):
                self.server_url = ln.split("：", 1)[1].strip()
        self.txt.insert("end", s)
        self.txt.see("end")
        last = s.strip().splitlines()[-1] if s.strip() else ""
        if last and self.proc and self.proc.poll() is None:
            self.v_task.set(f"{self.task_name}　{last[:70]}")

    # ---------- 設定視窗 ----------
    def open_settings(self):
        w = tk.Toplevel(self, bg=BG)
        w.title("設定")
        w.transient(self)
        w.resizable(False, False)
        f = tk.Frame(w, bg=BG)
        f.pack(padx=28, pady=22)
        tk.Label(f, text="設定", bg=BG, fg=FG, font=(FAM, 14, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 12))
        c = self.cfg
        pre = c.get("preprocess") or {}
        fields = [
            ("brightness", "亮度", pre.get("brightness", 0), "plate_detect 的 CLEAN_CONTRAST_BRIGHTNESS"),
            ("contrast", "對比", pre.get("contrast", 0), "plate_detect 的 CLEAN_CONTRAST_CONTRAST"),
            ("sample_every", "切圖間隔（秒）", c.get("sample_every", 0.33), "影片每幾秒挑最清楚的一格"),
            ("camera_exposure", "曝光", c.get("camera_exposure", "auto"), "auto＝自動；-6、-7…越小越不糊但越暗（錄影時按 [ ] 也會存）"),
            ("conf_high", "送審信心門檻", c.get("conf_high"), "低於這個值就送審（0～1）"),
            ("notify_every", "通知頻率", c.get("notify_every"), "每幾張待審通知一次，0＝只在結束時"),
            ("drive_dir", "Google Drive 資料夾", c.get("drive_dir") or "", "資料集會自動複製到這裡"),
            ("dish_conf_thr", "品項門檻（預設）", c.get("dish_conf_thr", 0.8), "命名夠多後程式自動算；這是資料少時用的（0～1）"),
            ("dish_min_sharpness", "品項清晰度門檻", c.get("dish_min_sharpness", 30), "菜比這個糊就不給品項訓練（YOLO 照用）；0＝全部都用"),
            ("dish_min_images", "品項最少張數", c.get("dish_min_images", 30), "每道菜至少幾張才訓練品項模型"),
        ]
        vs = {}
        r = 1
        for key, label, val, hint in fields:
            tk.Label(f, text=label, bg=BG, fg=FG, font=(FAM, 10)).grid(row=r, column=0, sticky="w", pady=(6, 0))
            v = tk.StringVar(value=str(val))
            e = tk.Entry(f, textvariable=v, width=34 if key == "drive_dir" else 10, relief="flat", bg="#F5F5F5",
                         fg=FG, font=(FAM, 10), highlightthickness=1, highlightbackground="#E5E5E5",
                         highlightcolor="#999999", insertbackground=FG)
            e.grid(row=r, column=1, sticky="w", padx=(16, 0), pady=(6, 0), ipady=3)
            if key == "drive_dir":
                Flat(f, "選擇", lambda v_=v: v_.set((filedialog.askdirectory(parent=w) or v_.get()).replace("\\", "/")),
                     kind="link", size=9).grid(row=r, column=2, padx=(6, 0), pady=(6, 0))
            tk.Label(f, text=hint, bg=BG, fg=MUTED, font=(FAM, 8)).grid(row=r + 1, column=1, columnspan=2, sticky="w",
                                                                        padx=(16, 0))
            vs[key] = v
            r += 2
        inc = tk.BooleanVar(value=bool(c.get("include_confident")))
        tk.Checkbutton(f, text="高信心的自動標註直接加入訓練", variable=inc, bg=BG, fg=FG, activebackground=BG,
                       selectcolor=BG, font=(FAM, 10), bd=0, highlightthickness=0).grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(12, 0))
        rf = tk.BooleanVar(value=c.get("refine", "auto") != "off")
        tk.Checkbutton(f, text="盤子精修（遮罩像方框時用顏色修成盤面）", variable=rf, bg=BG, fg=FG,
                       activebackground=BG, selectcolor=BG, font=(FAM, 10), bd=0, highlightthickness=0).grid(
            row=r + 1, column=0, columnspan=3, sticky="w", pady=(4, 0))
        btns = tk.Frame(f, bg=BG)
        btns.grid(row=r + 2, column=0, columnspan=3, sticky="w", pady=(18, 0))

        def save():
            try:
                b, ct = float(vs["brightness"].get()), float(vs["contrast"].get())
                ch, ne = float(vs["conf_high"].get()), int(vs["notify_every"].get())
                se = float(vs["sample_every"].get())
                dt, dsh, dmi = float(vs["dish_conf_thr"].get()), float(vs["dish_min_sharpness"].get()), int(vs["dish_min_images"].get())
                if not (0 < dt < 1) or dsh < 0 or dmi < 1:
                    raise ValueError
                ex = vs["camera_exposure"].get().strip().lower()
                if ex != "auto":
                    ex = str(float(ex))
                if not (0 < ch < 1) or not (-255 <= b <= 255) or not (-255 < ct < 259) or ne < 0 or not (0 < se <= 10):
                    raise ValueError
            except ValueError:
                messagebox.showerror("設定", "格式不對：亮度 -255～255、對比 -255～258、信心 0～1、通知 ≥ 0、"
                                             "切圖間隔 0～10 秒、曝光填 auto 或數字、品項門檻 0～1、品項張數至少 1", parent=w)
                return
            fmt = lambda x: str(int(x)) if float(x).is_integer() else str(x)  # noqa: E731
            set_cfg_value("brightness", fmt(b))
            set_cfg_value("contrast", fmt(ct))
            set_cfg_value("conf_high", f"{ch:.2f}")
            set_cfg_value("notify_every", str(ne))
            set_cfg_value("sample_every", f"{se:g}")
            set_cfg_value("camera_exposure", ex)
            set_cfg_value("include_confident", "true" if inc.get() else "false")
            set_cfg_value("dish_conf_thr", f"{dt:g}")
            set_cfg_value("dish_min_sharpness", f"{dsh:g}")
            set_cfg_value("dish_min_images", str(dmi))
            set_cfg_value("refine", "auto" if rf.get() else "off")
            set_cfg_value("drive_dir", '"' + vs["drive_dir"].get().strip().replace("\\", "/") + '"')
            self.log("設定已儲存。\n")
            self.refresh()
            w.destroy()

        Flat(btns, "儲存", save, kind="primary").pack(side="left")
        Flat(btns, "取消", w.destroy).pack(side="left", padx=(8, 0))
        Flat(btns, "完整設定檔", lambda: self.open_path(CFG_PATH), kind="link", size=9).pack(side="left", padx=(12, 0))
        w.grab_set()

    # ---------- 執行子程式 ----------
    @property
    def cam(self):
        return str(self.cfg.get("camera", 1))

    def run(self, name, args):
        if (self.proc and self.proc.poll() is None and self.task_name.startswith("標註工具")
                and name.startswith("標註工具") and getattr(self, "server_url", None)):
            import webbrowser
            webbrowser.open(self._tool_url(args))     # 標註工具已經開著：直接再打開網頁
            return
        if self.proc and self.proc.poll() is None:
            if self.task_name.startswith("標註工具") and not name.startswith("標註工具"):
                if messagebox.askyesno("關閉標註工具", f"標註工具還開著（標註都已自動存檔）。\n要關掉標註工具，開始「{name}」嗎？"):
                    self._close_label_tool(lambda: self.run(name, args))
                return
            messagebox.showinfo("請稍候", f"「{self.task_name}」還在執行中，結束後再開始下一個。")
            return
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.txt.insert("end", f"\n— {datetime.now():%H:%M:%S} {name} —\n")
        try:
            self.proc = subprocess.Popen([str(PY), "-u", *args], cwd=PIPE, env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        except OSError as e:
            self.log(f"無法啟動：{e}\n")
            return
        self.task_name = name
        self.v_task.set(f"{name}　執行中")
        self.dot.configure(fg="#2F9E44")
        self.btn_stop.set_enabled(True)
        if not name.startswith("標註工具"):
            for b in self.task_buttons:
                b.set_enabled(False)
        if name.startswith("標註工具"):
            self.btn_review.set_enabled(True)         # 分頁不小心關掉時，可以再按一次打開
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _close_label_tool(self, then):
        """請標註工具自己關（會先等最後一筆存檔），關好再接著做 then。"""
        import urllib.request
        url = getattr(self, "server_url", "")
        try:
            base = self._server_base() or url.split("/?")[0]
            urllib.request.urlopen(urllib.request.Request(base + "/api/shutdown", data=b"{}", method="POST"), timeout=3)
        except Exception:
            self.proc.terminate()
        proc, t0 = self.proc, time.time()
        self._pending_then = then

        def wait():
            if proc.poll() is None and time.time() - t0 < 15:
                return self.after(200, wait)
            if proc.poll() is None:
                proc.terminate()
                return self.after(500, wait)
        wait()

    def _reader(self, proc):
        buf = b""
        while True:
            ch = proc.stdout.read1(4096)
            if not ch:
                break
            buf += ch
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for line in parts:
                if line.strip():
                    self.q.put(("line", line.decode("utf-8", "replace") + "\n"))
        if buf.strip():
            self.q.put(("line", buf.decode("utf-8", "replace") + "\n"))
        self.q.put(("done", proc.wait()))

    def _drain(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "line":
                    self.log(val)
                else:
                    ok = val == 0
                    self.txt.insert("end", f"— {self.task_name} 結束{'' if ok else f'（代碼 {val}）'} —\n")
                    self.txt.see("end")
                    self.v_task.set(f"{self.task_name} 完成" if ok else f"{self.task_name} 有錯誤，請看紀錄")
                    self.dot.configure(fg="#CCCCCC" if ok else ALERT)
                    if not ok and not self.log_open:
                        self.toggle_log()
                    self.btn_stop.set_enabled(False)
                    for b in self.task_buttons:
                        b.set_enabled(True)
                    self.refresh()
                    self._after_task(ok)
        except queue.Empty:
            pass
        self.after(100, self._drain)

    def _add_food_link(self):
        self._add(self.review_links, "品項（替菜取名字）",
                  lambda: self.run("標註工具（品項）", ["label_server.py", "--page", "dish"]), kind="link")
        self._add(self.review_links, "檢查推算的菜",
                  lambda: self.run("標註工具（檢查菜）", ["label_server.py", "--bucket", "food"]), kind="link")

    def _server_base(self) -> str:
        from urllib.parse import urlparse
        u = urlparse(getattr(self, "server_url", "") or "")
        return f"{u.scheme}://{u.netloc}" if u.netloc else ""

    def _tool_url(self, args) -> str:
        """標註工具已經開著時，要打開的網址（品項頁、某個資料夾）。"""
        base = self._server_base()
        if "--page" in args and args[args.index("--page") + 1] == "dish":
            return base + "/dish"
        if "--bucket" in args:
            return base + "/?bucket=" + args[args.index("--bucket") + 1]
        return base + "/?bucket=review"

    def run_upgrade(self):
        if messagebox.askyesno("升級：加入菜",
                               "會做這些事（開始前會先備份所有標註檔）：\n"
                               "1. 把原本的 COCO 轉成一個「coco」錄影場次，保留 train／val／test\n"
                               "2. 從挖掉菜的盤子，推算出每盤上的菜\n"
                               "3. 打開「菜」的開關（之後建立的資料集會有 盤子＋菜 兩類）\n\n"
                               "大約 10 分鐘。要開始嗎？"):
            self.run("升級：加入菜", ["upgrade_food.py"])

    def _after_task(self, ok):
        if ok and self.task_name == "建立資料集":
            self.show_dataset_summary()
        if ok and self.task_name == "匯出某道菜" and getattr(self, "export_out", None):
            self.open_path(self.export_out)
        if ok and self.task_name in ("匯入標記（檢查）", "匯入標記"):
            try:
                text = self.import_out.read_text(encoding="utf-8")
                self.import_out.unlink()
            except OSError:
                return
            if self.task_name == "匯入標記":
                messagebox.showinfo("匯入完成", text)
            else:
                self.after(100, lambda: self.import_confirm(json.loads(text)))
            return
        if ok and self.task_name == "升級：加入菜":
            from upgrade_food import is_done, state_path
            cfg = load_config(CFG_PATH)
            if is_done(cfg) and not self.upgraded:
                self.upgraded = True
                getattr(self, "upgrade_row", None) and self.upgrade_row.destroy()
                self._add_food_link()
                st = read_json(state_path(cfg))
                n = st.get("suspect", 0) + st.get("suspect_missing", 0)
                if messagebox.askyesno("升級完成",
                                       f"推算出 {st.get('food', 0)} 塊菜，其中要你看一下的有 {n} 塊"
                                       "（可疑的，加上 val／test 評分用的）。\n\n"
                                       "對的按空白鍵，錯的修改或刪掉；可以分幾次做，沒做完也不擋訓練。\n"
                                       "之後從「審查標註 → 檢查推算的菜」繼續。\n\n要現在開始檢查嗎？"):
                    self.after(300, lambda: self.run("標註工具（檢查菜）", ["label_server.py", "--bucket", "food"]))
                return
        then, self._pending_then = getattr(self, "_pending_then", None), None
        if then:
            return self.after(300, then)
        if self.task_name == "錄影" and self.new_videos:
            vids, self.new_videos = self.new_videos, []
            if messagebox.askyesno("切圖標註", f"錄好 {len(vids)} 段影片。\n要現在每 {self.every} 秒切圖並自動標註嗎？"):
                self.extract(vids)
            return
        if self.queue_tasks and ok:
            name, args = self.queue_tasks.pop(0)
            self.run(name, args)
        elif self.queue_tasks:
            self.queue_tasks.clear()

    def show_dataset_summary(self):
        """建好資料集後，跳出這一版總共幾張、新加了幾張。"""
        import zipfile
        rels = sorted(Path(self.cfg["releases_dir"]).glob("dataset_v*.zip"), key=lambda p: p.stat().st_mtime)
        try:
            txt = zipfile.ZipFile(rels[-1]).read("資料集說明.txt").decode("utf-8")
        except Exception:
            return
        messagebox.showinfo("資料集建立完成", txt + "\n\n所有版本的紀錄：data\\releases\\資料集紀錄.txt")

    @property
    def every(self):
        return self.cfg.get("sample_every", 0.33)

    def extract(self, videos):
        tasks = [(f"切圖標註 {Path(v).name}（{k + 1}/{len(videos)}）",
                  ["live_capture.py", "--source", str(v), "--every", str(self.every), "--no-show"])
                 for k, v in enumerate(videos)]
        self.queue_tasks = tasks[1:]
        self.run(*tasks[0])

    def pick_videos(self):
        fs = filedialog.askopenfilenames(title="選擇影片（可多選）", initialdir=self.cfg["videos_dir"],
                                         filetypes=[("影片", "*.mp4 *.avi *.mov *.mkv"), ("全部", "*.*")])
        if fs:
            self.extract(list(fs))

    def latest_video(self):
        vids = sorted(Path(self.cfg["videos_dir"]).glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if not vids:
            messagebox.showinfo("切圖標註", "影片資料夾裡還沒有影片，先按「開始錄影」。")
            return
        v = vids[-1]
        done = (Path(self.cfg["sessions_dir"]) / v.stem).exists()
        if done and not messagebox.askyesno("切圖標註", f"{v.name} 已經切過了，要再切一次嗎？"):
            return
        self.extract([v])

    def stop(self):
        if not (self.proc and self.proc.poll() is None):
            return
        extra = "\n\n錄影建議在錄影畫面按 Q 結束，才會產生審查報告。" if self.task_name == "錄影" else ""
        if messagebox.askyesno("停止", f"確定要停止「{self.task_name}」？{extra}"):
            self.queue_tasks.clear()
            self.proc.terminate()

    # ---------- 各按鈕 ----------
    def import_labels(self):
        """選資料夾 → 先檢查（不寫入）→ 給使用者看結果 → 確認後才匯入。"""
        d = filedialog.askdirectory(title="選擇要匯入的資料夾（zip 請先解壓縮）")
        if d:
            self.import_dir = d
            self._run_import("匯入標記（檢查）", ["scan", d])

    def _run_import(self, name, args):
        import tempfile
        self.import_out = Path(tempfile.gettempdir()) / f"plate_import_{os.getpid()}.txt"
        self.import_out.unlink(missing_ok=True)
        self.run(name, ["import_labels.py", *args, "--out", str(self.import_out)])

    def import_confirm(self, r):
        back = r["kind"] == "back"
        if back and not (r["change"] or r["conflict"]):
            messagebox.showinfo("匯入標記", f"檢查了 {r['total']} 張，標記都沒有改過，不用匯入。"
                                + (f"\n有 {len(r['problem'])} 張有問題：\n" + "\n".join(r["problem"][:8]) if r["problem"] else ""))
            return
        notes = "、".join(f"{k} {n}" for k, n in r.get("notes", {}).items())
        if not back and not r["classes"]:
            messagebox.showinfo("匯入標記", "這個資料夾裡沒有找到可以用的標記。\n支援 LabelMe、COCO、YOLO 分割格式；"
                                "zip 請先解壓縮。" + (f"\n\n{notes}" if notes else ""))
            return
        w = tk.Toplevel(self, bg=BG)
        w.title("匯入標記")
        w.transient(self)
        w.resizable(False, False)
        f = tk.Frame(w, bg=BG)
        f.pack(padx=28, pady=22)

        def text(t, fg=FG, size=10, bold=False, pady=(0, 6)):
            tk.Label(f, text=t, bg=BG, fg=fg, justify="left", wraplength=int(460 * self.k),
                     font=(FAM, size, "bold") if bold else (FAM, size)).pack(anchor="w", pady=pady)

        chk = tk.BooleanVar(value=False)

        def check(t):
            tk.Checkbutton(f, text=t, variable=chk, bg=BG, fg=FG, activebackground=BG, selectcolor=BG, justify="left",
                           font=(FAM, 10), bd=0, highlightthickness=0).pack(anchor="w", pady=(6, 0))

        picks = {}
        if back:
            text("把改過的標記放回原本的標註", size=12, bold=True)
            text(f"有改過、可以更新：{len(r['change'])} 張\n沒有改過：{r['same']} 張")
            text("只會更新匯出的那幾盤，更新前會自動備份。", fg=MUTED, size=9)
            if r["conflict"]:
                text(f"匯出後，有 {len(r['conflict'])} 張在標註工具也改過：", fg=ALERT, pady=(8, 2))
                text("\n".join(r["conflict"][:6]) + ("\n…" if len(r["conflict"]) > 6 else ""), fg=MUTED, size=8)
                check("這幾張也用匯入的蓋掉（不勾＝保留標註工具裡的）")
            if r["problem"]:
                text(f"有問題、會略過：{len(r['problem'])} 張", fg=ALERT, pady=(8, 2))
                text("\n".join(r["problem"][:6]) + ("\n…" if len(r["problem"]) > 6 else ""), fg=MUTED, size=8)
            if r.get("extra"):
                text(f"另外有 {r['extra']} 個標記檔不是匯出的，不會匯入。要加新圖請放到另一個資料夾。", fg=MUTED, size=9)
        else:
            text("加入新的圖和標記", size=12, bold=True)
            text(f"找到 {r['images']} 張圖（{'、'.join(r['formats'])}）。請確認每個類別是什麼：")
            grid = tk.Frame(f, bg=BG)
            grid.pack(anchor="w", pady=(2, 6))
            opts = {"盤子": "plate", "菜（還沒取名）": "food", "不要匯入": "skip"}
            opts.update({f"菜名：{n}": f"dish:{n}" for n in r["menu"]})
            for i, c in enumerate(r["classes"]):
                o = dict(opts)
                o.setdefault(f"菜名：{c['name']}", f"dish:{c['name']}")      # 菜單沒有的：加進菜單
                v = tk.StringVar(value=next(k for k, x in o.items() if x == c["guess"]))
                tk.Label(grid, text=f"{c['name']}（{c['count']} 個）", bg=BG, fg=FG, font=(FAM, 10)).grid(
                    row=i, column=0, sticky="w", pady=2)
                m = tk.OptionMenu(grid, v, *o)
                m.configure(bg="#F5F5F5", fg=FG, relief="flat", bd=0, highlightthickness=0, font=(FAM, 10), width=20)
                m.grid(row=i, column=1, sticky="w", padx=(16, 0), pady=2)
                picks[c["name"]] = (v, o)
            text("「菜名」是指框的是菜本身，不是整個盤子。菜單沒有的菜名會自動加進去。", fg=MUTED, size=9)
            if notes:
                text("會略過：" + notes, fg=ALERT, size=9)
            check("這些標記已經人工確認過，不用再審查")

        def go():
            if back:
                if not r["change"] and not chk.get():
                    messagebox.showinfo("匯入標記", "沒有要更新的。要蓋掉衝突的那幾張，請先勾選。", parent=w)
                    return
                args = ["apply", self.import_dir] + (["--overwrite"] if chk.get() else [])
            else:
                mp = {k: o[v.get()] for k, (v, o) in picks.items()}
                if all(x == "skip" for x in mp.values()):
                    messagebox.showinfo("匯入標記", "每個類別都是「不要匯入」，請至少選一個。", parent=w)
                    return
                args = ["apply", self.import_dir, "--map", json.dumps(mp, ensure_ascii=False)] + (
                    ["--reviewed"] if chk.get() else [])
            w.destroy()
            self._run_import("匯入標記", args)

        b = tk.Frame(f, bg=BG)
        b.pack(anchor="w", pady=(16, 0))
        Flat(b, "匯入", go, kind="primary").pack(side="left")
        Flat(b, "取消", w.destroy).pack(side="left", padx=(8, 0))
        w.grab_set()

    def export_dish(self):
        """選菜名 → 把有這道菜的圖和標記複製到新資料夾。"""
        from collections import Counter
        from dish import dish_dir, load_menu
        dishes = sorted(load_menu(self.cfg)["dishes"], key=lambda d: d["name"])
        if not dishes:
            messagebox.showinfo("匯出某道菜", "還沒有菜單。先到「品項（替菜取名字）」取名。")
            return
        try:
            n = Counter(e.get("dish") for e in read_json(dish_dir(self.cfg) / "index.json") if not e.get("discard"))
        except Exception:
            n = Counter()
        w = tk.Toplevel(self, bg=BG)
        w.title("匯出某道菜")
        w.transient(self)
        w.resizable(False, False)
        f = tk.Frame(w, bg=BG)
        f.pack(padx=28, pady=22)
        tk.Label(f, text="要匯出哪道菜？（可以選好幾道）", bg=BG, fg=FG, font=(FAM, 12, "bold")).pack(anchor="w")
        tk.Label(f, text="會匯出這道菜的全部圖片，原本的檔案不會動。只要其中幾張請按「自己挑圖」", bg=BG, fg=MUTED, font=(FAM, 9)).pack(
            anchor="w", pady=(2, 10))
        lf = tk.Frame(f, bg=BG)
        lf.pack(fill="x")
        lb = tk.Listbox(lf, selectmode="multiple", height=min(14, len(dishes)), width=36, font=(FAM, 10), bg="#FAFAFA",
                        fg=FG, relief="flat", bd=0, highlightthickness=1, highlightbackground=LINE,
                        selectbackground=ACCENT, selectforeground=BG, activestyle="none", exportselection=False)
        for d in dishes:
            lb.insert("end", f" {d['name']}" + (f"　約 {n[d['id']]} 盤" if n else ""))
        lb.pack(side="left", fill="both", expand=True)
        if len(dishes) > 14:
            sb = tk.Scrollbar(lf, command=lb.yview)
            lb.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
        ka = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="同一張圖上，別道菜的標記也留著", variable=ka, bg=BG, fg=FG, activebackground=BG,
                       selectcolor=BG, font=(FAM, 10), bd=0, highlightthickness=0).pack(anchor="w", pady=(10, 0))

        def go():
            ids = [dishes[i]["id"] for i in lb.curselection()]
            if not ids:
                messagebox.showinfo("匯出某道菜", "請先點選至少一道菜。", parent=w)
                return
            args = ["export_dish.py", "--dish", *ids] + (["--keep-all"] if ka.get() else [])
            w.destroy()
            self.export_out = None
            self.run("匯出某道菜", args)

        b = tk.Frame(f, bg=BG)
        b.pack(anchor="w", pady=(16, 0))
        Flat(b, "匯出", go, kind="primary").pack(side="left")
        Flat(b, "取消", w.destroy).pack(side="left", padx=(8, 0))
        def pick_images():
            w.destroy()
            self.run("標註工具（品項）", ["label_server.py", "--page", "dish"])

        Flat(b, "自己挑圖…", pick_images).pack(side="left", padx=(8, 0))
        Flat(b, "以前匯出的", lambda: self.open_path(Path(self.cfg["releases_dir"]).parent / "exports"), kind="link",
             size=9).pack(side="left", padx=(12, 0))
        w.grab_set()

    def pick_camera(self):
        m = tk.Menu(self, tearoff=0, bg=BG, fg=FG, activebackground=HOVER, activeforeground=FG, bd=0, font=(FAM, 10))
        for i in range(4):
            m.add_command(label=f"{i} 號鏡頭", command=lambda i_=i: self.set_camera(i_))
        m.tk_popup(self.cam_btn.winfo_rootx(), self.cam_btn.winfo_rooty() + self.cam_btn.winfo_height())

    def set_camera(self, i):
        set_cfg_value("camera", str(i))
        self.txt.insert("end", f"預設鏡頭改成 {i} 號。\n")
        self.refresh()

    def run_promote(self):
        f = filedialog.askopenfilename(title="選擇新的 best.pt", filetypes=[("模型", "*.pt")])
        if f:
            self.run("比較並換版", ["promote.py", f])

    def run_evaluate(self):
        fs = filedialog.askopenfilenames(title="選擇要評估的模型（可多選）", filetypes=[("模型", "*.pt")])
        if fs:
            self.run("評估", ["evaluate.py", *fs])

    def open_drive(self):
        d = self.cfg.get("drive_dir")
        if not d:
            messagebox.showinfo("Google Drive", "還沒設定 Google Drive 資料夾，請到右上角「設定」填寫。")
            return
        self.open_path(d)

    def open_path(self, p):
        p = Path(p)
        if not p.exists():
            if p.suffix:
                messagebox.showinfo("找不到", f"找不到：{p}")
                return
            p.mkdir(parents=True, exist_ok=True)
        os.startfile(str(p))

    # ---------- 狀態 ----------
    def _set_pending(self, n):
        try:
            from dish import pending_count
            dn = pending_count(self.cfg) if getattr(self, "upgraded", False) else None
        except Exception:
            dn = None
        self.v_pending.set((f"{n} 張待審" if n else "沒有待審") + (f"　·　品項待確認 {dn} 張" if dn else ""))
        self.pending_lbl.configure(fg=ALERT if (n or dn) else MUTED)
        self.btn_review.configure(text=f"開始審查　{n}" if n else "開始審查")

    def refresh(self):
        try:
            self.cfg = load_config()
        except Exception as e:
            messagebox.showerror("設定檔錯誤", f"讀不到 config.yaml：{e}")
            return
        c = self.cfg
        m = Path(c["model"])
        model = f"{m.name}（{datetime.fromtimestamp(m.stat().st_mtime):%m/%d}）" if m.exists() else "找不到模型"
        rels = sorted(Path(c["releases_dir"]).glob("dataset_v*.zip"))
        data = rels[-1].stem.replace("dataset_", "") if rels else "無"
        roi = "ROI 已設定" if c.get("roi_file") and Path(c["roi_file"]).exists() else "ROI 未設定"
        self.v_status.set(f"模型 {model}　·　資料集 {data}　·　{roi}　·　")
        self.cam_btn.configure(text=f"{self.cam} 號鏡頭")
        self._set_pending(count_pending(c))

    def _auto_refresh(self):
        if not (self.proc and self.proc.poll() is None):
            try:
                self._set_pending(count_pending(self.cfg))
            except Exception:
                pass
        self.after(10000, self._auto_refresh)

    def on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("離開", f"「{self.task_name}」還在執行，要一起停止並離開嗎？"):
                return
            self.proc.terminate()
        self.destroy()


def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)   # 高解析度螢幕字不會糊
        except Exception:
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
