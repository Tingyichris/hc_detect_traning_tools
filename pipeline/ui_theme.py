"""主控台的外觀：顏色、按鈕、卡片、勾選框、提示視窗。

網頁（標註、品項、審查報告）的外觀在 web/theme.css。改顏色時兩邊要一起改。
"""
from __future__ import annotations

import tkinter as tk
from functools import lru_cache
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageTk

BG = "#F3F5F8"            # 視窗底色
CARD = "#FFFFFF"
FG = "#1F2937"            # 主要文字
MUTED = "#667085"
FAINT = "#B4BCC8"         # 不能按
LINE = "#E1E6EC"
HOVER = "#EAF0F8"
FIELD = "#F8FAFC"         # 輸入框
ACCENT = "#2B5FB8"        # 主要按鈕
ACCENT_HOVER = "#234E98"
ALERT = "#C2410C"
OK = "#2F8F5B"
FAM = "Microsoft JhengHei UI"


def scale(w) -> float:
    return w.winfo_fpixels("1i") / 96.0


@lru_cache(maxsize=400)
def _round(w, h, r, fill, outline, bg, lw):
    s = 4
    im = Image.new("RGB", (w * s, h * s), bg)
    ImageDraw.Draw(im).rounded_rectangle((0, 0, w * s - 1, h * s - 1), r * s, fill=fill, outline=outline,
                                         width=lw * s if outline else 0)
    return ImageTk.PhotoImage(im.resize((w, h), Image.LANCZOS))


@lru_cache(maxsize=40)
def _tick(px, on, bg):
    s = 4
    n = px * s
    im = Image.new("RGB", (n + 6 * s, n), bg)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, n - 1, n - 1), n * 0.22, fill=ACCENT if on else FIELD, outline=ACCENT if on else FAINT,
                        width=int(1.5 * s))
    if on:
        d.line([(n * .26, n * .52), (n * .44, n * .70), (n * .75, n * .33)], fill="#FFFFFF", width=int(n * .13),
               joint="curve")
    return ImageTk.PhotoImage(im.resize((px + 6, px), Image.LANCZOS))


@lru_cache(maxsize=4)
def _arrow(px):
    s = 4
    im = Image.new("RGB", (px * 2 * s, px * s), FIELD)
    ImageDraw.Draw(im).line([(px * .5 * s, px * .3 * s), (px * s, px * .75 * s), (px * 1.5 * s, px * .3 * s)], fill=MUTED,
                            width=int(1.6 * s), joint="curve")
    return ImageTk.PhotoImage(im.resize((px * 2, px), Image.LANCZOS))


def option_menu(parent, var, options, width=20):
    """下拉選單"""
    k = scale(parent)
    m = tk.OptionMenu(parent, var, *options)
    m.configure(bg=FIELD, fg=FG, activebackground=HOVER, activeforeground=FG, relief="flat", bd=0, font=(FAM, 10),
                width=int(width * 10 * k), anchor="w", padx=10, pady=5, indicatoron=False, compound="right",
                image=_arrow(int(9 * k)), highlightthickness=1, highlightbackground=LINE, cursor="hand2")
    m["menu"].configure(bg=CARD, fg=FG, activebackground=HOVER, activeforeground=FG, bd=0, font=(FAM, 10))
    return m


class Flat(tk.Label):
    """圓角按鈕。kind: primary（藍底）/ secondary（白底細框）/ link（文字，滑過才有底色）/ chip（可選的小標籤）"""

    def __init__(self, parent, text, command, kind="secondary", size=10):
        self.kind, self.command, self.enabled, self.on, self.over = kind, command, True, False, False
        self.pbg, self.label, k = parent["bg"], text, scale(parent)
        self.f = tkfont.Font(root=parent, family=FAM, size=size, weight="bold" if kind == "primary" else "normal")
        self.px, self.py = {"primary": (17, 7), "secondary": (14, 7), "link": (7, 4), "chip": (10, 4)}[kind]
        self.px, self.py = int(self.px * k), int(self.py * k)
        super().__init__(parent, bg=self.pbg, bd=0, padx=0, pady=0, highlightthickness=0, compound="center",
                         font=self.f, cursor="hand2")
        self._draw()
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))
        self.bind("<Button-1>", lambda e: self.enabled and self.command())

    def _hover(self, on):
        self.over = on
        self._draw()

    def _draw(self):
        over = self.over and self.enabled
        if self.kind == "primary":
            fill, edge, fg = (ACCENT_HOVER if over else ACCENT) if self.enabled else "#B9C6DA", None, "#FFFFFF"
        elif self.kind == "secondary":
            fill, edge, fg = HOVER if over else CARD, "#CBD3DD" if self.enabled else LINE, FG
        elif self.kind == "chip":
            fill, edge, fg = ("#DCE8F8" if self.on else HOVER if over else self.pbg), "#8FB0E0" if self.on else LINE, FG
        else:
            fill, edge, fg = HOVER if over else self.pbg, None, ACCENT
        if not self.enabled and self.kind != "primary":
            fg = FAINT
        w = self.f.measure(self.label) + 2 * self.px if self.label else 1
        h = self.f.metrics("linespace") + 2 * self.py
        self.img = _round(w, h, int(6 * scale(self)), fill, edge, self.pbg, 1)
        super().configure(image=self.img, text=self.label, fg=fg, cursor="hand2" if self.enabled else "arrow")

    def configure(self, **kw):
        if "text" in kw:
            self.label = kw.pop("text")
            self._draw()
        if kw:
            super().configure(**kw)

    def set_enabled(self, on: bool):
        self.enabled = on
        self._draw()

    def set_on(self, on: bool):
        self.on = on
        self._draw()


class Card(tk.Frame):
    """圓角白卡片；內容放進 .body"""

    def __init__(self, parent, padx=14, pady=8):
        super().__init__(parent, bg=parent["bg"])
        k = scale(parent)
        self.r, self.size = int(8 * k), None
        self.back = tk.Label(self, bg=parent["bg"], bd=0, padx=0, pady=0, highlightthickness=0)
        self.back.place(x=0, y=0)
        self.body = tk.Frame(self, bg=CARD)
        self.body.pack(fill="both", expand=True, padx=int(padx * k), pady=int(pady * k))
        self.bind("<Configure>", self._fit)

    def _fit(self, e):
        if (e.width, e.height) != self.size and e.width > 4 and e.height > 4:
            self.size = (e.width, e.height)
            self.img = _round.__wrapped__(e.width, e.height, self.r, CARD, LINE, self["bg"], 1)   # 大張的不留快取
            self.back.configure(image=self.img)


def badge(parent, text):
    k = scale(parent)
    n = int(30 * k)
    lb = tk.Label(parent, text=text, bg=parent["bg"], fg=ACCENT, bd=0, padx=0, pady=0, compound="center",
                  font=(FAM, 11, "bold"), image=_round(n, n, int(7 * k), HOVER, None, parent["bg"], 1))
    return lb


def check(parent, text, var, **kw):
    """勾選框"""
    bg, n = parent["bg"], int(17 * scale(parent))
    return tk.Checkbutton(parent, text=text, variable=var, indicatoron=False, compound="left", image=_tick(n, False, bg),
                          selectimage=_tick(n, True, bg), bg=bg, fg=FG, activebackground=bg, activeforeground=FG,
                          selectcolor=bg, font=(FAM, 10), bd=0, relief="flat", offrelief="flat", overrelief="flat",
                          highlightthickness=0, cursor="hand2", **kw)


def dialog(root, title, parent=None):
    """小視窗的外殼→ (視窗, 放內容的框)"""
    w = tk.Toplevel(root, bg=BG)
    w.withdraw()
    w.title(title)
    w.transient(parent or root)
    w.resizable(False, False)
    k = scale(root)
    c = Card(w, padx=24, pady=18)
    c.pack(padx=int(14 * k), pady=int(14 * k), fill="both", expand=True)

    def show():
        w.update_idletasks()
        p = parent or root
        x = p.winfo_rootx() + (p.winfo_width() - w.winfo_reqwidth()) // 2
        y = p.winfo_rooty() + (p.winfo_height() - w.winfo_reqheight()) // 3
        x = max(0, x)
        y = max(0, min(y, w.winfo_screenheight() - w.winfo_reqheight() - int(90 * k)))
        w.geometry(f"+{x}+{y}")
        w.deiconify()
        w.lift()
        w.grab_set()
        w.focus_set()
    w.after_idle(show)
    return w, c.body


class messagebox:
    """和 tkinter.messagebox 用法一樣，換成同一套外觀。"""
    root: tk.Tk | None = None

    @classmethod
    def _ask(cls, title, text, buttons, parent=None):
        root, ans = cls.root, [False]
        before = root.grab_current()
        w, f = dialog(root, title, parent)
        k = scale(root)
        top = tk.Frame(f, bg=CARD)
        top.pack(anchor="w")
        t = tk.Frame(top, bg=CARD)
        t.pack(side="left", anchor="n")
        tk.Label(t, text=title, bg=CARD, fg=FG, font=(FAM, 13, "bold")).pack(anchor="w")
        tk.Label(t, text=text, bg=CARD, fg=FG, font=(FAM, 10), justify="left", wraplength=int(430 * k)).pack(
            anchor="w", pady=(int(6 * k), 0))

        def done(v):
            ans[0] = v
            w.destroy()
        b = tk.Frame(f, bg=CARD)
        b.pack(anchor="e", pady=(int(16 * k), 0))
        for name, v, kind in buttons:
            Flat(b, name, lambda v_=v: done(v_), kind=kind).pack(side="left", padx=(int(8 * k), 0))
        w.bind("<Return>", lambda e: done(True))
        w.bind("<Escape>", lambda e: done(False))
        w.protocol("WM_DELETE_WINDOW", lambda: done(False))
        root.wait_window(w)
        if before is not None:
            try:
                before.grab_set()                 # 從另一個小視窗叫出來的：還給它
            except tk.TclError:
                pass
        return ans[0]

    @classmethod
    def showinfo(cls, title, text, parent=None):
        cls._ask(title, text, [("確定", True, "primary")], parent)

    showerror = showinfo

    @classmethod
    def askyesno(cls, title, text, parent=None):
        return cls._ask(title, text, [("否", False, "secondary"), ("是", True, "primary")], parent)
