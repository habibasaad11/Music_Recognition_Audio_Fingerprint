"""
Mini Shazam - desktop app

  py app.py --admin    -> ADMIN mode: add songs (files / folder), saved to songs_db.pkl
  py app.py            -> PRESENTATION mode: the database is loaded automatically and
                          no upload controls are shown. Click the record (or press Space).

Needs: numpy, scipy, matplotlib, soundfile, sounddevice   (tkinter comes with Python)
"""
import collections
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import shazam_core as core  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(HERE, "songs_db.pkl")
MIN_VOTES = 5
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg")
ADMIN = "--admin" in sys.argv
FONT = os.environ.get("MINISHAZAM_FONT", "Segoe UI")
TABS = ["Signal", "Spectrogram", "Peaks", "Votes"]

THEMES = {
    "Sky":   dict(bg="#F5F3EE", a1="#A8D4F5", a2="#F8E7A0", accent="#3D4EF0", ink="#141B2D",
                  mute="#5F6B7F", card="#FFFFFF", line="#E3E5EC", good="#12A150", bad="#E5484D",
                  hot="#FF7A1A", disc="#DDDAD2"),
    "Candy": dict(bg="#FBF3F1", a1="#FFC4D6", a2="#BFEBD7", accent="#D6246E", ink="#2A1420",
                  mute="#7A5A66", card="#FFFFFF", line="#F0DDE0", good="#12A150", bad="#C2182B",
                  hot="#FF8A00", disc="#EBD9D6"),
    "Dusk":  dict(bg="#F4F1F8", a1="#CDBDFB", a2="#FFD9A8", accent="#5B2BD6", ink="#1B1433",
                  mute="#625A7A", card="#FFFFFF", line="#E4DEF0", good="#12A150", bad="#D12C4A",
                  hot="#FF7A1A", disc="#DDD7E8"),
}


def mix(c1, c2, t):
    """Blend two #rrggbb colours (t=0 -> c1, t=1 -> c2)."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def rrect(c, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


def short(s, n):
    return s if len(s) <= n else s[:n - 1] + "…"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mini Shazam")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.S = max(0.6, min(1.0, (sh - 120) / 700, (sw - 30) / 1180))
        u = self.u
        self.W, self.H = u(1180), u(700)
        self.geometry(f"{self.W}x{self.H}+{max(0, (sw - self.W) // 2)}+{max(0, (sh - self.H) // 2 - 20)}")
        self.resizable(False, False)

        self.db = core.SongDB()
        self.q = queue.Queue()
        self.levels = collections.deque(maxlen=26)
        self.peak_rms = 0.02
        self.state = "idle"          # idle | listening | analyzing | match | nomatch
        self.angle, self.speed, self.arm = 0.0, 0.0, 84.0
        self.t0, self.secs_run, self.cancel = 0.0, 12, False
        self.secs = 12
        self.last = None             # last identification
        self.sel = None              # song whose votes are drawn
        self.tab = "Spectrogram"
        self.hover_row = -1
        self.theme_name = "Sky"
        self.th = THEMES[self.theme_name]
        self.reg = []                # (widget, {option: theme-key})
        self._lbl_cache = None
        self._silent = False

        # stage geometry
        self.cx, self.cy, self.R = u(285), u(268), u(168)
        self.P, self.L = (u(492), u(112)), u(290)

        self.cv = tk.Canvas(self, width=self.W, height=self.H, highlightthickness=0, bd=0)
        self.cv.pack()
        self.build_panel()
        self.apply_theme()

        if os.path.exists(DB_FILE):
            try:
                self.db.load(DB_FILE)
            except Exception as e:
                messagebox.showwarning("Database", f"Could not read {DB_FILE}\n{e}")
        self.refresh_library()
        self.refresh_result()
        self.bind("<space>", lambda e: self.listen())
        self.bind("<Delete>", lambda e: self.remove_selected() if ADMIN else None)
        self.focus_set()
        self.after(33, self.tick)

    # ------------------------------------------------------------------ helpers
    def u(self, v):
        return int(round(v * self.S))

    def font(self, size, bold=False):
        return (FONT, max(7, round(size * self.S)), "bold") if bold else (FONT, max(7, round(size * self.S)))

    def R_(self, widget, **opts):
        self.reg.append((widget, opts))
        return widget

    # ------------------------------------------------------------------ right panel
    def build_panel(self):
        u = self.u
        self.pw, self.ph = u(554), u(644)
        self.panel = tk.Frame(self, highlightthickness=1)
        self.panel.pack_propagate(False)
        self.cv.create_window(u(590), u(28), anchor="nw", window=self.panel, width=self.pw, height=self.ph)
        self.R_(self.panel, bg="card", highlightbackground="line")
        inner_w = self.pw - u(36)
        self.iw = inner_w
        pad = dict(fill="x", padx=u(18))

        # --- result card
        self.lbl_cap = self.R_(tk.Label(self.panel, anchor="w", font=self.font(9, True)), bg="card")
        self.lbl_cap.pack(pady=(u(14), 0), **pad)
        self.lbl_title = self.R_(tk.Label(self.panel, anchor="w", justify="left", font=self.font(18, True),
                                          wraplength=inner_w), bg="card", fg="ink")
        self.lbl_title.pack(**pad)
        self.lbl_sub = self.R_(tk.Label(self.panel, anchor="w", justify="left", font=self.font(10),
                                        wraplength=inner_w), bg="card", fg="mute")
        self.lbl_sub.pack(**pad)
        self.meter = self.R_(tk.Canvas(self.panel, width=inner_w, height=u(8), highlightthickness=0), bg="card")
        self.meter.pack(pady=(u(6), u(8)), **pad)
        self.meter_val, self.meter_col = 0.0, "accent"

        # --- top matches
        self.rowh = u(25)
        self.mc = self.R_(tk.Canvas(self.panel, width=inner_w, height=self.rowh * 5 + u(4), highlightthickness=0,
                                    cursor="hand2"), bg="card")
        self.mc.pack(**pad)
        self.mc.bind("<Motion>", self.on_match_motion)
        self.mc.bind("<Leave>", lambda e: self.set_hover(-1))
        self.mc.bind("<Button-1>", self.on_match_click)

        # --- tabs
        self.tc = self.R_(tk.Canvas(self.panel, width=inner_w, height=u(36), highlightthickness=0, cursor="hand2"),
                          bg="card")
        self.tc.pack(pady=(u(8), u(2)), **pad)
        self.tc.bind("<Button-1>", self.on_tab_click)
        self.tc.bind("<Motion>", self.on_tab_motion)
        self.tab_hover = -1

        # --- plot
        self.fig = Figure(figsize=(inner_w / 100, u(200) / 100), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.panel)
        self.cw = self.canvas.get_tk_widget()
        self.cw.configure(highlightthickness=0, width=inner_w, height=u(200))
        self.cw.pack(**pad)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.ax, self.tip = None, None

        # --- library
        self.lbl_lib = self.R_(tk.Label(self.panel, text="LIBRARY", anchor="w", font=self.font(9, True)),
                               bg="card", fg="mute")
        self.lbl_lib.pack(pady=(u(8), 0), **pad)
        self.lb = self.R_(tk.Listbox(self.panel, height=3 if ADMIN else 4, bd=0, highlightthickness=0,
                                     activestyle="none", exportselection=False, font=self.font(10)),
                          bg="card", fg="ink", selectbackground="accent")
        self.lb.configure(selectforeground="#FFFFFF")
        self.lb.pack(**pad)
        self.lb.bind("<<ListboxSelect>>", self.on_lib_select)

        if ADMIN:
            row = self.R_(tk.Frame(self.panel), bg="card")
            row.pack(pady=(u(6), 0), **pad)
            for text, cmd in [("Add files", self.add_files), ("Add folder", self.add_folder),
                              ("Remove selected", self.remove_selected), ("Clear", self.clear_db)]:
                b = tk.Button(row, text=text, command=cmd, relief="flat", bd=0, cursor="hand2",
                              font=self.font(9, True), padx=u(10), pady=u(4))
                self.R_(b, bg="a1", fg="ink", activebackground="accent", activeforeground="card")
                b.pack(side="left", padx=(0, u(6)))
            self.admin_status = self.R_(tk.Label(row, text="", font=self.font(9), anchor="w"), bg="card", fg="mute")
            self.admin_status.pack(side="left", padx=u(6))

    # ------------------------------------------------------------------ theme
    def apply_theme(self):
        th = self.th = THEMES[self.theme_name]
        self.configure(bg=th["bg"])
        for w, opts in self.reg:
            cfg = {k: th.get(v, v) for k, v in opts.items()}
            try:
                w.configure(**cfg)
            except tk.TclError:
                pass
        self.cmap = LinearSegmentedColormap.from_list("t", [th["card"], th["a1"], th["accent"], "#10131A"])
        self.draw_stage()
        self.refresh_result()
        self.draw_matches()
        self.draw_tabs()
        self.draw_plot()

    # ------------------------------------------------------------------ stage (canvas)
    def draw_stage(self):
        cv, th, u, W, H = self.cv, self.th, self.u, self.W, self.H
        cx, cy, R = self.cx, self.cy, self.R
        cv.delete("stage")
        T = "stage"
        cv.create_rectangle(0, 0, W, H, fill=th["bg"], outline="", tags=T)
        cv.create_polygon(u(260), 0, W, 0, W, H, u(430), H, fill=th["a1"], outline="", tags=T)
        cv.create_polygon(0, u(500), u(381), u(500), u(430), H, 0, H, fill=th["a2"], outline="", tags=T)

        # header: logo, title, admin badge, theme dots
        cv.create_oval(u(22), u(20), u(52), u(50), fill="#0E1116", outline="", tags=T)
        cv.create_oval(u(31), u(29), u(43), u(41), fill=th["accent"], outline="", tags=T)
        cv.create_text(u(64), u(35), text="Mini Shazam", anchor="w", font=self.font(17, True), fill=th["ink"], tags=T)
        if ADMIN:
            rrect(cv, u(192), u(25), u(262), u(45), u(10), fill=th["ink"], outline="", tags=T)
            cv.create_text(u(227), u(35), text="ADMIN", font=self.font(8, True), fill="#FFFFFF", tags=T)
        for i, name in enumerate(THEMES):
            x = u(450) + i * u(30)
            col = THEMES[name]["accent"]
            tag = f"theme_{name}"
            if name == self.theme_name:
                cv.create_oval(x - u(12), u(23), x + u(12), u(47), outline=th["ink"], width=2, tags=T)
            cv.create_oval(x - u(8), u(27), x + u(8), u(43), fill=col, outline="", tags=(T, tag))
            cv.tag_bind(tag, "<Button-1>", lambda e, n=name: self.set_theme(n))
            cv.tag_bind(tag, "<Enter>", lambda e: cv.configure(cursor="hand2"))
            cv.tag_bind(tag, "<Leave>", lambda e: cv.configure(cursor=""))

        # turntable
        cv.create_oval(cx - R - u(14), cy - R - u(4), cx + R + u(18), cy + R + u(26), fill=th["disc"], outline="", tags=T)
        body = cv.create_oval(cx - R, cy - R, cx + R, cy + R, fill="#0E1116", outline="", tags=(T, "vinylhit"))
        for k, r in enumerate(range(R - u(8), u(66), -u(7))):
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#1B2028" if k % 2 else "#14181E", tags=(T, "vinylhit"))
        self.sheen = [cv.create_arc(cx - R + 2, cy - R + 2, cx + R - 2, cy + R - 2, start=s, extent=26,
                                    fill="#222831", outline="", tags=(T, "vinylhit")) for s in (30, 210)]
        lr = u(62)
        cv.create_oval(cx - lr, cy - lr, cx + lr, cy + lr, fill=th["a2"], outline=th["accent"], width=u(5),
                       tags=(T, "vinylhit"))
        self.lbl_top = cv.create_text(cx, cy - u(30), text="MINI SHAZAM", font=self.font(7, True), fill=th["ink"],
                                      tags=(T, "vinylhit"))
        self.lbl_main = cv.create_text(cx, cy + u(26), text="", font=self.font(8, True), fill=th["ink"],
                                       width=int(lr * 1.45), justify="center", tags=(T, "vinylhit"))
        cv.create_oval(cx - u(6), cy - u(6), cx + u(6), cy + u(6), fill="#0E1116", outline="", tags=(T, "vinylhit"))
        self.notch = cv.create_oval(0, 0, 1, 1, fill=th["a1"], outline="", tags=(T, "vinylhit"))
        self.ring = cv.create_arc(cx - R - u(22), cy - R - u(22), cx + R + u(22), cy + R + u(22), start=90, extent=0,
                                  style="arc", outline=th["accent"], width=max(3, u(5)), tags=T)
        cv.tag_bind("vinylhit", "<Button-1>", lambda e: self.listen())
        cv.tag_bind("vinylhit", "<Enter>", lambda e: cv.configure(cursor="hand2"))
        cv.tag_bind("vinylhit", "<Leave>", lambda e: cv.configure(cursor=""))

        # tonearm
        px, py = self.P
        cv.create_oval(px - u(26), py - u(26), px + u(26), py + u(26), fill=th["disc"], outline="#B9B5AB", tags=T)
        cv.create_oval(px - u(11), py - u(11), px + u(11), py + u(11), fill="#2A2F38", outline="", tags=T)
        self.arm_line = cv.create_line(px, py, px, py, width=max(4, u(7)), fill="#B5BAC4", capstyle="round", tags=T)
        self.arm_head = cv.create_polygon(0, 0, 0, 0, 0, 0, 0, 0, fill="#1B2028", outline="", tags=T)
        cv.create_oval(px - u(5), py - u(5), px + u(5), py + u(5), fill=th["accent"], outline="", tags=T)

        # listen button
        bx, by, bw, bh = cx, u(500), u(300), u(58)
        self.btn_bg = rrect(cv, bx - bw // 2, by - bh // 2, bx + bw // 2, by + bh // 2, bh // 2 - 2,
                            fill=th["accent"], outline="", tags=(T, "listenbtn"))
        self.btn_tx = cv.create_text(bx, by, text="", font=self.font(14, True), fill="#FFFFFF", tags=(T, "listenbtn"))
        cv.tag_bind("listenbtn", "<Button-1>", lambda e: self.listen())
        cv.tag_bind("listenbtn", "<Enter>", lambda e: (cv.configure(cursor="hand2"),
                                                       cv.itemconfigure(self.btn_bg, fill=mix(self.th["accent"], "#000000", .18))))
        cv.tag_bind("listenbtn", "<Leave>", lambda e: (cv.configure(cursor=""), self.refresh_controls()))

        # duration control and file link
        yy = u(566)
        for sym, dx, tag in (("−", -u(92), "dur_minus"), ("+", u(10), "dur_plus")):
            x = cx + dx - u(40)
            cv.create_oval(x - u(15), yy - u(15), x + u(15), yy + u(15), fill=th["card"], outline=th["ink"], tags=(T, tag))
            cv.create_text(x, yy - 1, text=sym, font=self.font(13, True), fill=th["ink"], tags=(T, tag))
            cv.tag_bind(tag, "<Button-1>", lambda e, d=(-1 if sym == "−" else 1): self.change_secs(d))
            cv.tag_bind(tag, "<Enter>", lambda e: cv.configure(cursor="hand2"))
            cv.tag_bind(tag, "<Leave>", lambda e: cv.configure(cursor=""))
        self.dur_tx = cv.create_text(cx - u(40) - u(41), yy, text="", font=self.font(11, True), fill=th["ink"], tags=T)
        cv.create_text(cx + u(100), yy, text="Identify a file", font=(FONT, max(7, round(10 * self.S)), "underline"),
                       fill=th["ink"], tags=(T, "filelink"))
        cv.tag_bind("filelink", "<Button-1>", lambda e: self.identify_file())
        cv.tag_bind("filelink", "<Enter>", lambda e: cv.configure(cursor="hand2"))
        cv.tag_bind("filelink", "<Leave>", lambda e: cv.configure(cursor=""))

        # live level bars
        self.bars = []
        bw_, gap = u(8), u(6)
        x0 = cx - (26 * (bw_ + gap) - gap) // 2
        for i in range(26):
            x = x0 + i * (bw_ + gap)
            self.bars.append((cv.create_rectangle(x, 0, x + bw_, 1, fill=th["accent"], outline="", tags=T), x, x + bw_))
        self._lbl_cache = None
        self.refresh_controls()

    def refresh_controls(self):
        th, st = self.th, self.state
        listening = st == "listening"
        busy = st == "analyzing"
        self.cv.itemconfigure(self.btn_bg, fill=th["ink"] if listening else th["accent"])
        text = "■  Stop" if listening else ("Analyzing…" if busy else "●  Listen")
        self.cv.itemconfigure(self.btn_tx, text=text)
        self.cv.itemconfigure(self.dur_tx, text=f"{self.secs} s")

    def change_secs(self, d):
        if self.state in ("listening", "analyzing"):
            return
        self.secs = max(5, min(20, self.secs + d))
        self.refresh_controls()

    def set_theme(self, name):
        self.theme_name = name
        self.apply_theme()

    # ------------------------------------------------------------------ animation
    def tick(self):
        try:
            while True:
                self.q.get_nowait()()
        except queue.Empty:
            pass
        now = time.time()
        st = self.state
        prog = min(1.0, (now - self.t0) / max(1, self.secs_run)) if st == "listening" else 0.0
        tgt_speed = {"idle": 0.0, "listening": 7.0, "analyzing": 7.0, "match": 2.4, "nomatch": 0.0}[st]
        self.speed += (tgt_speed - self.speed) * 0.06
        self.angle = (self.angle - self.speed) % 360
        tgt_arm = {"idle": 84.0, "listening": 110 + 11 * prog, "analyzing": 121.0, "match": 118.0, "nomatch": 84.0}[st]
        self.arm += (tgt_arm - self.arm) * 0.10

        cv, cx, cy, R = self.cv, self.cx, self.cy, self.R
        cv.itemconfigure(self.sheen[0], start=self.angle + 30)
        cv.itemconfigure(self.sheen[1], start=self.angle + 210)
        a = math.radians(self.angle)
        nx, ny, nr = cx + (R - self.u(12)) * math.cos(a), cy - (R - self.u(12)) * math.sin(a), self.u(5)
        cv.coords(self.notch, nx - nr, ny - nr, nx + nr, ny + nr)

        th = math.radians(self.arm)
        px, py = self.P
        qx, qy = px + self.L * math.cos(th), py + self.L * math.sin(th)
        cv.coords(self.arm_line, px, py, qx, qy)
        dx, dy = math.cos(th), math.sin(th)
        nxv, nyv = -dy, dx
        w1, w2, h = self.u(9), self.u(6), self.u(20)
        cv.coords(self.arm_head, qx - dx * 4 + nxv * w1, qy - dy * 4 + nyv * w1, qx + dx * h + nxv * w2, qy + dy * h + nyv * w2,
                  qx + dx * h - nxv * w2, qy + dy * h - nyv * w2, qx - dx * 4 - nxv * w1, qy - dy * 4 - nyv * w1)

        extent = -359.9 * prog if st == "listening" else (-359.9 if st == "analyzing" else 0)
        cv.itemconfigure(self.ring, extent=extent)

        # label on the record
        if st == "listening":
            main = f"{max(0, math.ceil(self.secs_run - (now - self.t0)))} s"
        elif st == "analyzing":
            main = "…"
        elif st == "match":
            main = short(self.last["best"], 22)
        elif st == "nomatch":
            main = "no match"
        else:
            main = "tap to\nlisten"
        if main != self._lbl_cache:
            self._lbl_cache = main
            cv.itemconfigure(self.lbl_main, text=main)

        # bars
        lv = list(self.levels)
        lv = [0.0] * (26 - len(lv)) + lv
        for i, (bid, x1, x2) in enumerate(self.bars):
            if st == "listening":
                h = 4 + self.u(54) * (lv[i] ** 0.6)
            elif st == "match":
                h = 4 + self.u(18) * (0.5 + 0.5 * math.sin(now * 3 + i * 0.55))
            elif st == "analyzing":
                h = 4 + self.u(22) * (0.5 + 0.5 * math.sin(now * 8 - i * 0.6))
            else:
                h = 4 + self.u(5) * (0.5 + 0.5 * math.sin(now * 1.6 + i * 0.5))
            base = self.u(672)
            cv.coords(bid, x1, base - h, x2, base)
        self.after(33, self.tick)

    # ------------------------------------------------------------------ states
    def set_state(self, st):
        self.state = st
        self._lbl_cache = None
        self.refresh_controls()
        self.refresh_result()

    def rest_state(self):
        self.set_state(("match" if self.last["match"] else "nomatch") if self.last else "idle")

    def refresh_result(self):
        th, st, L = self.th, self.state, self.last
        n = len(self.db.songs)
        mv, mcol = 0.0, th["accent"]
        if st == "listening":
            cap, col, title, sub = "LISTENING", th["accent"], "Listening…", "Play the song near the microphone."
        elif st == "analyzing":
            cap, col, title, sub = "ANALYZING", th["accent"], "Looking for a match…", "Fingerprinting the recording."
        elif st in ("match", "nomatch") and L:
            if L["match"]:
                cap, col, title = "MATCH FOUND", th["good"], short(L["best"], 36)
                sub = (f"{L['votes']} hashes agree on the same time offset. "
                       f"Runner-up: {L['second']}.")
                mv, mcol = L["votes"] / max(1, L["votes"] + L["second"]), th["good"]
            else:
                cap, col, title = "NO MATCH", th["bad"], "No match found"
                sub = (f"Best candidate had only {L['votes']} votes (needs {MIN_VOTES}). "
                       "Try a longer clip or a louder volume.")
        else:
            cap, col = "READY", th["mute"]
            title = "Press Listen, then play a song"
            sub = (f"{n} songs in the database. Click the record or press Space." if n else
                   ("The database is empty. Use Add files or Add folder below." if ADMIN else
                    "The database is empty. Start the app with start_admin.bat to add songs."))
        self.lbl_cap.configure(text=cap, fg=col)
        self.lbl_title.configure(text=title)
        self.lbl_sub.configure(text=sub)
        self.meter_val, self.meter_col = mv, mcol
        self.draw_meter()

    def draw_meter(self):
        m, th = self.meter, self.th
        m.delete("all")
        w, h = self.iw, int(m["height"])
        rrect(m, 0, 0, w, h, h // 2, fill=th["line"], outline="")
        if self.meter_val > 0.01:
            rrect(m, 0, 0, max(h, int(w * self.meter_val)), h, h // 2, fill=self.meter_col, outline="")

    # ------------------------------------------------------------------ listen / identify
    def listen(self):
        if self.state == "listening":
            self.cancel = True
            return
        if self.state == "analyzing":
            return
        if not self.db.songs:
            messagebox.showinfo("Info", "The database is empty.")
            return
        try:
            import sounddevice as sd
        except Exception:
            messagebox.showerror("Missing package", "Run:  py -m pip install sounddevice")
            return
        self.cancel = False
        self.secs_run = self.secs
        self.t0 = time.time()
        self.levels.clear()
        self.peak_rms = 0.02
        self.set_state("listening")
        chunks = []

        def cb(indata, frames, ti, status):
            c = indata[:, 0].copy()
            chunks.append(c)
            rms = float(np.sqrt(np.mean(c ** 2)))
            self.peak_rms = max(self.peak_rms * 0.995, rms)
            self.levels.append(min(1.0, rms / self.peak_rms))

        def worker():
            try:
                sr = 44100
                with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=cb):
                    while time.time() - self.t0 < self.secs_run and not self.cancel:
                        time.sleep(0.05)
                if self.cancel:
                    self.q.put(self.rest_state)
                    return
                self.q.put(lambda: self.set_state("analyzing"))
                x = core.prepare(np.concatenate(chunks), sr)
                res = self.db.identify(x)
                self.q.put(lambda: self.show_result(x, res))
            except Exception as e:
                msg = str(e)
                self.q.put(lambda: self.fail(msg))

        threading.Thread(target=worker, daemon=True).start()

    def fail(self, msg):
        self.rest_state()
        messagebox.showerror("Microphone error",
                             f"{msg}\n\nCheck that a microphone is connected and that Windows allows "
                             "desktop apps to use it (Settings > Privacy > Microphone).")

    def identify_file(self):
        if self.state in ("listening", "analyzing"):
            return
        if not self.db.songs:
            messagebox.showinfo("Info", "The database is empty.")
            return
        p = filedialog.askopenfilename(title="Choose a clip",
                                       filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg")])
        if not p:
            return
        self.set_state("analyzing")

        def worker():
            try:
                x = core.load_wav(p)
                res = self.db.identify(x)
                self.q.put(lambda: self.show_result(x, res))
            except Exception as e:
                msg = str(e)
                self.q.put(lambda: self.fail(msg))

        threading.Thread(target=worker, daemon=True).start()

    def show_result(self, x, res):
        best, scores, offsets, (f, t, S_db, fi, ti) = res
        ranked = sorted(scores.values(), reverse=True)
        votes = ranked[0] if ranked else 0
        second = ranked[1] if len(ranked) > 1 else 0
        match = best is not None and votes >= MIN_VOTES
        self.last = dict(x=x, best=best, scores=scores, offsets=offsets, f=f, t=t, S=S_db, fi=fi, ti=ti,
                         votes=votes, second=second, match=match)
        self.sel = best
        self.set_state("match" if match else "nomatch")
        self.refresh_library()
        self.draw_matches()
        self.draw_plot()

    # ------------------------------------------------------------------ top matches
    def ranked(self):
        if not self.last:
            return []
        return sorted(self.last["scores"].items(), key=lambda kv: kv[1], reverse=True)[:5]

    def draw_matches(self):
        c, th = self.mc, self.th
        c.delete("all")
        w, rh = self.iw, self.rowh
        rows = self.ranked()
        if not rows:
            c.create_text(self.u(2), rh * 2, text="Top matches will appear here after you listen.", anchor="w",
                          font=self.font(10), fill=th["mute"])
            return
        top = max(1, rows[0][1])
        x0, x1 = int(w * 0.40), w - self.u(46)
        for i, (name, v) in enumerate(rows):
            y = i * rh
            sel, hov = name == self.sel, i == self.hover_row
            if sel or hov:
                rrect(c, 0, y + 1, w, y + rh - 1, self.u(8), fill=mix(th["card"], th["a1"], .55 if sel else .3), outline="")
            best = i == 0 and self.last["match"]
            c.create_text(self.u(8), y + rh // 2, text=short(name, 24), anchor="w", font=self.font(10, sel),
                          fill=th["ink"])
            rrect(c, x0, y + rh // 2 - 4, x1, y + rh // 2 + 4, 4, fill=th["line"], outline="")
            bw = max(8, int((x1 - x0) * v / top)) if v else 0
            if v:
                rrect(c, x0, y + rh // 2 - 4, x0 + bw, y + rh // 2 + 4, 4,
                      fill=th["accent"] if best else mix(th["accent"], th["card"], .55), outline="")
            c.create_text(w - self.u(6), y + rh // 2, text=str(v), anchor="e", font=self.font(10, True), fill=th["ink"])

    def set_hover(self, r):
        if r != self.hover_row:
            self.hover_row = r
            self.draw_matches()

    def on_match_motion(self, e):
        r = e.y // self.rowh
        self.set_hover(r if 0 <= r < len(self.ranked()) else -1)

    def on_match_click(self, e):
        r = e.y // self.rowh
        rows = self.ranked()
        if 0 <= r < len(rows):
            self.sel = rows[r][0]
            self.tab = "Votes"
            self.draw_matches()
            self.draw_tabs()
            self.draw_plot()
            self.sync_lib()

    # ------------------------------------------------------------------ tabs and plot
    def tab_geom(self):
        gap = self.u(8)
        w = (self.iw - 3 * gap) // 4
        return gap, w

    def draw_tabs(self):
        c, th = self.tc, self.th
        c.delete("all")
        gap, w = self.tab_geom()
        h = int(c["height"])
        for i, name in enumerate(TABS):
            x = i * (w + gap)
            act, hov = name == self.tab, i == self.tab_hover
            fill = th["accent"] if act else (mix(th["card"], th["a1"], .5) if hov else th["card"])
            rrect(c, x, 2, x + w, h - 2, (h - 4) // 2, fill=fill, outline=th["accent"] if act else th["line"])
            c.create_text(x + w // 2, h // 2, text=name, font=self.font(10, True),
                          fill="#FFFFFF" if act else th["ink"])

    def tab_at(self, x):
        gap, w = self.tab_geom()
        i = x // (w + gap)
        return i if 0 <= i < 4 and x - i * (w + gap) <= w else -1

    def on_tab_motion(self, e):
        i = self.tab_at(e.x)
        if i != self.tab_hover:
            self.tab_hover = i
            self.draw_tabs()

    def on_tab_click(self, e):
        i = self.tab_at(e.x)
        if i >= 0:
            self.tab = TABS[i]
            self.draw_tabs()
            self.draw_plot()

    def draw_plot(self):
        th, L, fig = self.th, self.last, self.fig
        fig.clear()
        fig.set_facecolor(th["card"])
        ax = self.ax = fig.add_subplot(111)
        ax.set_facecolor(th["card"])
        self.tip = None
        if not L:
            ax.text(.5, .5, "Your recording will appear here", ha="center", va="center",
                    color=th["mute"], fontsize=10, transform=ax.transAxes)
            ax.axis("off")
            self.canvas.draw_idle()
            return
        x, f, t, S = L["x"], L["f"], L["t"], L["S"]
        if self.tab == "Signal":
            ax.plot(np.arange(len(x)) / core.TARGET_SR, x, lw=.6, color=th["accent"])
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude")
            ax.set_xlim(0, len(x) / core.TARGET_SR)
        elif self.tab in ("Spectrogram", "Peaks"):
            ax.pcolormesh(t, f, S, shading="auto", cmap=self.cmap, vmin=S.max() - 80, vmax=S.max(),
                          alpha=.55 if self.tab == "Peaks" else 1)
            if self.tab == "Peaks":
                ax.scatter(t[L["ti"]], f[L["fi"]], s=16, c=th["hot"], edgecolors="white", linewidths=.5)
            ax.set_ylim(0, 4000)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")
        else:
            off = L["offsets"].get(self.sel, {})
            if off:
                d = np.array(list(off.keys()))
                c = np.array(list(off.values()))
                cols = [th["accent"] if v == c.max() else mix(th["accent"], th["card"], .6) for v in c]
                ax.bar(d, c, width=max(1.0, (d.max() - d.min()) / 250 + 1.2), color=cols)
            ax.set_xlabel("Time offset between song and recording (frames)")
            ax.set_ylabel("Votes")
            ax.set_title(f"Votes for “{short(self.sel or '', 30)}”", fontsize=9, color=th["ink"], loc="left")
        ax.tick_params(colors=th["mute"], labelsize=8)
        ax.xaxis.label.set_color(th["mute"]); ax.yaxis.label.set_color(th["mute"])
        ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
        for k, s in ax.spines.items():
            s.set_color(th["line"])
            if k in ("top", "right"):
                s.set_visible(False)
        self.tip = ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords="offset points", fontsize=8,
                               color=th["ink"], bbox=dict(boxstyle="round,pad=.35", fc=th["card"], ec=th["accent"]),
                               visible=False)
        fig.tight_layout(pad=.8)
        self.canvas.draw_idle()

    def on_hover(self, e):
        L = self.last
        if not L or self.tip is None or e.inaxes is not self.ax or e.xdata is None:
            if self.tip is not None and self.tip.get_visible():
                self.tip.set_visible(False)
                self.canvas.draw_idle()
            return
        x, y = e.xdata, e.ydata
        if self.tab == "Signal":
            i = int(np.clip(round(x * core.TARGET_SR), 0, len(L["x"]) - 1))
            txt, y = f"t = {x:.2f} s\namplitude = {L['x'][i]:.2f}", L["x"][i]
        elif self.tab in ("Spectrogram", "Peaks"):
            ti = int(np.clip(np.searchsorted(L["t"], x), 0, len(L["t"]) - 1))
            fi = int(np.clip(np.searchsorted(L["f"], y), 0, len(L["f"]) - 1))
            txt = f"t = {x:.2f} s\nf = {y:.0f} Hz\nlevel = {L['S'][fi, ti]:.0f} dB"
        else:
            off = L["offsets"].get(self.sel, {})
            if not off:
                return
            k = min(off, key=lambda d: abs(d - x))
            if abs(k - x) > 3:
                if self.tip.get_visible():
                    self.tip.set_visible(False)
                    self.canvas.draw_idle()
                return
            x, y, txt = k, off[k], f"offset = {k} frames\nvotes = {off[k]}"
        self.tip.xy = (x, y)
        self.tip.set_text(txt)
        self.tip.set_visible(True)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ library
    def refresh_library(self):
        self._silent = True
        self.lb.delete(0, "end")
        for i, s in enumerate(self.db.songs):
            self.lb.insert("end", f"  {i + 1:02d}    {s}")
        self.sync_lib()
        self._silent = False
        if ADMIN:
            self.admin_status.configure(text=f"{len(self.db.songs)} songs")

    def sync_lib(self):
        self._silent = True
        self.lb.selection_clear(0, "end")
        if self.sel in self.db.songs:
            i = self.db.songs.index(self.sel)
            self.lb.selection_set(i)
            self.lb.see(i)
        self._silent = False

    def on_lib_select(self, e):
        if self._silent or not self.lb.curselection():
            return
        name = self.db.songs[self.lb.curselection()[0]]
        if self.last:
            self.sel = name
            self.tab = "Votes"
            self.draw_matches()
            self.draw_tabs()
            self.draw_plot()

    # ------------------------------------------------------------------ admin
    def _add_paths(self, paths):
        files = [p for p in paths if p.lower().endswith(AUDIO_EXT)]
        if not files:
            messagebox.showinfo("Info", "No audio files were added.")
            return

        def worker():
            for i, p in enumerate(files, 1):
                self.q.put(lambda i=i, p=p: self.admin_status.configure(
                    text=f"Fingerprinting {i}/{len(files)}: {short(os.path.basename(p), 22)}"))
                try:
                    self.db.add_song(os.path.splitext(os.path.basename(p))[0], p)
                except Exception as e:
                    msg = f"{os.path.basename(p)}\n{e}"
                    self.q.put(lambda msg=msg: messagebox.showwarning("Skipped", msg))
            self.db.save(DB_FILE)
            self.q.put(self.refresh_library)
            self.q.put(self.refresh_result)

        threading.Thread(target=worker, daemon=True).start()

    def add_files(self):
        paths = filedialog.askopenfilenames(title="Choose songs (select many with Ctrl)",
                                            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg")])
        if paths:
            self._add_paths(list(paths))

    def add_folder(self):
        folder = filedialog.askdirectory(title="Folder with songs")
        if folder:
            self._add_paths([os.path.join(folder, f) for f in sorted(os.listdir(folder))])

    def remove_selected(self):
        sel = self.lb.curselection()
        if not sel:
            return
        name = self.db.songs[sel[0]]
        self.db.songs.remove(name)
        for h in list(self.db.table):
            kept = [e for e in self.db.table[h] if e[0] != name]
            if kept:
                self.db.table[h] = kept
            else:
                del self.db.table[h]
        self.db.save(DB_FILE)
        self.refresh_library()
        self.refresh_result()

    def clear_db(self):
        if messagebox.askyesno("Clear", "Delete all songs from the database?"):
            self.db = core.SongDB()
            if os.path.exists(DB_FILE):
                os.remove(DB_FILE)
            self.last, self.sel = None, None
            self.set_state("idle")
            self.refresh_library()
            self.draw_matches()
            self.draw_plot()


if __name__ == "__main__":
    App().mainloop()
