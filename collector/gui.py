"""The desktop app window (customtkinter). No browser, no web server.

Flow:  fill in the customer's details  ->  Trigger call  ->  an "Incoming call" window rings
       ->  you (as the customer) press Accept  ->  you talk to the agent through your mic and speakers.
"""

from __future__ import annotations

import io
import logging
import math
import os
import queue
import random
import threading
import time
import tkinter as tk
from datetime import date, timedelta
from tkinter import messagebox
from typing import Any, Optional

import customtkinter as ctk
from PIL import Image, ImageTk

from collector import setup_models
from collector.audio_io import list_devices
from collector.avatars import avatar_path, icon_path
from collector.video_look import SIZE as VIDEO_SIZE, Connection, call_picture
from collector.borrowers import LANGUAGES, read_jsonl, validate_customer
from collector.engine import Engine
from collector.whatsapp_link import VirtualCamera, ready as whatsapp_ready
from collector.phone_link import firewall_advice, qr_picture

logger = logging.getLogger("collector.gui")

# One look, whatever Windows is set to: deep space, with light where something is alive.
BG = ("#060a13", "#060a13")
PANEL = ("#0b1220", "#0b1220")
LINE = ("#1a2a47", "#1a2a47")
ACCENT = ("#22d3ee", "#22d3ee")          # cyan: the agent, and everything you can press
ACCENT_HOVER = ("#67e8f9", "#67e8f9")
ON_ACCENT = ("#04121a", "#04121a")
VIOLET = ("#a78bfa", "#a78bfa")          # the agent thinking
ACCENT_SOFT = ("#0c2a3a", "#0c2a3a")
GOOD = ("#34e2a0", "#34e2a0")
BAD = ("#ff7a85", "#ff7a85")
WARN = ("#fbbf5c", "#fbbf5c")
MUTED = ("#8296b8", "#8296b8")
TEXT = ("#e6f0ff", "#e6f0ff")
DANGER = ("#e5484d", "#e5484d")          # solid red with white text: Hang up must never look disabled
DANGER_HOVER = ("#c4363b", "#c4363b")
CARD = ("#0f192c", "#0f192c")
CARD_HOVER = ("#15233d", "#15233d")
SOFT = {"good": ("#0b2e25", "#0b2e25"), "warn": ("#33260c", "#33260c"), "bad": ("#381620", "#381620"),
        "neutral": ("#17233a", "#17233a"), "accent": ("#0c2a3a", "#0c2a3a")}
BUBBLE_BOT = ("#0e2234", "#0e2234")
BUBBLE_ME = ("#1a1a3a", "#1a1a3a")
HEAD_FONT = "Bahnschrift"                # comes with Windows; falls back to the default if it is missing

LANG_LABELS = {"auto": "Auto-detect (follows the customer)", "hinglish": "Hinglish (Hindi + English)", "hi": "Hindi", "en": "English", "bn": "Bengali"}
LANG_BY_LABEL = {v: k for k, v in LANG_LABELS.items()}

OUTCOME_TONE = {
    "promise_to_pay": GOOD, "callback_scheduled": GOOD, "escalated": WARN, "escalated_strategy": WARN,
    "dispute": WARN, "wrong_person": WARN, "no_consent": WARN, "declined": WARN, "no_answer": WARN,
    "do_not_call": BAD, "refused": BAD, "identity_failed": BAD,
}

FIELDS = [  # (key, label, section)
    ("name", "Full name (in English) *", "Customer"),   # Hindi/Bengali spellings are worked out at call time
    ("phone", "Phone *", "Customer"),
    ("loan_id", "Loan ID *", "Loan"),
    ("loan_type", "Loan type", "Loan"),
    ("emi_amount", "EMI amount (₹) *", "Loan"),
    ("late_fee", "Late fee (₹)", "Loan"),
    ("total_outstanding", "Total outstanding (₹) *", "Loan"),
    ("interest_rate", "Interest on the overdue EMI (% per year)", "Loan"),
    ("due_date", "EMI due date (YYYY-MM-DD) *", "Loan"),
    ("birth_year", "Birth year on file *", "Security answers the customer must say"),
    ("pincode", "Pincode on file *", "Security answers the customer must say"),
]

ACTION_TEXT = {
    "record_consent": lambda a, r: ("✓", GOOD, "Customer agreed to talk") if a.get("consented") else ("✗", WARN, "Customer did not agree to talk"),
    "verify_identity": lambda a, r: ("✓", GOOD, "Identity verified") if r.get("verified") else ("✗", BAD, "Identity check failed"),
    "get_loan_details": lambda a, r: ("i", MUTED, "Loan details shared after verification") if r.get("success") else ("✗", BAD, "Blocked: not verified"),
    "get_payment_options": lambda a, r: ("i", MUTED, "Payment options looked up") if r.get("success") else ("✗", BAD, "Blocked: not verified"),
    "record_promise_to_pay": lambda a, r: ("✓", GOOD, f"PTP accepted: {r.get('status_saved', '')}") if r.get("success") else ("✗", BAD, "PTP rejected: " + str(r.get("message", ""))),
    "promise_withdrawn": lambda a, r: ("!", WARN, "Promise taken back by the customer, removed"),
    "send_payment_link": lambda a, r: ("✓", GOOD, f"Payment link sent by {a.get('channel', 'sms')} (simulated)"),
    "schedule_callback": lambda a, r: ("✓", GOOD, f"Callback set for {a.get('callback_time')}") if r.get("success") else ("✗", BAD, "Callback rejected: " + str(r.get("message", ""))),
    "record_dispute": lambda a, r: ("!", WARN, "Dispute logged: " + str(a.get("reason", ""))),
    "request_human_agent": lambda a, r: ("!", WARN, "Escalated to a human: " + str(a.get("reason", ""))),
    "escalate_to_strategy_expert": lambda a, r: ("!", WARN, "Forwarded to the Customer Strategy expert"),
    "mark_do_not_call": lambda a, r: ("⛔", BAD, "Added to the do-not-call list"),
    "end_call": lambda a, r: ("■", MUTED, "Call closed: " + str(a.get("outcome", "")).replace("_", " ")),
}


def _mode_color(pair: tuple[str, str]) -> str:
    return pair[1] if ctk.get_appearance_mode() == "Dark" else pair[0]


def _tone(outcome: Optional[str]) -> str:
    """good / warn / bad / neutral for a call outcome, used to colour status pills."""
    color = OUTCOME_TONE.get(outcome or "")
    return {GOOD: "good", WARN: "warn", BAD: "bad"}.get(color, "neutral") if color else "neutral"


def _pill(master: tk.Misc, text: str, tone: str, wrap: int = 230) -> ctk.CTkLabel:
    """A small rounded status label: green for a promise, amber for escalations, red for refusals."""
    fg = {"good": GOOD, "warn": WARN, "bad": BAD, "accent": ACCENT}.get(tone, MUTED)
    return ctk.CTkLabel(master, text=text, fg_color=SOFT.get(tone, SOFT["neutral"]), text_color=fg, corner_radius=8,
                        font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold"), wraplength=wrap, justify="left", anchor="w",
                        padx=8, pady=2)


def _duration(seconds: float) -> str:
    seconds = int(seconds or 0)
    return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _load_avatar(master: tk.Misc, gender: str) -> Optional[tk.PhotoImage]:
    """The caller's round picture, or None if the file is missing (a letter avatar is drawn instead)."""
    path = avatar_path(gender)
    if path is None:
        return None
    try:
        return tk.PhotoImage(master=master, file=str(path))
    except tk.TclError:
        return None


def _set_window_icon(window: tk.Misc) -> None:
    """customtkinter installs its own icon a moment after a window opens, so ours goes on after that."""
    path = icon_path()
    if path is None:
        return

    def apply() -> None:
        try:
            if window.winfo_exists():
                window.iconbitmap(str(path))   # type: ignore[attr-defined]
        except tk.TclError:
            pass

    window.after(300, apply)


class IncomingCallWindow(ctk.CTkToplevel):
    """What the customer sees: the phone is ringing, with the caller's picture. Accept or Decline."""

    PICTURE = 132   # px, the size of the avatar files

    def __init__(self, app: "App", caller: str, company: str, gender: str, timeout: float):
        super().__init__(app)
        self.app = app
        self.title("Incoming call")
        self.geometry("360x480")
        self.resizable(False, False)
        self.attributes("-topmost", True)
        self.protocol("WM_DELETE_WINDOW", self.decline)
        self.remaining = int(timeout)
        self._ring_phase = 0
        _set_window_icon(self)

        ctk.CTkLabel(self, text="Incoming call", text_color=MUTED, font=ctk.CTkFont(size=14)).pack(pady=(24, 4))
        size = self.PICTURE + 28
        self.avatar = tk.Canvas(self, width=size, height=size, highlightthickness=0,
                                bg=BG[0])
        self._size = size
        self._picture = _load_avatar(self, gender)
        self._draw_avatar(caller)
        self.avatar.pack(pady=6)
        ctk.CTkLabel(self, text=caller, font=ctk.CTkFont(size=26, weight="bold")).pack(pady=(6, 0))
        ctk.CTkLabel(self, text=f"{company}  ·  Loan collection call", text_color=MUTED).pack()
        self.countdown = ctk.CTkLabel(self, text="", text_color=MUTED)
        self.countdown.pack(pady=(14, 0))

        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(pady=26)
        ctk.CTkButton(row, text="Decline", width=130, height=48, corner_radius=24, fg_color=DANGER,
                      hover_color=DANGER_HOVER, text_color="white", font=ctk.CTkFont(size=16, weight="bold"),
                      command=self.decline).grid(row=0, column=0, padx=10)
        ctk.CTkButton(row, text="Accept", width=130, height=48, corner_radius=24, fg_color=_mode_color(GOOD),
                      hover_color="#6ff0c0", text_color="#04121a", font=ctk.CTkFont(size=16, weight="bold"),
                      command=self.accept).grid(row=0, column=1, padx=10)
        ctk.CTkLabel(self, text="You are the customer. Accept to start talking.", text_color=MUTED,
                     font=ctk.CTkFont(size=12)).pack()
        self._tick()
        self.after(150, self.focus_force)

    def _draw_avatar(self, caller: str) -> None:
        """The caller's picture inside a ring that pulses while the phone rings."""
        self.avatar.delete("all")
        mid = self._size / 2
        pulse = self._ring_phase % 2
        outer = mid - 2 - (0 if pulse else 6)
        self.avatar.create_oval(mid - outer, mid - outer, mid + outer, mid + outer,
                                outline=_mode_color(GOOD), width=3 if pulse else 2)
        if self._picture is not None:
            self.avatar.create_image(mid, mid, image=self._picture)
        else:   # no picture file: a letter on a coloured disc
            r = self.PICTURE / 2
            self.avatar.create_oval(mid - r, mid - r, mid + r, mid + r, fill=_mode_color(ACCENT), outline="")
            self.avatar.create_text(mid, mid, text=caller[:1].upper(), fill="white", font=("Segoe UI", 44, "bold"))
        self._caller = caller

    def _tick(self) -> None:
        if not self.winfo_exists():
            return
        self.countdown.configure(text=f"Ringing… {max(self.remaining, 0)}s")
        self._ring_phase += 1
        self._draw_avatar(self._caller)
        self.remaining -= 1
        if self.remaining >= 0:
            self.after(1000, self._tick)

    def accept(self) -> None:
        self.app.engine.accept()
        self.app.set_state("Connecting…", "")
        self.destroy()

    def decline(self) -> None:
        self.app.engine.decline()
        self.destroy()


class PhoneLinkWindow(ctk.CTkToplevel):
    """The link (and its QR code) to join the call from your own phone, whether a phone is on it, and the firewall."""

    def __init__(self, app: "App", url: str, port: int, admin_url: str = "", admin_password: str = ""):
        super().__init__(app)
        self.app, self.url, self.admin_url, self.admin_password = app, url, admin_url, admin_password
        self.title("Join from your phone")
        self.geometry("470x840" if admin_url else "470x720")
        self.attributes("-topmost", True)
        _set_window_icon(self)
        self._advice: "queue.Queue[str]" = queue.Queue()

        ctk.CTkLabel(self, text="Join the call from your phone", font=ctk.CTkFont(size=18, weight="bold")).pack(
            anchor="w", padx=20, pady=(16, 2))
        ctk.CTkLabel(self, text=(
            "1. Put the phone on the same Wi-Fi as this PC.\n"
            "2. Scan the code with the phone's camera, or type the link.\n"
            "3. The browser warns that the connection is not private: the certificate was made on this PC. "
            "Tap Advanced > Proceed (Android) or Show details > visit this website (iPhone). Only the first time.\n"
            "4. Tap Join and allow the microphone. Then press Trigger call here: the phone rings. "
            "Turn the camera on from the phone if you like; " + (
                "it is recorded with the call (setting: record_customer_camera)." if app.cfg.calling.record_customer_camera
                else "nothing it sees is recorded.")),
            text_color=MUTED, wraplength=420, justify="left").pack(anchor="w", padx=20)
        picture = qr_picture(url)
        if picture is not None:
            self._qr = ctk.CTkImage(light_image=picture, dark_image=picture, size=(230, 230))
            ctk.CTkLabel(self, image=self._qr, text="").pack(pady=(12, 6))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=(6, 0))
        entry = ctk.CTkEntry(row, font=ctk.CTkFont(size=14))
        entry.insert(0, url)
        entry.configure(state="readonly")
        entry.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="Copy", width=70, command=self._copy).pack(side="left", padx=(8, 0))
        if ".ts.net/" in url:
            ctk.CTkLabel(self, text="Public link: works from any network, no certificate warning. Keep it private.",
                         text_color=MUTED, wraplength=420, justify="left").pack(anchor="w", padx=20, pady=(4, 0))
        if admin_url:
            ctk.CTkLabel(self, text="Control panel (edit customers, start calls). Keep this link to yourself:",
                         text_color=MUTED, wraplength=420, justify="left").pack(anchor="w", padx=20, pady=(10, 0))
            row2 = ctk.CTkFrame(self, fg_color="transparent")
            row2.pack(fill="x", padx=20, pady=(4, 0))
            admin_entry = ctk.CTkEntry(row2, font=ctk.CTkFont(size=12))
            admin_entry.insert(0, admin_url)
            admin_entry.configure(state="readonly")
            admin_entry.pack(side="left", fill="x", expand=True)
            ctk.CTkButton(row2, text="Copy", width=70, command=self._copy_admin).pack(side="left", padx=(8, 0))
            if admin_password:
                row3 = ctk.CTkFrame(self, fg_color="transparent")
                row3.pack(fill="x", padx=20, pady=(4, 0))
                ctk.CTkLabel(row3, text="Password:", text_color=MUTED).pack(side="left")
                pw = ctk.CTkEntry(row3, font=ctk.CTkFont(size=12), width=180)
                pw.insert(0, admin_password)
                pw.configure(state="readonly")
                pw.pack(side="left", padx=(8, 0))
                ctk.CTkButton(row3, text="Copy", width=70,
                              command=lambda: (self.clipboard_clear(), self.clipboard_append(self.admin_password))
                              ).pack(side="left", padx=(8, 0))
        self.status = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.status.pack(anchor="w", padx=20, pady=(12, 0))
        self.firewall = ctk.CTkTextbox(self, height=110, wrap="word", font=ctk.CTkFont(size=12))
        self.firewall.insert("end", "Checking Windows Firewall…")
        self.firewall.configure(state="disabled")
        self.firewall.pack(fill="x", padx=20, pady=(8, 0))
        ctk.CTkButton(self, text="Close", width=100, fg_color="transparent", border_width=1, text_color=MUTED,
                      command=self.destroy).pack(pady=12)
        threading.Thread(target=lambda: self._advice.put(firewall_advice(port)), daemon=True).start()
        self._tick()

    def _copy(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.url)

    def _copy_admin(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.admin_url)

    def _tick(self) -> None:
        if not self.winfo_exists():
            return
        engine = self.app.engine
        if engine.phone_connected():
            self.status.configure(text=f"●  Phone joined: {engine.phone_link.device}", text_color=_mode_color(GOOD))
        else:
            self.status.configure(text="●  No phone yet", text_color=_mode_color(WARN))
        try:
            advice = self._advice.get_nowait()
            self.firewall.configure(state="normal")
            self.firewall.delete("1.0", "end")
            self.firewall.insert("end", advice or "Windows Firewall lets the phone in.")
            self.firewall.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(700, self._tick)


class SetupWindow(ctk.CTkToplevel):
    """Shows which models are missing and downloads them when the user presses the button."""

    def __init__(self, app: "App"):
        super().__init__(app)
        self.app = app
        self.title("Set up models")
        self.geometry("560x430")
        self.attributes("-topmost", True)
        self._events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._busy = False

        ctk.CTkLabel(self, text="Models for fully local calls", font=ctk.CTkFont(size=18, weight="bold")).pack(
            anchor="w", padx=20, pady=(18, 2))
        ctk.CTkLabel(self, text="Everything runs on this computer. Downloads happen once, only when you press "
                                "the button below.", text_color=MUTED, wraplength=500, justify="left").pack(
            anchor="w", padx=20)
        self.list_box = ctk.CTkTextbox(self, height=170, wrap="word")
        self.list_box.pack(fill="x", padx=20, pady=12)
        self.bar = ctk.CTkProgressBar(self)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=20)
        self.label = ctk.CTkLabel(self, text="Checking what is installed…", text_color=MUTED, wraplength=500,
                                  justify="left")
        self.label.pack(anchor="w", padx=20, pady=6)
        self.button = ctk.CTkButton(self, text="Download missing models", command=self.start, state="disabled")
        self.button.pack(pady=8)
        threading.Thread(target=self._scan, daemon=True).start()
        self.after(100, self._poll)

    def _scan(self) -> None:
        try:
            self._events.put(("items", setup_models.pending_items(self.app.runtime.config)))
        except Exception as exc:
            self._events.put(("error", str(exc)))

    def start(self) -> None:
        if self._busy:
            return
        self._busy = True
        self.button.configure(state="disabled")
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            setup_models.run_setup(
                self.app.runtime.config, lambda text, frac: self._events.put(("progress", (text, frac)))
            )
            self._events.put(("done", None))
        except Exception as exc:
            self._events.put(("error", str(exc)))

    def _poll(self) -> None:
        if not self.winfo_exists():
            return
        try:
            while True:
                kind, value = self._events.get_nowait()
                if kind == "items":
                    self.list_box.configure(state="normal")
                    self.list_box.delete("1.0", "end")
                    for item in value:
                        mark = "✓ installed" if item.present else f"○ missing, {item.size}"
                        self.list_box.insert("end", f"{item.label}\n    {mark}  ·  from {item.source}\n")
                    self.list_box.configure(state="disabled")
                    missing = [i for i in value if not i.present]
                    self.label.configure(text="Everything is installed." if not missing
                                         else f"{len(missing)} item(s) to download.")
                    self.button.configure(state="normal" if missing else "disabled")
                elif kind == "progress":
                    text, frac = value
                    self.label.configure(text=text)
                    if frac is None:
                        self.bar.configure(mode="indeterminate")
                        self.bar.start()
                    else:
                        self.bar.stop()
                        self.bar.configure(mode="determinate")
                        self.bar.set(frac)
                elif kind == "done":
                    self.bar.stop()
                    self.bar.configure(mode="determinate")
                    self.bar.set(1)
                    self.label.configure(text="All models are ready. Loading them now…")
                    self._busy = False
                    self.app.reload_models()
                elif kind == "error":
                    self.bar.stop()
                    self.label.configure(text="Problem: " + value, text_color=_mode_color(BAD))
                    self._busy = False
                    self.button.configure(state="normal")
        except queue.Empty:
            pass
        self.after(120, self._poll)


def _futuristic_theme() -> None:
    """Every standard widget in the app's own colours, in one place."""
    theme = ctk.ThemeManager.theme
    theme["CTk"].update(fg_color=BG)
    theme["CTkToplevel"].update(fg_color=BG)
    theme["CTkFrame"].update(fg_color=PANEL, top_fg_color=PANEL, border_color=LINE, corner_radius=14)
    theme["CTkButton"].update(fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=ON_ACCENT, border_color=LINE, corner_radius=10)
    theme["CTkLabel"].update(text_color=TEXT)
    theme["CTkEntry"].update(fg_color=CARD, border_color=LINE, text_color=TEXT, placeholder_text_color=MUTED, corner_radius=10,
                             border_width=1)
    theme["CTkTextbox"].update(fg_color=CARD, border_color=LINE, text_color=TEXT, corner_radius=12,
                               scrollbar_button_color=LINE, scrollbar_button_hover_color=MUTED)
    theme["CTkOptionMenu"].update(fg_color=CARD, button_color=CARD, button_hover_color=CARD_HOVER, text_color=TEXT, corner_radius=10)
    theme["DropdownMenu"].update(fg_color=CARD, hover_color=CARD_HOVER, text_color=TEXT)
    theme["CTkSwitch"].update(fg_color=LINE, progress_color=ACCENT, button_color=TEXT, button_hover_color=TEXT, text_color=TEXT)
    theme["CTkProgressBar"].update(fg_color=LINE, progress_color=ACCENT)
    theme["CTkSegmentedButton"].update(fg_color=CARD, selected_color=ACCENT_SOFT, selected_hover_color=ACCENT_SOFT,
                                       unselected_color=CARD, unselected_hover_color=CARD_HOVER, text_color=TEXT)
    theme["CTkScrollbar"].update(button_color=LINE, button_hover_color=MUTED)
    theme["CTkScrollableFrame"].update(label_fg_color=CARD)


def _mix(a: str, b: str, t: float) -> str:
    """A colour t of the way from a to b: the canvas has no transparency, so glows are mixed with the background."""
    pa, pb = ([int(c[k:k + 2], 16) for k in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


class App(ctk.CTk):
    ORB = 188   # px, the canvas that shows the caller's picture inside a ring that follows the voice

    def __init__(self, engine: Engine):
        super().__init__()
        self.engine = engine
        self.runtime = engine.rt
        self.cfg = engine.rt.config
        self.status: dict[str, Any] = {"ready": False, "loading": ["models"], "problems": []}
        self.in_call = False
        self.current_id: Optional[str] = None
        self.incoming: Optional[IncomingCallWindow] = None
        self._last_bot_turn: Optional[int] = None
        self._recording_dir: Optional[str] = None
        self._result_shown = False
        self._phase = "idle"
        self._state, self._spin = "", 0.0
        self._levels = [0.0] * 48
        self._bubbles: list[ctk.CTkLabel] = []
        self.fields: dict[str, ctk.CTkEntry] = {}
        self._entry_border = None

        ctk.set_appearance_mode("dark")
        _futuristic_theme()
        self.configure(fg_color=BG)
        self.title("Collections Voice Agent")
        self._fit_to_screen()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        _set_window_icon(self)
        self._avatar: Optional[tk.PhotoImage] = None   # the caller's picture, loaded when a call starts
        self._video_photo: Any = None
        self._vcam: Optional[VirtualCamera] = None
        self._video_shown = False
        self._video_last: Any = None
        self._video_t0 = 0.0
        self._connection = Connection(enabled=False)

        self._build_header()
        self._build_body()
        self.refresh_customers()
        self.refresh_history()
        self.new_customer()
        self.after(40, self._poll_events)
        self.after(60, self._animate)
        if self.cfg.models.video.phone_autostart:
            self.after(1500, self._autostart_phone_link)
        self.transcript.bind("<Configure>", lambda _e: self._later_rewrap(), add="+")
        self.after(80, self._video_tick)
        self.after(500, self.engine.request_status)
        self.after(5000, self._status_loop)

    # ------------------------------------------------------------------ layout

    def _fit_to_screen(self) -> None:
        """Open centred, and never taller or wider than the screen (the old fixed 1280x800 ran under the taskbar
        on a 1080p laptop at 125% scaling, which hid the Trigger call button)."""
        scale = ctk.ScalingTracker.get_window_scaling(self)
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        width = max(900, min(1280, int(screen_w / scale) - 60))
        height = max(600, min(800, int(screen_h / scale) - 130))   # room for the title bar and the taskbar
        left = max(0, int((screen_w - width * scale) / 2))
        top = max(0, int((screen_h - height * scale) / 2) - 24)
        self.geometry(f"{width}x{height}+{left}+{top}")
        self.minsize(min(1100, width), min(640, height))

    def _build_header(self) -> None:
        bar = ctk.CTkFrame(self, corner_radius=0, fg_color=PANEL)
        bar.pack(fill="x")
        mark = tk.Canvas(bar, width=30, height=30, highlightthickness=0, bg=PANEL[0])
        for r, color in ((14, _mix(PANEL[0], ACCENT[0], 0.35)), (9, ACCENT[0])):
            mark.create_oval(15 - r, 15 - r, 15 + r, 15 + r, outline=color, width=2)
        mark.create_oval(11, 11, 19, 19, fill=ACCENT[0], outline="")
        mark.pack(side="left", padx=(18, 0), pady=12)
        self.title_label = ctk.CTkLabel(bar, text=f"{self.cfg.company.name}  ·  Voice AI",
                                        font=ctk.CTkFont(family=HEAD_FONT, size=20, weight="bold"))
        self.title_label.pack(side="left", padx=12, pady=12)
        self.status_label = ctk.CTkLabel(bar, text="Checking…", text_color=MUTED, fg_color=CARD, corner_radius=12, padx=12, pady=3)
        self.status_label.pack(side="left", padx=6)
        ctk.CTkButton(bar, text="Reset demo data", width=120, fg_color="transparent", border_width=1,
                      text_color=MUTED, command=self.reset_demo).pack(side="right", padx=(6, 16))
        ctk.CTkButton(bar, text="Set up models…", width=120, fg_color="transparent", border_width=1,
                      text_color=MUTED, command=lambda: SetupWindow(self)).pack(side="right", padx=6)
        ctk.CTkButton(bar, text="Recordings", width=100, fg_color="transparent", border_width=1,
                      text_color=MUTED, command=self.open_recordings).pack(side="right", padx=6)
        self.agent_picker = ctk.CTkSegmentedButton(bar, values=self._agent_labels(), command=self.on_agent_change)
        self.agent_picker.set(self._agent_label(self.cfg.company.agent_gender))
        self.agent_picker.pack(side="right", padx=10)
        ctk.CTkLabel(bar, text="Agent:", text_color=MUTED).pack(side="right")
        self.glow = tk.Canvas(self, height=2, highlightthickness=0, bg=LINE[0])
        self.glow.pack(fill="x")
        self.banner = ctk.CTkLabel(self, text="", text_color=_mode_color(WARN), justify="left", anchor="w",
                                   wraplength=1200)

    def _agent_labels(self) -> list[str]:
        names = self.cfg.company.agent_names
        return [f"{names['male']} (male)", f"{names['female']} (female)"]

    def _agent_label(self, gender: str) -> str:
        return self._agent_labels()[0 if gender == "male" else 1]

    def _build_body(self) -> None:
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # left: customers
        left = ctk.CTkFrame(body, width=290, border_width=1)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        left.grid_propagate(False)
        ctk.CTkLabel(left, text="CUSTOMERS", text_color=MUTED, font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold")).pack(
            anchor="w", padx=14, pady=(12, 4))
        ctk.CTkButton(left, text="+  New customer", command=self.new_customer).pack(fill="x", padx=12, pady=(0, 8))
        self.cust_list = ctk.CTkScrollableFrame(left, fg_color="transparent")
        self.cust_list.pack(fill="both", expand=True, padx=4, pady=(0, 8))

        # centre: form / call
        self.center = ctk.CTkFrame(body, border_width=1)
        self.center.grid(row=0, column=1, sticky="nsew")
        self._build_form_view()
        self._build_call_view()
        self.form_view.pack(fill="both", expand=True)

        # right: actions + history
        right = ctk.CTkFrame(body, width=330, border_width=1)
        right.grid(row=0, column=2, sticky="ns", padx=(12, 0))
        right.grid_propagate(False)
        ctk.CTkLabel(right, text="WHAT THE AGENT DID", text_color=MUTED,
                     font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold")).pack(anchor="w", padx=14, pady=(12, 4))
        self.actions_box = ctk.CTkTextbox(right, height=220, wrap="word", state="disabled", fg_color=CARD,
                                          font=ctk.CTkFont(size=13))
        self.actions_box.pack(fill="x", padx=12)
        self.actions_box._textbox.configure(spacing1=3, spacing3=3)
        self._actions_placeholder()
        ctk.CTkLabel(right, text="RECENT CALLS", text_color=MUTED, font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold")).pack(
            anchor="w", padx=14, pady=(14, 4))
        self.history_list = ctk.CTkScrollableFrame(right, fg_color="transparent")
        self.history_list.pack(fill="both", expand=True, padx=4, pady=(0, 8))

    def _build_form_view(self) -> None:
        self.form_view = ctk.CTkFrame(self.center, fg_color="transparent")
        # The buttons are packed first, at the bottom, so a short window shortens the form (which scrolls)
        # instead of pushing the buttons off the screen.
        buttons = ctk.CTkFrame(self.form_view, fg_color="transparent")
        buttons.pack(side="bottom", fill="x", padx=16, pady=(4, 14))
        # Call settings are pinned above the buttons so they are always in view (the headphones switch used to sit
        # at the very bottom of the scrolling form, where nobody saw it).
        settings = ctk.CTkFrame(self.form_view, corner_radius=10, fg_color=CARD)
        settings.pack(side="bottom", fill="x", padx=16, pady=(4, 2))
        ctk.CTkLabel(settings, text="Call language", text_color=MUTED, font=ctk.CTkFont(size=12)).pack(
            side="left", padx=(12, 6), pady=10)
        self.lang_menu = ctk.CTkOptionMenu(settings, values=list(LANG_LABELS.values()), width=250,
                                           command=lambda _v: self._update_video_switch())
        self.lang_menu.pack(side="left", pady=10)
        self.phones_switch = ctk.CTkSwitch(settings, text="I'm wearing headphones (you can interrupt)")
        self.phones_switch.pack(side="left", padx=18, pady=10)
        video_row = ctk.CTkFrame(self.form_view, corner_radius=10, fg_color=CARD)
        video_row.pack(side="bottom", fill="x", padx=16, pady=(4, 2))
        self.video_switch = ctk.CTkSwitch(video_row, text="Video call", command=self._on_video_switch)
        self.video_switch.pack(side="left", padx=12, pady=8)
        self.video_hint = ctk.CTkLabel(video_row, text="", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.video_hint.pack(side="left", padx=6)
        self.wa_switch = ctk.CTkSwitch(video_row, text="WhatsApp demo", command=self._on_whatsapp_switch)
        self.wa_switch.pack(side="right", padx=12, pady=8)
        self.phone_link_btn = ctk.CTkButton(video_row, text="Link…", width=56, height=28, fg_color="transparent",
                                            border_width=1, text_color=MUTED, command=self._show_phone_link)
        self.phone_switch = ctk.CTkSwitch(video_row, text="Join from phone", command=self._on_phone_switch)
        self.phone_switch.pack(side="right", padx=(12, 0), pady=8)
        self._phone_window: Optional[PhoneLinkWindow] = None
        scroll = ctk.CTkScrollableFrame(self.form_view, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=6, pady=6)
        scroll.grid_columnconfigure((0, 1), weight=1, uniform="cols")

        ctk.CTkLabel(scroll, text="Customer details", font=ctk.CTkFont(size=20, weight="bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 0))
        ctk.CTkLabel(scroll, text="Fill these in, then press Trigger call. A phone will ring on this screen. "
                                  "Accept it to talk as the customer.", text_color=MUTED, wraplength=640,
                     justify="left").grid(row=1, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 6))

        row = 2
        section = None
        col = 0
        security = self.cfg.calling.require_security_check
        for key, label, sec in FIELDS:
            if key in ("birth_year", "pincode") and not security:
                continue                     # no security question on the call: these would only confuse
            if sec != section:
                section, col = sec, 0
                row += 1 if row > 2 else 0
                ctk.CTkLabel(scroll, text=sec.upper(), text_color=MUTED,
                             font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold")).grid(
                    row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(14, 0))
                row += 1
            cell = ctk.CTkFrame(scroll, fg_color="transparent")
            cell.grid(row=row, column=col, sticky="ew", padx=10, pady=4)
            ctk.CTkLabel(cell, text=label, anchor="w").pack(fill="x")
            entry = ctk.CTkEntry(cell)
            entry.pack(fill="x")
            self.fields[key] = entry
            if self._entry_border is None:
                self._entry_border = entry.cget("border_color")
            if key == "due_date":
                entry.bind("<KeyRelease>", lambda _e: self._update_dpd())
            col += 1
            if col == 2:
                col, row = 0, row + 1
            if key == "due_date":   # days overdue sits beside the date, calculated for you
                self.dpd_label = ctk.CTkLabel(scroll, text="", text_color=MUTED)
        if col == 1:
            row += 1
        self.dpd_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=12)
        row += 1

        ctk.CTkLabel(scroll, text="ROLE-PLAY NOTES  (for you; the agent never sees them)", text_color=MUTED,
                     font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold")).grid(row=row, column=0, columnspan=2, sticky="w",
                                                                    padx=10, pady=(14, 0))
        row += 1
        self.notes_box = ctk.CTkTextbox(scroll, height=60, wrap="word")
        self.notes_box.grid(row=row, column=0, columnspan=2, sticky="ew", padx=10, pady=4)
        row += 1
        self.dnc_switch = ctk.CTkSwitch(scroll, text="On the do-not-call list (calls will be blocked)")
        self.dnc_switch.grid(row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(10, 0))
        row += 1
        self.demo_switch = ctk.CTkSwitch(scroll, text="Demo call: the agent says at the start that no real loan is involved")
        self.demo_switch.grid(row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(10, 0))
        row += 1

        ctk.CTkLabel(scroll, text="AUDIO DEVICES", text_color=MUTED, font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold")).grid(
            row=row, column=0, sticky="w", padx=10, pady=(16, 0))
        row += 1
        inputs, outputs = list_devices()
        self._in_map = {name: idx for idx, name in inputs}
        self._out_map = {name: idx for idx, name in outputs}
        self.mic_menu = ctk.CTkOptionMenu(scroll, values=["System default microphone"] + list(self._in_map))
        self.mic_menu.grid(row=row, column=0, sticky="ew", padx=10, pady=4)
        self.spk_menu = ctk.CTkOptionMenu(scroll, values=["System default speakers"] + list(self._out_map))
        self.spk_menu.grid(row=row, column=1, sticky="ew", padx=10, pady=4)
        row += 1

        self.form_error = ctk.CTkLabel(scroll, text="", text_color=_mode_color(BAD), wraplength=640, justify="left")
        self.form_error.grid(row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 0))
        row += 1

        self.trigger_btn =ctk.CTkButton(buttons, text="Trigger call", height=44, width=190,
                                         font=ctk.CTkFont(size=16, weight="bold"), command=self.on_trigger)
        self.trigger_btn.pack(side="right")
        ctk.CTkButton(buttons, text="Save customer", height=44, fg_color="transparent", border_width=1,
                      text_color=MUTED, command=self.on_save).pack(side="right", padx=8)
        self.delete_btn = ctk.CTkButton(buttons, text="Delete", height=44, fg_color="transparent", border_width=1,
                                        text_color=_mode_color(BAD), command=self.on_delete)
        self.delete_btn.pack(side="left")
        self.trigger_hint = ctk.CTkLabel(buttons, text="", text_color=MUTED)
        self.trigger_hint.pack(side="left", padx=14)

    def _build_call_view(self) -> None:
        self.call_view = ctk.CTkFrame(self.center, fg_color="transparent")
        # Compact header: the caller's picture beside the call details, so the conversation gets the room.
        head = ctk.CTkFrame(self.call_view, corner_radius=14, fg_color=CARD, border_width=1)
        head.pack(fill="x", padx=16, pady=(14, 6))
        self.orb = tk.Canvas(head, width=self.ORB, height=self.ORB, highlightthickness=0,
                             bg=_mode_color(CARD))
        self.orb.pack(side="left", padx=(8, 4), pady=4)
        info = self.call_info = ctk.CTkFrame(head, fg_color="transparent")
        info.pack(side="left", fill="both", expand=True, padx=(4, 16), pady=12)
        self.call_title = ctk.CTkLabel(info, text="", font=ctk.CTkFont(size=20, weight="bold"), anchor="w")
        self.call_title.pack(fill="x")
        self.call_sub = ctk.CTkLabel(info, text="", text_color=MUTED, anchor="w")
        self.call_sub.pack(fill="x")
        state_row = ctk.CTkFrame(info, fg_color="transparent")
        state_row.pack(fill="x", pady=(10, 0))
        self.state_label = ctk.CTkLabel(state_row, text="", font=ctk.CTkFont(size=14, weight="bold"),
                                        corner_radius=10, fg_color=SOFT["neutral"], padx=12, pady=4)
        self.state_label.pack(side="left")
        self.hint_label = ctk.CTkLabel(state_row, text="", text_color=MUTED)
        self.hint_label.pack(side="left", padx=10)
        self.controls = ctk.CTkFrame(info, fg_color="transparent")
        self.controls.pack(fill="x", pady=(12, 0))
        ctk.CTkLabel(self.controls, text="Your mic", text_color=MUTED, font=ctk.CTkFont(size=12)).pack(side="left")
        self.meter = ctk.CTkProgressBar(self.controls, width=150, height=8, progress_color=GOOD)
        self.meter.set(0)
        self.meter.pack(side="left", padx=(8, 18))
        self.mute_btn = ctk.CTkButton(self.controls, text="Mute", width=100, height=36, fg_color="transparent",
                                      border_width=1, text_color=TEXT, command=self.on_mute)
        self.mute_btn.pack(side="left", padx=(0, 8))
        self.hang_btn = ctk.CTkButton(self.controls, text="Hang up", width=130, height=36, fg_color=DANGER,
                                      hover_color=DANGER_HOVER, text_color="white", text_color_disabled="#f3c7c4",
                                      font=ctk.CTkFont(size=14, weight="bold"), command=self.on_hangup)
        self.hang_btn.pack(side="left")
        self.camera_btn = ctk.CTkButton(state_row, text="Turn on my camera", width=150, height=36, fg_color="transparent",
                                        border_width=1, text_color=TEXT, command=self.on_camera)
        self.result_card = ctk.CTkFrame(self.call_view, fg_color=ACCENT_SOFT)
        self.result_title = ctk.CTkLabel(self.result_card, text="", font=ctk.CTkFont(size=17, weight="bold"),
                                         anchor="w", justify="left", wraplength=620)
        self.result_title.pack(fill="x", padx=14, pady=(12, 0))
        self.result_body = ctk.CTkLabel(self.result_card, text="", anchor="w", justify="left", wraplength=620,
                                        text_color=MUTED)
        self.result_body.pack(fill="x", padx=14, pady=(2, 8))
        ctk.CTkButton(self.result_card, text="Back to customer details", command=self.back_to_form).pack(
            anchor="w", padx=14, pady=(0, 12))
        ctk.CTkLabel(self.call_view, text="CONVERSATION", text_color=MUTED,
                     font=ctk.CTkFont(family=HEAD_FONT, size=12, weight="bold")).pack(anchor="w", padx=20, pady=(6, 0))
        talk = self.talk = ctk.CTkFrame(self.call_view, fg_color="transparent")
        talk.pack(fill="both", expand=True, padx=16, pady=(4, 16))
        # The agent's video, beside the conversation. Only packed while there is something to show.
        self.video_view = tk.Canvas(talk, width=VIDEO_SIZE[0], height=VIDEO_SIZE[1], highlightthickness=0, bg="#101418")
        # A chat, like a messaging app: the agent's bubbles on the left, yours on the right.
        self.transcript = ctk.CTkScrollableFrame(talk, corner_radius=12, fg_color=CARD)
        self.transcript.pack(side="right", fill="both", expand=True)
        self._last_bubble: Optional[ctk.CTkLabel] = None
        self._draft_bubble: Optional[ctk.CTkFrame] = None

    # ----------------------------------------------------------------- customers

    def refresh_customers(self) -> None:
        for child in self.cust_list.winfo_children():
            child.destroy()
        for b in self.runtime.store.list():
            selected = b["id"] == self.current_id
            # A card per customer: name, loan line, and a coloured status pill that wraps instead of being cut off.
            card = ctk.CTkFrame(self.cust_list, corner_radius=10, fg_color=SOFT["accent"] if selected else CARD,
                                border_width=1, border_color=ACCENT if selected else LINE)
            card.pack(fill="x", pady=4, padx=2)
            ctk.CTkLabel(card, text=_clip(b["name"], 28), font=ctk.CTkFont(size=14, weight="bold"), anchor="w",
                         text_color=TEXT).pack(fill="x", padx=12, pady=(8, 0))
            ctk.CTkLabel(card, text=f"{b['loan_type']}  ·  {b['days_past_due']}d overdue", anchor="w",
                         justify="left", wraplength=175, text_color=MUTED, font=ctk.CTkFont(size=12)).pack(
                fill="x", padx=12)
            status = b.get("status_text") or "Not called yet"
            tone = _tone(b.get("status")) if b.get("status_text") else "neutral"
            if b.get("do_not_call"):
                status, tone = "Do not call", "bad"
            _pill(card, status, tone, wrap=190).pack(anchor="w", padx=10, pady=(4, 2))
            if b.get("next_follow_up") and not b.get("do_not_call"):
                ctk.CTkLabel(card, text=f"Follow up {b['next_follow_up']}", anchor="w", text_color=MUTED,
                             font=ctk.CTkFont(size=11)).pack(fill="x", padx=12)
            ctk.CTkFrame(card, height=6, fg_color="transparent").pack()
            self._make_clickable(card, lambda _e=None, rec=b: self.select_customer(rec))

    def _make_clickable(self, widget: tk.Misc, command) -> None:
        """Clicking anywhere on a card (or its labels) selects it, with a hand cursor and a hover colour."""
        normal = widget.cget("fg_color") if isinstance(widget, ctk.CTkFrame) else None

        def enter(_e=None) -> None:
            if normal == CARD:
                widget.configure(fg_color=CARD_HOVER)

        def leave(_e=None) -> None:
            if normal == CARD:
                widget.configure(fg_color=CARD)

        def bind_all(w: tk.Misc) -> None:
            w.bind("<Button-1>", command)
            w.bind("<Enter>", enter)
            w.bind("<Leave>", leave)
            try:
                w.configure(cursor="hand2")
            except (tk.TclError, ValueError):
                pass
            for child in w.winfo_children():
                bind_all(child)
        bind_all(widget)

    def select_customer(self, b: dict[str, Any]) -> None:
        if self.in_call:
            return
        self.back_to_form()
        self.current_id = b["id"]
        self.fill_form(b)
        self.refresh_customers()

    def new_customer(self) -> None:
        if self.in_call:
            return
        self.back_to_form()
        self.current_id = None
        self.fill_form({
            "name": "", "name_hi": "", "phone": "+91", "loan_id": f"LN-{date.today().year}-{random.randint(10000, 99999)}",
            "loan_type": "Personal Loan", "emi_amount": "", "late_fee": "", "total_outstanding": "",
            "due_date": (date.today() - timedelta(days=5)).isoformat(), "language": "auto",
            "verification": {"birth_year": "", "pincode": ""}, "tester_persona": "", "do_not_call": False,
        })
        self.refresh_customers()

    def fill_form(self, b: dict[str, Any]) -> None:
        values = {k: b.get(k, "") for k in self.fields}
        values["birth_year"] = b.get("verification", {}).get("birth_year", "")
        values["pincode"] = b.get("verification", {}).get("pincode", "")
        for key, entry in self.fields.items():
            entry.delete(0, "end")
            entry.insert(0, str(values.get(key, "")))
            entry.configure(border_color=self._entry_border)
        self.lang_menu.set(LANG_LABELS.get(b.get("language", "auto"), LANG_LABELS["auto"]))
        self._update_video_switch()
        self.notes_box.delete("1.0", "end")
        self.notes_box.insert("1.0", b.get("tester_persona", ""))
        (self.dnc_switch.select if b.get("do_not_call") else self.dnc_switch.deselect)()
        (self.demo_switch.select if b.get("demo") else self.demo_switch.deselect)()
        self.form_error.configure(text="")
        self.delete_btn.configure(state="normal" if b.get("id") else "disabled")
        self._update_dpd()

    def collect_form(self) -> dict[str, Any]:
        data = {key: entry.get() for key, entry in self.fields.items()}
        if "birth_year" not in self.fields:          # hidden (no security question): keep what is on file
            saved = (self.runtime.store.get(self.current_id) or {}) if self.current_id else {}
            data["birth_year"] = saved.get("verification", {}).get("birth_year", "")
            data["pincode"] = saved.get("verification", {}).get("pincode", "")
        data["language"] = LANG_BY_LABEL.get(self.lang_menu.get(), "auto")
        data["demo"] = bool(self.demo_switch.get())
        data["tester_persona"] = self.notes_box.get("1.0", "end").strip()
        return data

    def _update_dpd(self) -> None:
        try:
            days = max(0, (date.today() - date.fromisoformat(self.fields["due_date"].get().strip())).days)
            self.dpd_label.configure(text=f"Days overdue today: {days}  (worked out from the due date)")
        except ValueError:
            self.dpd_label.configure(text="")

    def show_errors(self, errors: dict[str, str]) -> None:
        for key, entry in self.fields.items():
            entry.configure(border_color=_mode_color(BAD) if key in errors else self._entry_border)
        self.form_error.configure(text="Please fix: " + "; ".join(errors.values()))

    def _save(self) -> Optional[dict[str, Any]]:
        clean, errors = validate_customer(self.collect_form(), self.cfg.calling.require_security_check)
        if errors:
            self.show_errors(errors)
            return None
        record = self.runtime.store.upsert(clean, self.current_id)
        self.runtime.store.update(record["id"], do_not_call=bool(self.dnc_switch.get()))
        self.current_id = record["id"]
        self.show_errors({})
        self.form_error.configure(text="")
        self.delete_btn.configure(state="normal")
        self.refresh_customers()
        return self.runtime.store.get(record["id"])

    def on_save(self) -> None:
        if self._save():
            self.form_error.configure(text="Saved.", text_color=_mode_color(GOOD))
            self.after(2000, lambda: self.form_error.configure(text="", text_color=_mode_color(BAD)))

    def on_delete(self) -> None:
        if self.current_id and messagebox.askyesno("Delete customer", "Delete this customer and their call status?"):
            self.runtime.store.delete(self.current_id)
            self.new_customer()

    # --------------------------------------------------------------------- calls

    def _remote_trigger(self) -> None:
        """"Call me now" on the phone (maybe from outside the home network): call the customer filled in here, with
        the switches as they are. Problems go back to the phone, never to a pop-up on a PC nobody may be watching."""
        tell = self.engine.phone_notice
        if self.in_call:
            return tell("A call is already in progress.")
        if not self.status.get("ready"):
            return tell("The app is still starting. Try again in a moment.")
        if self.engine.phone_link is None or not self.phone_switch.get():
            return tell("Join from phone is off on the PC.")
        record = self._save()
        if record is None:
            return tell("The customer form on the PC is incomplete, so there is nobody to call.")
        self._remote_call = True
        self._apply_call_settings()
        self.engine.phone = True
        self.engine.whatsapp = False
        if not self.engine.trigger_call(record["id"]):
            return tell("A call is already in progress.")
        tell(f"Calling you as {record.get('name') or 'the customer'}…")
        self.begin_call_view(record)

    def _apply_call_settings(self) -> None:
        self.engine.headphones = bool(self.phones_switch.get())
        self.engine.video_wanted = self._video_possible() and bool(self.video_switch.get())
        self.engine.input_device = self._in_map.get(self.mic_menu.get())
        self.engine.output_device = self._out_map.get(self.spk_menu.get())

    def on_trigger(self) -> None:
        if self.in_call or not self.status.get("ready"):
            return
        record = self._save()
        if record is None:
            return
        self._remote_call = False
        self.engine.headphones = bool(self.phones_switch.get())
        self.engine.video_wanted = self._video_possible() and bool(self.video_switch.get())
        self.engine.input_device = self._in_map.get(self.mic_menu.get())
        self.engine.output_device = self._out_map.get(self.spk_menu.get())
        self.engine.whatsapp = bool(self.wa_switch.get())
        self.engine.phone = bool(self.phone_switch.get()) and not self.engine.whatsapp
        if self.engine.phone and not self.engine.phone_connected():
            self._show_phone_link()
            url = self.engine.phone_link.share_url if self.engine.phone_link is not None else ""
            messagebox.showinfo("Join from phone", f"No phone has joined yet. Open this link on your phone and tap Join first:\n\n{url}")
            return
        if not self.engine.trigger_call(record["id"]):
            messagebox.showinfo("Busy", "A call is already in progress.")
            return
        self.begin_call_view(record)

    def begin_call_view(self, b: dict[str, Any]) -> None:
        self.in_call = True
        self._result_shown = False
        self._last_bot_turn = None
        self._draft_start = None
        self._recording_dir = None
        self._avatar = _load_avatar(self, self.cfg.company.agent_gender)
        self.form_view.pack_forget()
        self.call_view.pack(fill="both", expand=True)
        self.result_card.pack_forget()
        self.controls.pack(fill="x", pady=(12, 0))
        self.call_title.configure(text=f"Calling {b['name']}")
        self.call_sub.configure(text=f"{b['phone']}   ·   {b.get('loan_type', '')}   ·   agent: "
                                     f"{self.cfg.company.agent_name}")
        self.mute_btn.configure(text="Mute", state="disabled")
        self.hang_btn.configure(state="disabled")
        self.camera_btn.pack_forget()
        self.camera_btn.configure(text="Turn on my camera")
        self._connection = Connection(enabled=self.cfg.models.video.bad_connection)
        self._video_t0, self._video_last = time.monotonic(), None
        self._clear_chat()
        self._actions_placeholder()
        self.set_state("Calling…", "Waiting for the customer's phone to ring")
        self.trigger_btn.configure(state="disabled")

    def back_to_form(self) -> None:
        if self.in_call:
            return
        self.call_view.pack_forget()
        self.form_view.pack(fill="both", expand=True)
        self._update_trigger()

    def on_mute(self) -> None:
        muted = self.mute_btn.cget("text") == "Mute"
        self.mute_btn.configure(text="Unmute" if muted else "Mute")
        self.engine.set_muted(muted)

    # ------------------------------------------------------------------- video

    def _video_possible(self) -> bool:
        return self.engine.video_installed()

    def _update_video_switch(self) -> None:
        """Video calls work in every call language, and need the talking face loaded first."""
        if not self.engine.video_installed():
            self.video_switch.deselect()
            self.video_switch.configure(state="disabled")
            self.video_hint.configure(text="Not installed on this PC")
        elif not self._video_possible():
            self.video_switch.deselect()
            self.video_switch.configure(state="disabled")
            self.video_hint.configure(text="Video is unavailable")
        else:
            self.video_switch.configure(state="normal")
            video = self.engine.video
            self.video_hint.configure(text={
                "ready": "Ready", "loading": "Loading the face…", "error": "Video is unavailable, calls use voice",
            }.get(video.state, "The agent appears on video, marked as an AI") if self.video_switch.get()
                else "The agent appears on video, marked as an AI")

    def _autostart_phone_link(self) -> None:
        """models.video.phone_autostart: the phone link (and its public address) is on as soon as the app opens, so the
        links work without anyone switching it on after every restart. No pop-up: "Link…" shows it."""
        if self.phone_switch.get() or self.in_call:
            return
        self.phone_switch.select()
        if self.wa_switch.get():
            self.wa_switch.deselect()
        try:
            self.engine.start_phone_link()
        except Exception:
            logger.exception("The phone link could not start by itself")
            self.phone_switch.deselect()
            return
        self.phone_link_btn.pack(side="right", padx=(6, 0), pady=8, after=self.wa_switch)

    def _on_phone_switch(self) -> None:
        """Serve the join page, so that the customer's part is played from a phone (its microphone, speaker, camera)."""
        if not self.phone_switch.get():
            self.phone_link_btn.pack_forget()
            if self._phone_window is not None and self._phone_window.winfo_exists():
                self._phone_window.destroy()
            if not self.in_call:
                self.engine.stop_phone_link()
            return
        if self.wa_switch.get():
            self.wa_switch.deselect()
        try:
            self.engine.start_phone_link()
        except Exception as exc:
            logger.exception("The phone link could not start")
            self.phone_switch.deselect()
            messagebox.showwarning("Join from phone", f"The phone link could not start: {exc}")
            return
        self.phone_link_btn.pack(side="right", padx=(6, 0), pady=8, after=self.wa_switch)
        self._show_phone_link()

    def _show_phone_link(self) -> None:
        link = self.engine.phone_link
        if link is None:
            return
        if self._phone_window is not None and self._phone_window.winfo_exists():
            self._phone_window.lift()
            return
        self._phone_window = PhoneLinkWindow(self, link.share_url, link.port, link.admin_url,
                                             link.admin.password if link.admin is not None else "")

    def _on_whatsapp_switch(self) -> None:
        """Route this call through a WhatsApp call on this PC. The person must have agreed to an AI demo."""
        if not self.wa_switch.get():
            return
        if self.phone_switch.get():
            self.phone_switch.deselect()
            self._on_phone_switch()
        ok, missing = whatsapp_ready()
        if not ok:
            self.wa_switch.deselect()
            messagebox.showinfo("WhatsApp demo", missing)
        elif not messagebox.askyesno("WhatsApp demo", "Has this person agreed to a recorded demo call with an AI agent?\n\n"
                                     "Start the WhatsApp call yourself with CABLE Output as the microphone and the virtual camera "
                                     "as the camera. When they answer, press Trigger call here."):
            self.wa_switch.deselect()

    def _on_video_switch(self) -> None:
        if self.video_switch.get():
            self.engine.prepare_video()
        self._update_video_switch()

    def on_camera(self) -> None:
        on = not self.engine.camera_on
        self.engine.set_camera(on)
        self.camera_btn.configure(text="Turn off my camera" if self.engine.camera_on else "Turn on my camera")

    def _video_tick(self) -> None:
        try:
            self._draw_video()
        except Exception:                    # a bad frame must never take the window down
            logger.exception("Drawing the video failed")
        self.after(40, self._video_tick)

    def _draw_video(self) -> None:
        engine, audio = self.engine, self.engine.audio
        live = self.in_call and audio is not None and engine.video_live()
        if not live:
            if self._video_shown:
                self.video_view.pack_forget()
                self.camera_btn.pack_forget()
                self._video_shown = False
                self.orb.pack(side="left", padx=(8, 4), pady=4, before=self.call_info)
                self.after(60, self._rewrap_chat)
                if engine.camera_on:         # the call left English or ended: their camera goes off with the video
                    engine.set_camera(False)
                    self.camera_btn.configure(text="Turn on my camera")
            return
        if not self._video_shown:
            self.video_view.pack(side="left", padx=(0, 12), before=getattr(self.transcript, "_parent_frame", self.transcript))
            self.orb.pack_forget()               # the face on video takes the place of the picture
            if self.cfg.models.video.camera_cues and not engine.phone:      # on the phone, its own button decides
                self.camera_btn.pack(side="right", padx=(8, 0))
            self._video_shown, self._video_drawn = True, None
        now = time.monotonic()
        level, frozen = self._connection.at(now - self._video_t0)
        data = engine.video.speaking_frame(audio.played_samples()) or engine.video.idle_frame(now)
        if data is None:
            return
        # A bad connection also drops frames; a frozen one keeps the last.
        if frozen or (level > 0.5 and int(now * 25) % 3):
            data = self._video_last or data
        frame = Image.open(io.BytesIO(data)).convert("RGB")
        self._video_last = data
        picture = call_picture(frame, level)
        if engine.whatsapp:
            self._show_on_virtual_camera(picture)
        if engine.phone and (data is not getattr(self, "_phone_sent", None) or level > 0.05):
            self._phone_sent = data
            engine.phone_picture(picture)
        engine.record_frame(picture.copy())      # before the customer's own picture is put in the corner
        mine = engine.video.self_view if engine.camera_on else None
        if mine:
            small = Image.open(io.BytesIO(mine)).convert("RGB")
            small.thumbnail((112, 112))           # a phone camera is upright, a webcam is wide
            picture.paste(small, (picture.width - small.width - 10, 10))
        size = self._video_size()
        if size != getattr(self, "_video_drawn", None):
            self._video_drawn = size
            self.video_view.configure(width=size[0], height=size[1])
            self.after(60, self._rewrap_chat)
        self._video_photo = ImageTk.PhotoImage(picture if size == picture.size else picture.resize(size, Image.Resampling.BILINEAR))
        self.video_view.delete("all")
        self.video_view.create_image(0, 0, anchor="nw", image=self._video_photo)

    def _show_on_virtual_camera(self, picture: Any) -> None:
        if self._vcam is None:
            self._vcam = VirtualCamera()
            if not self._vcam.open():
                self.add_action("!", WARN, "No virtual camera, so WhatsApp sees no picture: " + self._vcam.error[:120])
        self._vcam.show(picture)

    def _video_size(self) -> tuple[int, int]:
        """As big as fits. The whole picture is always on screen, because the AI label is at its bottom edge."""
        room_h = self.talk.winfo_height()
        room_w = int(self.talk.winfo_width() * 0.55)
        scale = min(1.0, max(0.3, room_h / VIDEO_SIZE[1]), max(0.3, room_w / VIDEO_SIZE[0])) if room_h > 50 else 1.0
        return int(VIDEO_SIZE[0] * scale), int(VIDEO_SIZE[1] * scale)

    def on_hangup(self) -> None:
        self.hang_btn.configure(state="disabled")
        self.engine.hangup()

    _STATE_TONE = {"Listening": "good", "Agent speaking": "accent", "Thinking…": "think", "Ringing…": "warn",
                   "Calling…": "warn", "Connected": "accent", "Call ended": "neutral"}

    def set_state(self, state: str, hint: Optional[str] = None) -> None:
        tone = self._STATE_TONE.get(state, "neutral")
        fg = {"good": GOOD, "warn": WARN, "accent": ACCENT, "think": VIOLET}.get(tone, MUTED)
        self.state_label.configure(text=f"●  {state}", fg_color=SOFT.get(tone, SOFT["neutral"]), text_color=fg)
        self._state = state
        if hint is not None:
            self.hint_label.configure(text=hint)

    # ----------------------------------------------------------------- text boxes

    @staticmethod
    def _clear(box: ctk.CTkTextbox) -> None:
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.configure(state="disabled")

    def _append(self, box: ctk.CTkTextbox, text: str, tag: Optional[str] = None) -> None:
        box.configure(state="normal")
        box._textbox.insert("end", text, tag) if tag else box._textbox.insert("end", text)
        box.configure(state="disabled")
        box._textbox.see("end")

    def _clear_chat(self) -> None:
        for child in self.transcript.winfo_children():
            child.destroy()
        self._last_bubble = None
        self._draft_bubble = None

    def _bubble(self, role: str, text: str, draft: bool = False) -> tuple[ctk.CTkFrame, ctk.CTkLabel]:
        """One chat bubble. The agent's sit on the left in blue, yours on the right in green, each with a name."""
        mine = role != "bot"
        row = ctk.CTkFrame(self.transcript, fg_color="transparent")
        row.pack(fill="x", pady=(6, 0), padx=6)
        who = "You" if mine else self.cfg.company.agent_name
        ctk.CTkLabel(row, text=who, text_color=GOOD if mine else ACCENT, font=ctk.CTkFont(size=11, weight="bold"),
                     ).pack(anchor="e" if mine else "w", padx=10)
        box = ctk.CTkFrame(row, corner_radius=14, fg_color=BUBBLE_ME if mine else BUBBLE_BOT)
        box.pack(anchor="e" if mine else "w", padx=(80, 4) if mine else (4, 80))
        width = self._bubble_width()
        label = ctk.CTkLabel(box, text=text + (" …" if draft else ""), wraplength=width, justify="left",
                             anchor="w", font=ctk.CTkFont(size=14, slant="italic" if draft else "roman"),
                             text_color=MUTED if draft else TEXT)
        label.pack(padx=14, pady=8)
        self._bubbles = [x for x in self._bubbles if x.winfo_exists()] + [label]
        self._scroll_chat()
        return row, label

    def _bubble_width(self) -> int:
        """In the units wraplength uses, which customtkinter scales for the screen."""
        inner = self.transcript.winfo_width() / ctk.ScalingTracker.get_window_scaling(self)
        return max(120, int(inner - 135)) if inner < 520 else min(560, int(inner * 0.66))

    def _later_rewrap(self) -> None:
        if getattr(self, "_rewrap_job", None) is not None:
            self.after_cancel(self._rewrap_job)
        self._rewrap_job = self.after(120, self._rewrap_chat)

    def _rewrap_chat(self) -> None:
        self._rewrap_job = None
        for label in self._bubbles:
            if label.winfo_exists():
                label.configure(wraplength=self._bubble_width())
        self._scroll_chat()

    def _scroll_chat(self) -> None:
        def go() -> None:
            try:
                self.transcript._parent_canvas.yview_moveto(1.0)
            except (AttributeError, tk.TclError):
                pass
        self.after(30, go)

    def _drop_draft(self) -> None:
        if getattr(self, "_draft_bubble", None) is not None:
            self._draft_bubble.destroy()
            self._draft_bubble = None

    def add_draft(self, text: str) -> None:
        """What the customer said so far, shown greyed out the moment they pause; the final line replaces it."""
        self._drop_draft()
        self._draft_bubble, _label = self._bubble("user", text, draft=True)
        self._last_bot_turn = None

    def add_line(self, role: str, text: str, turn: Optional[int]) -> None:
        self._drop_draft()       # the final line replaces the draft; a draft nobody confirmed never lingers
        if role == "bot" and turn is not None and turn == self._last_bot_turn and self._last_bubble is not None:
            self._last_bubble.configure(text=self._last_bubble.cget("text") + " " + text)   # same turn, same bubble
            self._scroll_chat()
        else:
            _row, self._last_bubble = self._bubble(role, text)
        self._last_bot_turn = turn if role == "bot" else None

    def _actions_placeholder(self) -> None:
        self._clear(self.actions_box)
        self.actions_box._textbox.tag_config("placeholder", foreground=_mode_color(MUTED))
        self._append(self.actions_box, "During a call, every step the agent takes shows up here: consent, loan "
                                       "details, promises, payment links, escalations.", "placeholder")
        self._actions_empty = True

    def add_action(self, icon: str, color: tuple[str, str], text: str) -> None:
        if getattr(self, "_actions_empty", False):
            self._clear(self.actions_box)
            self._actions_empty = False
        tag = f"c{abs(hash(color))}"
        self.actions_box._textbox.tag_config(tag, foreground=_mode_color(color))
        self._append(self.actions_box, f"{icon}  ", tag)
        self._append(self.actions_box, text + "\n")

    # --------------------------------------------------------------------- events

    def _poll_events(self) -> None:
        try:
            for _ in range(60):
                self._handle(self.engine.events.get_nowait())
        except queue.Empty:
            pass
        self.after(40, self._poll_events)

    def _handle(self, ev: dict[str, Any]) -> None:
        kind = ev["type"]
        if kind == "status_info":
            self._on_status_info(ev)
        elif kind == "incoming" and self.engine.phone:
            self.set_state("Ringing…", "Answer on your phone")
        elif kind == "cut_off":                     # shown in the transcript but never heard: the customer talked over it
            self.add_action("✂", WARN, "Cut off, not heard: " + ev["text"][:140])
        elif kind == "phone_call_request":
            self._remote_trigger()
        elif kind == "admin_call_request":          # "Call now" in the control panel: that customer, then as Trigger call
            customer = self.runtime.store.get(ev["borrower_id"])
            if customer is None or self.in_call:
                self.engine.phone_notice("The call could not start.")
            else:
                self.select_customer(customer)
                self._remote_trigger()
        elif kind == "customers_changed":           # edited in the control panel
            self.refresh_customers()
            current = self.runtime.store.get(self.current_id) if self.current_id else None
            if current is not None and not self.in_call:
                self.fill_form(current)
        elif kind == "funnel_error":
            messagebox.showwarning("Public phone link is off",
                                   "The phone link works on your home network only, because Tailscale Funnel could not "
                                   f"start:\n\n{ev['message']}")
        elif kind == "phone":
            if self.in_call and self.engine.phone:
                if ev["connected"]:
                    self.add_action("📱", GOOD, f"Phone back on the call ({ev.get('device') or 'phone'})")
                else:
                    self.add_action("!", WARN, "The phone dropped off. The call ends if it is not back within "
                                               f"{int(self.cfg.models.video.phone_grace_s)} s.")
        elif kind == "incoming":
            self.set_state("Ringing…", "Waiting for the customer to accept")
            company = self.cfg.company
            self.incoming = IncomingCallWindow(self, company.agent_name, company.name, company.agent_gender,
                                               ev["timeout"])
        elif kind == "status":
            labels = {"connected": ("Connected", "The agent is greeting you. Answer as the customer."),
                      "listening": ("Listening", "Your turn to speak"), "thinking": ("Thinking…", ""),
                      "speaking": ("Agent speaking", "Speak to interrupt (headphones mode)")}
            if ev["state"] in labels:
                self.set_state(*labels[ev["state"]])
            if ev["state"] == "connected":
                self.mute_btn.configure(state="normal")
                self.hang_btn.configure(state="normal")
        elif kind == "transcript":
            self.add_line(ev["role"], ev["text"], ev.get("turn"))
        elif kind == "transcript_draft":
            self.add_draft(ev["text"])
        elif kind == "tool":
            fn = ACTION_TEXT.get(ev["name"])
            if fn:
                self.add_action(*fn(ev.get("args") or {}, ev.get("result") or {}))
        elif kind == "guardrail":
            self.add_action("🛡", WARN, "Guardrail blocked a line: " + ev["reason"].replace("_", " "))
        elif kind == "error":
            if ev.get("fatal") and getattr(self, "_remote_call", False):
                self.set_state("Call not started", ev["message"][:120])   # the phone was told; no pop-up to block the PC
            elif ev.get("fatal"):
                messagebox.showwarning("Call not started", ev["message"])
            else:
                self.add_action("!", BAD, ev["message"])
        elif kind == "camera_error":
            self.camera_btn.configure(text="Turn on my camera")
            self.add_action("!", WARN, ev["message"])
        elif kind == "recording":
            self._recording_dir = ev["path"]
        elif kind == "call_ended":
            self._show_result(ev)
        elif kind == "call_finished":
            self._on_finished()

    def _on_status_info(self, st: dict[str, Any]) -> None:
        self.status = st
        if st["ready"]:
            self.status_label.configure(text="●  Ready", text_color=_mode_color(GOOD))
            self.banner.pack_forget()
        elif st["loading"] and not st["problems"]:
            self.status_label.configure(text="●  Loading voice models…", text_color=_mode_color(WARN))
            self.banner.pack_forget()
        else:
            self.status_label.configure(text="●  Setup needed", text_color=_mode_color(BAD))
            self.banner.configure(text="Setup needed before you can call:  " + "   ·   ".join(st["problems"])
                                       + "   →  press “Set up models…”")
            self.banner.pack(fill="x", padx=18, pady=(8, 0), after=self.winfo_children()[0])
        self._update_trigger()

    def _update_trigger(self) -> None:
        ok = self.status.get("ready") and not self.in_call
        self.trigger_btn.configure(state="normal" if ok else "disabled")
        self.trigger_hint.configure(text="" if ok else ("Wait for the models to load" if not self.in_call else ""))

    def _show_result(self, ev: dict[str, Any]) -> None:
        self._result_shown = True
        self.hang_btn.configure(state="disabled")
        self.mute_btn.configure(state="disabled")
        lines = []
        if ev.get("summary"):
            lines.append(ev["summary"])
        remaining = ev.get("remaining")
        if remaining:
            when = remaining.get("date") or remaining.get("month")
            lines.append(f"Remaining ₹{int(remaining['amount']):,}: "
                         + (f"customer said {when}, needs confirming" if when else "no date given"))
        if ev.get("next_follow_up"):
            lines.append(f"Next follow-up: {ev['next_follow_up']}")
        if self.cfg.calling.require_security_check:
            who = "Identity verified" if ev.get("identity_verified") else "Identity not verified"
        else:     # no ID check on these calls: say what actually happened
            who = "Name confirmed, agreed to talk" if ev.get("identity_verified") else "Did not get past the opening"
        lines.append(f"{who}   ·   {_duration(ev.get('duration_s', 0))}")
        if self._recording_dir:
            lines.append(f"Recording saved: {os.path.basename(self._recording_dir)}")
        tone = _tone(ev["outcome"])
        self.result_card.configure(fg_color=SOFT[tone])
        self.result_title.configure(text=ev.get("status_text") or ev["outcome"].replace("_", " "),
                                    text_color=OUTCOME_TONE.get(ev["outcome"], TEXT))
        self.result_body.configure(text="\n".join(lines))
        self.result_card.pack(fill="x", padx=16, pady=(4, 4), before=self.talk)
        self.controls.pack_forget()      # the call is over: no dead Mute / Hang up buttons
        self.call_title.configure(text=self.call_title.cget("text").replace("Calling ", "Call with ") + "  ·  ended")
        self.set_state("Call ended", "")

    def _on_finished(self) -> None:
        self.in_call = False
        if not self.phone_switch.get():
            self.engine.stop_phone_link()         # switched off during the call
        if self._vcam is not None:
            self._vcam.close()
            self._vcam = None
        if self.incoming is not None and self.incoming.winfo_exists():
            self.incoming.destroy()
        self.incoming = None
        self.mute_btn.configure(state="disabled")
        self.hang_btn.configure(state="disabled")
        if not self._result_shown:
            self.back_to_form()
        self.refresh_customers()
        self.refresh_history()
        self._update_trigger()
        self.engine.request_status()

    # ------------------------------------------------------------------- history

    def refresh_history(self) -> None:
        for child in self.history_list.winfo_children():
            child.destroy()
        rows = read_jsonl(self.runtime.calls_path, limit=15)
        if not rows:
            ctk.CTkLabel(self.history_list, text="No calls yet.", text_color=MUTED).pack(pady=10)
            return
        for row in rows:
            when = row["started_at"][:16].replace("T", "  ")
            card = ctk.CTkFrame(self.history_list, corner_radius=10, fg_color=CARD)
            card.pack(fill="x", pady=3, padx=2)
            top = ctk.CTkFrame(card, fg_color="transparent")
            top.pack(fill="x", padx=10, pady=(6, 0))
            ctk.CTkLabel(top, text=row["borrower_name"], font=ctk.CTkFont(size=13, weight="bold"),
                         text_color=TEXT, anchor="w").pack(side="left")
            ctk.CTkLabel(top, text=_duration(row.get("duration_s", 0)), text_color=MUTED,
                         font=ctk.CTkFont(size=11)).pack(side="right")
            _pill(card, row.get("status_text") or row["outcome"].replace("_", " "), _tone(row.get("outcome")),
                  wrap=200).pack(anchor="w", padx=8, pady=(2, 0))
            ctk.CTkLabel(card, text=when, text_color=MUTED, font=ctk.CTkFont(size=11), anchor="w").pack(
                fill="x", padx=10, pady=(0, 6))
            self._make_clickable(card, lambda _e=None, r=row: self.open_call(r))

    def open_call(self, row: dict[str, Any]) -> None:
        win = ctk.CTkToplevel(self)
        win.title(f"{row['borrower_name']} · {row.get('status_text') or row['outcome']}")
        win.geometry("560x520")
        win.attributes("-topmost", True)
        box = ctk.CTkTextbox(win, wrap="word")
        box.pack(fill="both", expand=True, padx=14, pady=14)
        agent = self.cfg.company.agent_name
        if row.get("summary"):
            box.insert("end", row["summary"] + "\n\n")
        for turn in row.get("transcript", []):
            box.insert("end", f"{agent if turn['role'] == 'bot' else row['borrower_name']}: {turn['text']}\n\n")
        box.configure(state="disabled")

    # ----------------------------------------------------------------- misc

    def on_agent_change(self, label: str) -> None:
        gender = "male" if label == self._agent_labels()[0] else "female"
        if not self.engine.set_agent_gender(gender):
            self.agent_picker.set(self._agent_label(self.cfg.company.agent_gender))
            messagebox.showinfo("Busy", "You can switch the agent between calls.")
            return
        self.status = {**self.status, "ready": False, "loading": ["tts"]}
        if self.video_switch.get():
            self.engine.prepare_video()          # the other agent has another face
        self._update_trigger()
        self.status_label.configure(text="●  Loading voice…", text_color=_mode_color(WARN))

    def open_recordings(self) -> None:
        """Open the folder with every call's audio, utterance clips and timeline."""
        folder = self.runtime.data_dir / "recordings"
        folder.mkdir(parents=True, exist_ok=True)
        target = self._recording_dir if self._recording_dir and os.path.isdir(self._recording_dir) else str(folder)
        try:
            os.startfile(target)   # type: ignore[attr-defined]
        except (OSError, AttributeError):
            messagebox.showinfo("Recordings", f"Recordings are in: {folder}")

    def reload_models(self) -> None:
        self.runtime.warm.update(stt="loading", tts="loading", llm="loading")
        self.engine.submit(self.engine._warm_up())

    def reset_demo(self) -> None:
        if self.in_call:
            return
        if messagebox.askyesno("Reset demo data", "Clear every customer's status, do-not-call flag and "
                                                  "attempt count? Customer details are kept."):
            self.runtime.store.reset()
            self.refresh_customers()

    def _status_loop(self) -> None:
        if not self.in_call:
            self.engine.request_status()
            self._update_video_switch()
        self.after(5000, self._status_loop)

    def _animate(self) -> None:
        try:
            self._draw_core()
            self._draw_glow()
        except tk.TclError:                       # the window is closing
            return
        # Nothing on screen moves between calls except the thin line under the header, so do not redraw for it.
        self.after(50 if self.in_call else 200, self._animate)

    def _draw_glow(self) -> None:
        """The line of light under the header: still when idle, travelling while a call runs."""
        width = self.glow.winfo_width()
        self.glow.delete("all")
        if width < 10:
            return
        centre = (self._spin * 6) % (width * 1.4) - width * 0.2 if self.in_call else width / 2
        steps = 40
        for k in range(steps):
            x0, x1 = width * k / steps, width * (k + 1) / steps
            near = max(0.0, 1 - abs((x0 + x1) / 2 - centre) / (width * 0.3))
            self.glow.create_rectangle(x0, 0, x1 + 1, 2, outline="", fill=_mix(LINE[0], ACCENT[0], near * 0.9))

    def _draw_core(self) -> None:
        audio = self.engine.audio
        mic = getattr(audio, "mic_level", 0.0) if audio else 0.0
        out = getattr(audio, "out_level", 0.0) if audio else 0.0
        self.meter.set(min(1.0, mic * 6) if self.in_call else 0)
        self._spin += 3.0
        if not self.call_view.winfo_ismapped():
            return
        c, mid, bg = self.orb, self.ORB / 2, CARD[0]
        c.delete("all")
        speaking = out > mic
        thinking = self._state.startswith("Thinking")
        color = (VIOLET if thinking else ACCENT if speaking else GOOD)[0]
        level = min(1.0, (out if speaking else mic) * 9) if self.in_call else 0.0
        self._levels = [level] + self._levels[:-1]
        inner = IncomingCallWindow.PICTURE / 2 + 5
        for k in range(4):                        # a soft halo
            r = inner + 2 + k * 3
            c.create_oval(mid - r, mid - r, mid + r, mid + r, width=3, outline=_mix(bg, color, 0.30 - 0.07 * k))
        if self.in_call:
            n = len(self._levels)
            for k in range(n):                    # the voice, running round the ring
                v = self._levels[min(k, n - k)]
                angle = math.radians(k * 360 / n - 90)
                r0, r1 = inner + 5, inner + 7 + 16 * v
                c.create_line(mid + r0 * math.cos(angle), mid + r0 * math.sin(angle), mid + r1 * math.cos(angle),
                              mid + r1 * math.sin(angle), width=2, capstyle="round", fill=_mix(bg, color, 0.35 + 0.65 * v))
            for start, extent, r in ((self._spin, 70, inner + 1), (-self._spin * (3 if thinking else 1.3), 45, inner + 1)):
                c.create_arc(mid - r, mid - r, mid + r, mid + r, start=start, extent=extent, style="arc", width=3,
                             outline=_mix(bg, color, 0.9))
        if self._avatar is not None:
            c.create_image(mid, mid, image=self._avatar)
        else:
            r = IncomingCallWindow.PICTURE / 2
            c.create_oval(mid - r, mid - r, mid + r, mid + r, fill=ACCENT_SOFT[0], outline="")
            c.create_text(mid, mid, text=self.cfg.company.agent_name[:1].upper(), fill=ACCENT[0], font=(HEAD_FONT, 44, "bold"))

    def on_close(self) -> None:
        if self.in_call:
            self.engine.hangup()
        self.engine.shutdown()
        self.destroy()
