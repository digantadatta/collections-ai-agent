"""Runs calls for the desktop app.

The window lives on the main thread. This engine owns a background asyncio loop that
holds the call session, the local models, and the audio devices, and talks to the
window through a thread-safe event queue (``Engine.events``).

Events posted to the window (dicts with a "type"):
  status_info      readiness of Qwen / Whisper / Piper
  incoming         the customer's phone is ringing: show Accept / Decline
  status           ringing | connected | listening | thinking | speaking
  transcript       one spoken line, from the "bot" or the "user"
  tool             the agent called a tool (verified identity, promise recorded, ...)
  call_ended       final outcome of the call
  error            something went wrong (fatal=True means the call did not start)
  call_finished    always the last event of a call; the window can reset
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from collector.audio_io import AudioIO
from collector.borrowers import BorrowerStore, append_jsonl, utc_now_iso
from collector.config import AppConfig, calling_allowed, load_config
from collector.llm import LocalLLM
from collector.paths import app_path
from collector.recorder import CallRecorder
from collector.session import CallSession
from collector.stt import WhisperSTT
from collector.stt_gpu import MODEL as GPU_STT_MODEL, GpuSTT
from collector.avatars import video_face_path
from collector.prompt import borrower_language
from collector.tts import speech_style
from collector.whatsapp_link import CALL_WINDOW, CallWatch
from collector.video_call import EMOTION, VIDEO_LANGUAGES, VideoHelper
from collector.tools import describe_status, follow_up_date
from collector.tts import PiperTTS

logger = logging.getLogger("collector.engine")


def picture_in_picture(agent: Any, camera_jpeg: bytes) -> Any:
    """The customer's camera in the bottom-right corner of the agent's picture (a quarter of its width, with a frame)."""
    import io

    from PIL import Image, ImageOps

    try:
        cam = Image.open(io.BytesIO(camera_jpeg)).convert("RGB")
    except Exception:
        return agent
    out = agent.convert("RGB").copy()
    w = max(64, out.width // 4)
    cam = ImageOps.contain(cam, (w, w * 4 // 3))
    cam = ImageOps.expand(cam, border=3, fill=(76, 195, 255))
    out.paste(cam, (out.width - cam.width - 12, out.height - cam.height - 12))
    return out

RING_TIMEOUT_S = 25.0
HEADPHONE_FREE_TAIL_S = 0.35   # ignore the mic briefly after the speakers stop (echo tail)


@dataclass
class Runtime:
    config: AppConfig
    store: BorrowerStore
    stt: Any
    llm: Any
    tts: Any
    data_dir: Path
    warm: dict[str, str] = field(default_factory=lambda: {"stt": "loading", "tts": "loading", "llm": "loading"})

    @property
    def calls_path(self) -> str:
        return str(self.data_dir / "calls.jsonl")

    @property
    def events_path(self) -> str:
        return str(self.data_dir / "events.jsonl")


def _make_tts(config: AppConfig) -> PiperTTS:
    return PiperTTS(config.models.tts.model_copy(update={"models_dir": str(app_path(config.models.tts.models_dir))}))


def _make_stt(config: AppConfig) -> Any:
    cpu = WhisperSTT(config.models.stt, download_root=str(app_path("models/whisper")))
    if config.models.stt.engine != "gpu":
        return cpu
    if not app_path(GPU_STT_MODEL).exists():
        logger.warning("%s is not there: speech recognition runs on the processor", GPU_STT_MODEL)
        return cpu
    return GpuSTT(config.models.stt, app_path(GPU_STT_MODEL), cpu)


def _settings_path(data_dir: Path) -> Path:
    return data_dir / "settings.json"


def build_runtime(config_path: Optional[str | Path] = None) -> Runtime:
    config = load_config(config_path or app_path("config.yaml"))
    data_dir = app_path("data")
    try:  # the agent (Rohit or Riya) chosen last time in the app wins over config.yaml
        saved = json.loads(_settings_path(data_dir).read_text(encoding="utf-8"))
        if saved.get("agent_gender") in ("male", "female"):
            config.set_agent_gender(saved["agent_gender"])
    except (OSError, json.JSONDecodeError):
        pass
    return Runtime(
        config=config,
        store=BorrowerStore(data_dir / "borrowers.json", data_dir / "state.json"),
        stt=_make_stt(config),
        llm=LocalLLM(config.models.llm),
        tts=_make_tts(config),
        data_dir=data_dir,
    )


def _attempts_today(rt: Runtime, borrower: dict[str, Any]) -> int:
    tz = rt.config.calling.tz()
    today = datetime.now(tz).date()
    count = 0
    for stamp in borrower.get("attempts", []):
        try:
            if datetime.fromisoformat(stamp).astimezone(tz).date() == today:
                count += 1
        except ValueError:
            continue
    return count


class Engine:
    def __init__(
        self,
        runtime: Runtime,
        audio_factory: Callable[[], Any] = AudioIO,
        ring_timeout: float = RING_TIMEOUT_S,
    ):
        self.rt = runtime
        self.events: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self._audio_factory = audio_factory
        self.ring_timeout = ring_timeout

        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="engine-loop", daemon=True)

        self.audio: Any = None
        self.recorder: Optional[CallRecorder] = None
        self.session: Optional[CallSession] = None
        self.active = False
        self.headphones = False
        self.input_device: Optional[int] = None
        self.output_device: Optional[int] = None

        self.video = VideoHelper(app_path("."), on_event=self._on_video_event)
        self.video_wanted = False            # the video switch in the form
        self.whatsapp = False                # the other person is on a WhatsApp call on this PC (whatsapp_link.py)
        self.phone = False                   # the customer joins from their own phone's browser (phone_link.py)
        self.phone_link: Any = None
        self._last_phone_call = float("-inf")    # when the phone last asked for a call ("Call me now")
        self._phone_camera_wanted = False    # what the person on the phone asked for with its camera button
        self._phone_camera_told: Optional[bool] = None
        self.camera_on = False               # the customer's own camera, only ever switched on by them
        self._mood, self._mood_turn = "talk", None

        self._answer: Optional[asyncio.Future] = None
        self._hangup: Optional[asyncio.Event] = None
        self._mic_q: Optional[asyncio.Queue] = None

    # -- plumbing ----------------------------------------------------------------

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def start(self, warm_up: bool = True) -> None:
        self._thread.start()
        if warm_up:
            self.submit(self._warm_up())
        else:
            self.rt.warm.update(stt="ready", tts="ready", llm="ready")

    def shutdown(self) -> None:
        if self.audio is not None:
            self.audio.close()
        self.video.stop()
        self.stop_phone_link()
        try:
            asyncio.run_coroutine_threadsafe(self.rt.llm.aclose(), self.loop).result(timeout=2)
        except Exception:
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)

    def submit(self, coro) -> "asyncio.Future":
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def post(self, event_type: str, **data: Any) -> None:
        self.events.put({"type": event_type, **data})
        if self.phone:
            self._to_phone({"type": event_type, **data})

    # -- readiness ---------------------------------------------------------------------

    async def _warm_up(self) -> None:
        async def load(name: str, fn) -> None:
            try:
                await asyncio.to_thread(fn)
                self.rt.warm[name] = "ready"
            except Exception as exc:
                logger.warning("%s failed to load: %s", name, exc)
                self.rt.warm[name] = f"error: {exc}"
            await self._post_status()

        # Qwen is loaded into memory now so the first reply of the first call is quick.
        # Each is also run once, so the first call does not pay for setting things up (that cost 20 s for Whisper).
        stt, llm = self.rt.stt, self.rt.llm
        await asyncio.gather(load("stt", getattr(stt, "warm_up", stt.load)), load("tts", self.rt.tts.load),
                             load("llm", getattr(llm, "warm_up", getattr(llm, "load", lambda: None))))
        await self._post_status()

    async def status(self) -> dict[str, Any]:
        cfg = self.rt.config
        health = await self.rt.llm.health()
        missing = self.rt.tts.missing_voices() if hasattr(self.rt.tts, "missing_voices") else []
        allowed, note = calling_allowed(cfg)
        problems: list[str] = []
        if not health["ok"]:
            problems.append(health["error"])
        if missing:
            problems.append("Missing voice files: " + ", ".join(missing))
        for name in ("stt", "tts", "llm"):
            if self.rt.warm[name].startswith("error"):
                problems.append(f"{name.upper()} {self.rt.warm[name]}")
        loading = [n for n in ("stt", "tts", "llm") if self.rt.warm[n] == "loading"]
        return {
            "ready": not problems and not loading,
            "loading": loading,
            "problems": problems,
            "calling_allowed": allowed,
            "calling_note": note,
            "busy": self.active,
        }

    async def _post_status(self) -> None:
        self.post("status_info", **(await self.status()))

    def request_status(self) -> None:
        self.submit(self._post_status())

    def set_agent_gender(self, gender: str) -> bool:
        """Switch the agent between Rohit (male voice) and Riya (female voice). Not allowed mid-call."""
        if self.active:
            return False
        self.rt.config.set_agent_gender(gender)
        try:
            path = _settings_path(self.rt.data_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"agent_gender": self.rt.config.company.agent_gender}), encoding="utf-8")
        except OSError:
            logger.warning("Could not save the agent choice")
        self.rt.tts = _make_tts(self.rt.config)
        self.rt.warm["tts"] = "loading"
        self.submit(self._reload_tts())
        return True

    async def _reload_tts(self) -> None:
        try:
            await asyncio.to_thread(self.rt.tts.load)
            self.rt.warm["tts"] = "ready"
        except Exception as exc:
            self.rt.warm["tts"] = f"error: {exc}"
        await self._post_status()

    # -- video calls (English only) -----------------------------------------------------------

    def video_installed(self) -> bool:
        face = video_face_path(self.rt.config.company.agent_gender)
        return self.rt.config.models.video.enabled and self.video.installed(face)

    def prepare_video(self) -> None:
        """Load the talking face (about half a minute the first time). The voice call does not depend on it."""
        face = video_face_path(self.rt.config.company.agent_gender)
        if face and self.video_installed():
            threading.Thread(target=self.video.start, args=(face,), daemon=True).start()

    def video_live(self) -> bool:
        """Is the agent on video right now? Only in English: the face is hidden as soon as the call changes language."""
        session = self.session
        return bool(self.video_wanted and self.video.ready and session is not None
                    and borrower_language(self.rt.config, session.borrower) in VIDEO_LANGUAGES)

    def record_frame(self, image: Any) -> None:
        """The agent's picture as it was shown goes into the recording. With calling.record_customer_camera on (the agent
        then tells the customer their camera is recorded), the customer's camera is put in a corner of it, so one video
        shows what the agent saw and how it reacted."""
        recorder = self.recorder
        if recorder is None or not self.video_live():
            return
        view = self.video.self_view if self.camera_on else None
        if view and self.rt.config.calling.record_customer_camera:
            image = picture_in_picture(image, view)
        recorder.frame(image)

    def set_camera(self, on: bool) -> None:
        """The customer switched their camera on or off. Frames are looked at in memory and never saved."""
        on = bool(on and self.video_live() and self.rt.config.models.video.camera_cues)
        self.camera_on = on
        if self.phone:
            self.video.camera(on, push=True)
        else:
            self.video.camera(on, window=CALL_WINDOW if self.whatsapp else "")
        if self.session is not None:
            self.loop.call_soon_threadsafe(self.session.on_camera, on)
        self._tell_phone_camera()

    def _on_video_event(self, ev: dict[str, Any]) -> None:
        """Runs on the video helper's thread."""
        if ev["type"] == "video_cues":
            if self.camera_on and self.session is not None:
                self.loop.call_soon_threadsafe(self.session.on_video_cues, ev["cues"])
        else:
            if ev["type"] == "camera_error":
                self.camera_on = False
                self._phone_camera_wanted = False
                if self.session is not None:
                    self.loop.call_soon_threadsafe(self.session.on_camera, False)
                self._tell_phone_camera()
            self.events.put(dict(ev))

    # -- joining from a phone (phone_link.py) ----------------------------------------------------------------------------

    def start_phone_link(self) -> str:
        """Serve the join page on this PC's Wi-Fi address. Returns the link to open on the phone."""
        from collector.phone_link import PhoneLink

        video = self.rt.config.models.video
        if self.phone_link is None:
            link = PhoneLink(self.rt.data_dir / "phone_link", port=video.phone_port)
            if video.phone_public:
                link.ensure_strong_code()
            link.listener = self._on_phone
            link.frame_in = self._on_phone_frame
            link.camera_recorded = self.rt.config.calling.record_customer_camera
            from collector.admin_panel import AdminPanel

            link.admin = AdminPanel(self.rt.data_dir / "phone_link", self.rt.store, self._admin_state, self._admin_call,
                                    lambda: self.post("customers_changed"), self.rt.config.calling.require_security_check,
                                    Path(self.rt.calls_path))
            link.start()
            self.phone_link = link
            if video.phone_public:
                from collector.funnel import FunnelError, open_funnel

                try:
                    link.public_url = f"{open_funnel(link.port)}/join/{link.code}"
                except FunnelError as exc:
                    logger.warning("The phone link is on the home network only: %s", exc)
                    self.post("funnel_error", message=str(exc))
        company = self.rt.config.company
        self.phone_link.set_state(agent=company.agent_name, company=company.name)
        logger.info("Phone link: %s | Control panel: %s", self.phone_link.share_url, self.phone_link.admin_url)
        return self.phone_link.share_url

    def stop_phone_link(self) -> None:
        link, self.phone_link = self.phone_link, None
        if link is not None:
            if link.public_url:
                from collector.funnel import close_funnel

                close_funnel()
            link.stop()

    def _admin_state(self) -> dict[str, Any]:
        """For the control panel (runs on the phone link's thread)."""
        session = self.session
        return {"ready": all(v == "ready" for v in self.rt.warm.values()) if self.rt.warm else False,
                "phone": self.phone_link.device if self.phone_connected() else "",
                "in_call": bool(self.active), "calling": (session.borrower.get("name", "") if session is not None else "")}

    def _admin_call(self, borrower_id: str) -> str:
        """"Call now" in the control panel. Returns "" or why not; the window starts the call (it owns the switches)."""
        wait = self.rt.config.models.video.phone_call_cooldown_s - (time.monotonic() - self._last_phone_call)
        if self.active:
            return "A call is already in progress."
        if not self.phone_connected():
            return "No phone has joined yet. Open the phone link on the phone and tap Join first."
        if wait > 0:
            return f"Please wait {int(wait) + 1} s before starting another call."
        self._last_phone_call = time.monotonic()
        self.post("admin_call_request", borrower_id=borrower_id)
        return ""

    def phone_notice(self, text: str) -> None:
        """A short message shown on the phone's page (why a call did not start, and so on)."""
        if self.phone_link is not None:
            self.phone_link.send_json({"type": "notice", "text": text})

    def phone_connected(self) -> bool:
        return self.phone_link is not None and self.phone_link.connected

    def _phone_audio(self) -> Any:
        from collector.phone_link import PhoneAudio

        return PhoneAudio(self.phone_link)

    def _phone_state(self, **changes: Any) -> None:
        if self.phone_link is not None:
            self.phone_link.set_state(**changes)

    def _to_phone(self, event: dict[str, Any]) -> None:
        """What the page on the phone needs to know about the call: its state, and when it ends. Not the words."""
        link = self.phone_link
        if link is None or not self.phone:
            return
        if event.get("type") == "status":
            link.send_json({"type": "status", "state": event.get("state")})
        elif event.get("type") == "call_ended":
            link.send_json({"type": "ended", "text": event.get("status_text") or ""})

    def _on_phone(self, kind: str, value: Any) -> None:
        """Runs on the phone link's thread."""
        if kind in ("connected", "disconnected"):
            self.post("phone", connected=kind == "connected", device=(value or {}).get("info", ""))
            return
        if kind == "call_me":
            # "Call me now" on the phone, possibly from outside the home network: the window starts the call with the
            # customer that is filled in, like Trigger call. Never more than one call per cooldown.
            wait = self.rt.config.models.video.phone_call_cooldown_s - (time.monotonic() - self._last_phone_call)
            if self.active:
                self.phone_notice("A call is already in progress.")
            elif wait > 0:
                self.phone_notice(f"Please wait {int(wait) + 1} s before asking for another call.")
            else:
                self._last_phone_call = time.monotonic()
                self.post("phone_call_request")
            return
        if not self.phone:
            return
        if kind == "accept":
            self.accept()
        elif kind == "decline":
            self.decline()
        elif kind == "hangup":
            if self._answer is not None and not self._answer.done():
                self.decline()
            else:
                self.hangup()
        elif kind == "mute":
            self.set_muted(bool(value.get("on")))
        elif kind == "camera":
            self._phone_camera_wanted = bool(value.get("on"))
            self.sync_phone_camera()

    def _on_phone_frame(self, jpeg: bytes) -> None:
        if self.phone and self.camera_on:
            self.video.camera_frame(jpeg)

    def sync_phone_camera(self) -> None:
        """The phone's camera button decides; it only reaches the agent while the agent is on video."""
        if not self.phone or not self.active:
            return
        if self._phone_camera_wanted and not self.camera_on and self.video_live():
            self.set_camera(True)
        elif not self._phone_camera_wanted and self.camera_on:
            self.set_camera(False)
        else:
            self._tell_phone_camera()

    def _tell_phone_camera(self) -> None:
        if not self.phone or self.phone_link is None or self._phone_camera_told is self.camera_on:
            return
        self._phone_camera_told = self.camera_on
        note = "" if self.camera_on else ("The agent uses your camera only on a video call, once the face is ready"
                                          if not self.video_live() else "")
        self.phone_link.send_json({"type": "camera", "on": self.camera_on, "note": note})

    def phone_picture(self, picture: Any) -> None:
        """The agent's picture, as shown on this screen and with its AI label, to the phone (GUI thread)."""
        link = self.phone_link
        if link is None or not self.phone or not self.active or not link.connected:
            return
        import io

        buf = io.BytesIO()
        picture.save(buf, "JPEG", quality=72)
        link.send_frame(buf.getvalue())

    # -- controls called by the window (main thread) ------------------------------------------

    def trigger_call(self, borrower_id: str) -> bool:
        """Start a call to this customer. Returns False if one is already running."""
        if self.active:
            return False
        self.active = True
        self.submit(self._run_call(borrower_id))
        return True

    def accept(self) -> None:
        self.loop.call_soon_threadsafe(self._resolve_answer, "accept")

    def decline(self) -> None:
        self.loop.call_soon_threadsafe(self._resolve_answer, "declined")

    def hangup(self) -> None:
        if self._hangup is not None:
            self.loop.call_soon_threadsafe(self._hangup.set)

    def set_muted(self, muted: bool) -> None:
        if self.session is not None:
            self.loop.call_soon_threadsafe(self.session.set_muted, muted)

    @staticmethod
    def _whatsapp_audio() -> Any:
        from collector.whatsapp_link import WhatsAppAudio

        return WhatsAppAudio()

    def _resolve_answer(self, decision: str) -> None:
        if self._answer is not None and not self._answer.done():
            self._answer.set_result(decision)

    # -- the call -------------------------------------------------------------------------------

    def _precheck(self, borrower: Optional[dict[str, Any]]) -> Optional[str]:
        cfg = self.rt.config
        if borrower is None:
            return "That customer no longer exists."
        if borrower.get("do_not_call"):
            return f"Blocked: {borrower['name']} is on the do-not-call list."
        allowed, note = calling_allowed(cfg)
        if not allowed:
            return f"Blocked: {note}."
        if self.whatsapp and not borrower.get("demo"):
            return ("Blocked: only a customer marked as a demo call may be called over WhatsApp. The agent then says at the "
                    "start that it is an AI demo and that nothing is owed.")
        if self.phone and not self.phone_connected():
            link = f": {self.phone_link.share_url}" if self.phone_link is not None else ""
            return f"No phone has joined yet. Open the phone link on your phone first{link}"
        if _attempts_today(self.rt, borrower) >= cfg.calling.max_attempts_per_day:
            return (f"Blocked: already called {cfg.calling.max_attempts_per_day} times today. "
                    "Use 'Reset demo data' to clear the attempt count.")
        return None

    async def _native_name_spellings(self, borrower: dict[str, Any]) -> dict[str, Any]:
        """The form is English only. Work out the Hindi and Bengali spellings of the name once (and again if the
        name changes), so the voices pronounce it properly."""
        name = borrower.get("name", "")
        fn = getattr(self.rt.llm, "transliterate_name", None)
        if not fn or not name or borrower.get("name_script_of") == name:
            return borrower
        try:
            spellings = await asyncio.to_thread(fn, name)
        except Exception:
            logger.exception("Could not work out the Hindi/Bengali spelling of %s", name)
            return borrower
        updates = {"name_script_of": name, "name_hi": spellings.get("hi", ""), "name_bn": spellings.get("bn", "")}
        self.rt.store.update(borrower["id"], **updates)
        logger.info("Name spellings for %s: %s", name, spellings)
        return self.rt.store.get(borrower["id"]) or {**borrower, **updates}

    async def _run_call(self, borrower_id: str) -> None:
        rt = self.rt
        call_id = uuid.uuid4().hex[:12]
        try:
            borrower = rt.store.get(borrower_id)
            problem = self._precheck(borrower)
            if problem is None:
                health = await rt.llm.health()
                if not health["ok"]:
                    problem = health["error"]
                elif any(v != "ready" for v in rt.warm.values()):
                    problem = "Voice models are still loading or failed to load. See the status at the top."
            if problem:
                self.post("error", fatal=True, message=problem)
                if self.phone:
                    self.phone_notice(f"The call could not start: {problem}")
                return
            assert borrower is not None
            choose = getattr(rt.llm, "use", None)
            if choose is not None:   # the bigger model for voice calls, the smaller one next to the talking face
                await asyncio.get_running_loop().run_in_executor(None, choose, bool(self.video_wanted))
            borrower = await self._native_name_spellings(borrower)

            rt.store.add_attempt(borrower_id)
            self._answer = self.loop.create_future()
            self._hangup = asyncio.Event()
            self._mic_q = asyncio.Queue()
            if self.whatsapp:
                self.audio = self._whatsapp_audio()
                self.headphones = False          # what is heard back includes the agent, so it must not listen while it talks
            elif self.phone:
                self.audio = self._phone_audio()
                # Only phone_barge_in decides: the PC's headphones switch says nothing about the phone. With it on, a real
                # Android phone's mic heard the agent and cut it off after a word or two, three times in one call.
                self.headphones = rt.config.models.video.phone_barge_in
                self._phone_camera_wanted, self._phone_camera_told = False, None
            else:
                self.audio = self._audio_factory()

            try:
                self.audio.open_output(self.output_device)
            except Exception as exc:
                self.post("error", fatal=True, message=f"Could not open the speakers: {exc}")
                return

            # The customer's phone rings. The person playing the customer must accept. (On WhatsApp they already have.)
            if self.whatsapp:
                self._answer.set_result("accept")
            else:
                self.audio.set_ringing(True)
                self.post("incoming", borrower=borrower, timeout=self.ring_timeout, call_id=call_id)
            try:
                decision = await asyncio.wait_for(self._answer, self.ring_timeout)
            except asyncio.TimeoutError:
                decision = "no_answer"
            self.audio.set_ringing(False)

            if decision != "accept":
                self._record_unanswered(borrower, call_id, decision)
                return
            self._phone_state(phase="in_call", ringing=False)

            try:
                self.audio.open_input(self._on_mic_block, self.input_device)
            except Exception as exc:
                self.post("error", fatal=True, message=f"Could not open the microphone: {exc}")
                return

            await self._converse(borrower, call_id)
        except Exception as exc:
            logger.exception("Call crashed")
            self.post("error", fatal=True, message=f"The call hit an internal error: {exc}")
        finally:
            if self.audio is not None:
                self.audio.close()
            if self.camera_on:
                self.camera_on = False
                self.video.camera(False)
            if self.phone:
                self._phone_state(phase="ended", ringing=False)
            self.session = None
            self.audio = None
            self.active = False
            self.post("call_finished")

    def _on_mic_block(self, data: bytes) -> None:
        """Runs on the audio thread: hand the block to the asyncio loop."""
        q = self._mic_q
        if q is not None:
            self.loop.call_soon_threadsafe(q.put_nowait, data)

    async def _converse(self, borrower: dict[str, Any], call_id: str) -> None:
        rt = self.rt

        recorder: Optional[CallRecorder] = None
        if rt.config.calling.record_calls:
            try:
                recorder = CallRecorder(rt.data_dir / "recordings", call_id, str(borrower.get("name", "")))
                self.post("recording", path=str(recorder.dir))
            except OSError:
                logger.exception("Could not start the call recording")
        self.recorder = recorder

        fresh = {"turn": True}

        async def send_json(event: dict[str, Any]) -> None:
            if event.get("type") == "clear":
                self.audio.clear()
                if self.video_wanted:
                    self.video.cancel()
                if recorder:
                    recorder.agent_cut()
                    recorder.event("barge_in")
                return
            if recorder and event.get("type") in ("error", "guardrail"):
                recorder.event(event["type"], **{k: v for k, v in event.items() if k != "type"})
            if event.get("type") == "transcript" and event.get("role") == "bot":
                fresh["turn"] = fresh["turn"] or event.get("turn") != self._mood_turn
                self._mood, self._mood_turn = speech_style(event["text"])[0], event.get("turn")
            self.events.put(dict(event))
            if self.phone:
                self._to_phone(event)

        async def send_audio(pcm: bytes) -> None:
            clip = None
            if self.video_live():
                clip = self.video.say(pcm, EMOTION.get(self._mood, 4), first=fresh["turn"], mood=self._mood)
                fresh["turn"] = False
                if clip is not None:
                    await self.video.wait_for(clip)
            start = self.audio.play(pcm)
            if clip is not None:
                clip.start = start
            if recorder:
                recorder.agent_audio(pcm)

        self.video.cancel()                      # nothing left over from the last call's clock
        self._set_pronunciations(borrower)
        session = CallSession(
            rt.config, rt.store, borrower, rt.stt, rt.llm, rt.tts, send_json, send_audio,
            call_id=call_id, calls_path=rt.calls_path, events_path=rt.events_path, recorder=recorder,
        )
        self.session = session
        try:
            await self._converse_loop(session, recorder)
        finally:
            if recorder:
                final = session.final_record or {}
                recorder.close({"outcome": final.get("outcome"), "duration_s": final.get("duration_s"),
                                "status": final.get("status_text")})
            self.recorder = None

    async def _converse_loop(self, session: CallSession, recorder: Optional[CallRecorder]) -> None:
        rt = self.rt
        sees = bool(self.whatsapp and rt.config.models.video.camera_cues and self.video_live())
        session.sees_from_start = sees
        await session.start()

        async def look_after_the_opening() -> None:
            """On WhatsApp the agent sees the other person, like on any video call, but only after it has said so."""
            await asyncio.sleep(1.0)
            while session.bot_is_speaking() or session._turn_phase != "idle":
                await asyncio.sleep(0.2)
            self.set_camera(True)

        look_task = asyncio.create_task(look_after_the_opening()) if sees else None

        async def pump() -> None:
            gated = False
            while True:
                chunk = await self._mic_q.get()  # type: ignore[union-attr]
                if recorder:
                    recorder.mic(chunk)
                bot_busy = session.bot_is_speaking() or time.monotonic() < session.playback_end + HEADPHONE_FREE_TAIL_S
                if bot_busy and not self.headphones:
                    # Speakers are on: the mic would hear the bot itself. Ignore it while the bot talks.
                    if not gated:
                        session.endpointer.reset()
                        gated = True
                    continue
                gated = False
                try:
                    await session.on_mic(chunk)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # One bad block must not silently stop this loop: the call would stay open but deaf.
                    logger.exception("Handling a microphone block failed")

        async def watch_whatsapp() -> None:
            watch = CallWatch()
            while True:
                await asyncio.sleep(0.7)
                if await asyncio.to_thread(watch.over):
                    logger.info("The WhatsApp call is over: hanging up here too")
                    self._hangup.set()  # type: ignore[union-attr]
                    return

        async def watch_phone() -> None:
            """The phone's camera button follows the video, and a phone gone from the Wi-Fi for long ends the call."""
            gone_since: Optional[float] = None
            while True:
                await asyncio.sleep(0.5)
                self.sync_phone_camera()
                if self.phone_connected():
                    gone_since = None
                    continue
                gone_since = gone_since or time.monotonic()
                if time.monotonic() - gone_since >= rt.config.models.video.phone_grace_s:
                    logger.info("The phone left the call: hanging up here too")
                    self._hangup.set()  # type: ignore[union-attr]
                    return

        watch_task = (asyncio.create_task(watch_whatsapp()) if self.whatsapp
                      else asyncio.create_task(watch_phone()) if self.phone else None)
        pump_task = asyncio.create_task(pump())
        ended_task = asyncio.create_task(session.ended.wait())
        hangup_task = asyncio.create_task(self._hangup.wait())  # type: ignore[union-attr]
        done, pending = await asyncio.wait(
            {ended_task, hangup_task}, timeout=rt.config.calling.max_call_seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if look_task is not None:
            look_task.cancel()
        pump_task.cancel()
        if watch_task is not None:
            watch_task.cancel()
        for task in pending:
            task.cancel()
        if not session.ended.is_set():
            reason = "borrower_hung_up" if hangup_task in done else "max_duration"
            await session.hangup(reason)

    def _set_pronunciations(self, borrower: dict[str, Any]) -> None:
        """Tell the Hindi voice how to say the company, agent and customer names."""
        company = self.rt.config.company
        names: dict[str, str] = {}
        if company.name_hi:
            names[company.name] = company.name_hi
        for gender, roman in company.agent_names.items():
            if company.agent_names_hi.get(gender):
                names[roman] = company.agent_names_hi[gender]
        roman_parts, hindi_parts = str(borrower.get("name", "")).split(), str(borrower.get("name_hi", "")).split()
        if hindi_parts and len(roman_parts) == len(hindi_parts):
            names.update(zip(roman_parts, hindi_parts))
        names_bn: dict[str, str] = {}
        if company.name_bn:
            names_bn[company.name] = company.name_bn
        for gender, roman in company.agent_names.items():
            if company.agent_names_bn.get(gender):
                names_bn[roman] = company.agent_names_bn[gender]
        bengali_parts = str(borrower.get("name_bn", "")).split()
        if bengali_parts and len(roman_parts) == len(bengali_parts):
            names_bn.update(zip(roman_parts, bengali_parts))
        try:
            self.rt.tts.pronunciations = names
            self.rt.tts.pronunciations_bn = names_bn
        except AttributeError:
            pass

    def _record_unanswered(self, borrower: dict[str, Any], call_id: str, outcome: str) -> None:
        """Declined or never picked up: log it like any other call."""
        rt = self.rt
        now = utc_now_iso()
        summary = "The customer declined the call." if outcome == "declined" else "The customer did not answer."
        status_text = describe_status(outcome)
        follow_up = follow_up_date(outcome, rt.config.calling.now().date())
        record = {
            "call_id": call_id, "borrower_id": borrower["id"], "borrower_name": borrower["name"],
            "started_at": now, "ended_at": now, "duration_s": 0.0, "outcome": outcome,
            "status_text": status_text, "next_follow_up": follow_up, "summary": summary,
            "consent": None, "identity_verified": False, "promise": None, "transcript": [], "actions": [],
        }
        append_jsonl(rt.calls_path, record)
        rt.store.update(borrower["id"], status=outcome, status_text=status_text, next_follow_up=follow_up,
                        last_call_id=call_id)
        self.post("call_ended", outcome=outcome, status_text=status_text, next_follow_up=follow_up,
                  summary=summary, identity_verified=False, promise=None, duration_s=0.0)
