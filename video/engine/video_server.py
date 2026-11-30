"""The video helper: runs beside the app in its own Python (video\\venv), because AMD's PyTorch does not fit in the exe.

It talks to the app only through its own stdin/stdout. No network, no ports, nothing written to disk.

Message, both ways: uint32 length of JSON, uint32 length of data, the JSON, the data.
  app -> helper   face {path} | say {id, emotion, first} + 24 kHz pcm16 | cancel | camera {on, index or window or push}
                  | cam_frame + jpeg (the customer's phone camera, when push is on) | quit
  helper -> app   ready {fps} | frame {id, i, n} + jpeg | idle {i, n} + jpeg | self + jpeg | cues {...} | error {text}

The customer's camera: frames are analysed in memory and dropped. Nothing is recorded, nobody is identified. Only the
coarse cues in cues.py leave this file.
"""
from __future__ import annotations

import json
import os

os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"      # attention on this card is 20x slower without it

import queue  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

_out = os.fdopen(os.dup(1), "wb", buffering=0)
# A private copy of stdin, with nothing left on the real one: Windows blocks any library that looks at stdin while
# another thread is waiting to read from it, and the helper then hung while loading PyTorch.
_in = os.fdopen(os.dup(0), "rb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(2, 1)                                   # libraries that print must not corrupt the message stream
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

_send_lock = threading.Lock()


def send(ev: str, data: bytes = b"", **info) -> None:
    head = json.dumps({"ev": ev, **info}).encode()
    blob = struct.pack("<II", len(head), len(data)) + head + data
    with _send_lock:
        view = memoryview(blob)
        while view:
            view = view[_out.write(view):]


def jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def to_16k(pcm24: bytes) -> np.ndarray:
    a = np.frombuffer(pcm24, "<i2").astype(np.float32) / 32768
    a = np.convolve(a, np.ones(2, np.float32) / 2, mode="same")
    return np.interp(np.arange(0, a.size, 1.5), np.arange(a.size), a).astype(np.float32)


def read_exact(n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        part = _in.read(n - len(buf))
        if not part:
            raise EOFError
        buf += part
    return buf


jobs: "queue.Queue[tuple[dict, bytes]]" = queue.Queue()
cancelled = threading.Event()
camera_thread = None
camera_stop = threading.Event()
camera_stop.set()                               # no camera until the app switches one on
pushed: "queue.Queue[bytes]" = queue.Queue(maxsize=2)     # the newest pictures from the customer's phone, nothing older


def push_frame(data: bytes) -> None:
    while True:
        try:
            pushed.put_nowait(data)
            return
        except queue.Full:
            try:
                pushed.get_nowait()
            except queue.Empty:
                pass


def reader() -> None:
    global camera_thread, camera_stop
    try:
        while True:
            a, b = struct.unpack("<II", read_exact(8))
            msg, data = json.loads(read_exact(a)), read_exact(b)
            op = msg["op"]
            if op == "cancel":
                cancelled.set()
                while not jobs.empty():
                    jobs.get_nowait()
                jobs.put(({"op": "uncancel"}, b""))
            elif op == "cam_frame":
                if not camera_stop.is_set():
                    push_frame(data)
            elif op == "camera":
                camera_stop.set()
                while not pushed.empty():
                    pushed.get_nowait()
                if msg["on"]:
                    if camera_thread is not None:
                        camera_thread.join(2)
                    camera_stop = threading.Event()
                    source = PUSHED if msg.get("push") else msg.get("window") or msg.get("index", 0)
                    camera_thread = threading.Thread(target=watch_camera, args=(source, camera_stop), daemon=True)
                    camera_thread.start()
            else:
                jobs.put((msg, data))
                if op == "quit":
                    return
    except (EOFError, OSError):
        os._exit(0)                              # the app is gone


PUSHED = "<phone>"


class Pushed:
    """The customer's phone camera: pictures the app passes on (collector/phone_link.py), a few a second. Each is decoded
    here in memory, looked at, and dropped."""

    others_count = True
    local = True                                # a camera pointed at the customer: they see themselves
    every = 1                                   # it already arrives at the rate the cues need

    def read(self):
        try:
            data = pushed.get(timeout=0.5)
        except queue.Empty:
            return None
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None

    def close(self) -> None:
        while not pushed.empty():
            pushed.get_nowait()


class Webcam:
    """The camera on this PC."""

    others_count = True
    local = True
    every = 5                                   # about 30 pictures a second: the cues look at every fifth

    def __init__(self, index: int):
        self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            raise OSError("The camera could not be opened. Another app may be using it.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def read(self):
        ok, bgr = self._cap.read()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None

    def close(self) -> None:
        self._cap.release()


class CallWindow:
    """The customer's picture on a WhatsApp call: the window whose title contains `title`. Only that window is looked at,
    only in memory, and only the part around the biggest face is used further."""

    others_count = False                        # the agent's own small picture is in that window too
    local = False
    every = 1

    def __init__(self, title: str):
        self._title = title.lower()
        self._find()

    def _find(self) -> None:
        import ctypes
        from ctypes import wintypes

        user32, found = ctypes.windll.user32, []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def each(hwnd, _l):
            text = ctypes.create_unicode_buffer(200)
            user32.GetWindowTextW(hwnd, text, 200)
            if self._title in text.value.lower() and user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                if rect.right - rect.left > 200:
                    found.append((rect.left, rect.top, rect.right, rect.bottom))
            return True

        user32.EnumWindows(each, 0)
        if not found:
            raise OSError(f"No open window is called '{self._title}'.")
        self._box = found[0]

    def read(self):
        from PIL import ImageGrab

        time.sleep(0.12)
        self._find()
        return np.asarray(ImageGrab.grab(self._box, all_screens=True).convert("RGB"))

    def close(self) -> None:
        pass


def watch_camera(source_info, stop: threading.Event) -> None:
    from cues import CueReader, SceneReader, around_face

    source = None
    try:
        if source_info == PUSHED:
            source = Pushed()
        else:
            source = CallWindow(source_info) if isinstance(source_info, str) else Webcam(source_info)
        cues = CueReader(ROOT / "models/video/ditto_pytorch/aux_models/face_landmarker.task")
        clip = ROOT / "models/video/clip"
        scenes = SceneReader(clip) if (clip / "vision_model_quantized.onnx").exists() else None
        last, n, scene, scene_at, look, clear = None, 0, "unknown", 0.0, {}, False
        while not stop.is_set():
            rgb = source.read()
            if rgb is None:
                time.sleep(0.05)
                continue
            n += 1
            if source.local and (n % 2 == 0 or source.every == 1):      # the customer sees themselves, mirrored
                h, w = rgb.shape[:2]
                scale = 160 / max(h, w)
                send("self", jpeg(cv2.resize(rgb[:, ::-1], (max(1, round(w * scale)), max(1, round(h * scale)))), 70))
            if n % source.every:
                continue
            seen = cues.read(rgb, time.monotonic())
            if not source.others_count:
                seen["others"] = False
            if scenes is not None and cues.face is not None and time.monotonic() - scene_at > 2.0:
                scene_at = time.monotonic()
                scene, look = scenes.read_with_look(rgb if source.local else around_face(rgb, cues.face))
                # Can the person be made out at all? Too dark, too bright or blurred: the agent says so, never guesses.
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                clear = 35 < float(gray.mean()) < 225 and float(cv2.Laplacian(gray, cv2.CV_64F).var()) > 40
            seen["scene"] = scene if seen["present"] else "unknown"
            seen["look"] = look if seen["present"] else {}
            seen["clear"] = bool(seen["present"] and clear)
            if seen != last:
                last = seen
                send("cues", **seen)
    except Exception as exc:
        send("error", text=f"Camera: {exc}", camera=True)
    finally:
        if source is not None:
            source.close()


def finish(ditto, face: np.ndarray, clip: int, i: int, n: int) -> None:
    if not cancelled.is_set():
        send("frame", jpeg(ditto.compose(face)), id=clip, i=i, n=n)


finisher = ThreadPoolExecutor(1)                # one thread: the frames must arrive in order


def main() -> None:
    from ditto_amd import FPS, Ditto

    threading.Thread(target=reader, daemon=True).start()
    try:
        ditto = Ditto(HERE / "ditto", ROOT / "models/video")
    except Exception as exc:
        send("error", text=f"{type(exc).__name__}: {exc}", fatal=True)
        return
    while True:
        msg, data = jobs.get()
        op = msg["op"]
        try:
            if op == "quit":
                return
            if op == "uncancel":
                cancelled.clear()
            elif op == "face":
                rgb = cv2.cvtColor(cv2.imread(msg["path"]), cv2.COLOR_BGR2RGB)
                ditto.set_face(rgb)
                idle = list(ditto.speak(np.zeros(16000 * 6, np.float32), 4))       # blinking, small movements
                ditto.reset()
                list(ditto.speak(np.zeros(16000 * 3, np.float32), [3, 4]))
                for i, f in enumerate(idle):
                    send("idle", jpeg(ditto.compose(f)), i=i, n=len(idle))
                t = time.perf_counter()
                ditto.reset()
                n = sum(1 for _ in ditto.speak(np.zeros(16000 * 3, np.float32), 4))
                send("ready", fps=n / (time.perf_counter() - t))
            elif op == "say" and not cancelled.is_set():
                if msg.get("first"):
                    ditto.reset()
                wav = to_16k(data)
                n = int(np.ceil(wav.size * FPS / 16000))
                for i, f in enumerate(ditto.speak(wav, msg.get("emotion", 4), mood=msg.get("mood", "talk"))):
                    if cancelled.is_set():
                        break
                    finisher.submit(finish, ditto, f, msg["id"], i, n)
        except Exception as exc:
            send("error", text=f"{type(exc).__name__}: {exc}", id=msg.get("id"), fatal=op == "face")


if __name__ == "__main__":
    main()
