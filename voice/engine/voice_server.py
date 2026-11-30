"""The voice helper: Indian-accented speech (AI4Bharat Indic-TTS) in ONE voice per agent (OpenVoice V2 tone colour).

Runs beside the app in its own Python, like the video helper: video\\venv (PyTorch for the Radeon) for the graphics card,
or voice\\venv (PyTorch for the CPU). It talks to the app only through its own stdin/stdout. No network, no ports.

Message, both ways: uint32 length of JSON, uint32 length of data, the JSON, the data.
  app -> helper   say {id, text, voice: "enhi:hindimale", ref: "male", speed} | quit
  helper -> app   ready {device, load_s, vram_mb} | audio {id, rate, ms} + float32 samples | error {id?, text, fatal?}

Every sentence: Indic-TTS says it with a native speaker of that language (Indian English, Hindi, Kolkata Bengali), then
the converter gives it the agent's own tone colour, taken from the clips in voice\\refs\\<ref>\\*.wav. So the agent is
one person in every language.

Run on its own to measure:  python voice_server.py --bench [--device cpu|cuda] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import struct
import sys
import threading
import time
import wave
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
# Every sentence has a different length. MIOpen's default "find" mode benchmarks every new convolution shape (seconds
# each, so the first calls took minutes); FAST picks a kernel at once.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

# A few sentences per language, to learn each source speaker's tone colour (cached in models/voice/cache).
CALIBRATION = {
    "enhi:hi": ["नमस्ते, मैं आपसे आपके लोन के बारे में बात करना चाहता हूँ।", "क्या आप बता सकते हैं कि भुगतान कब तक हो पाएगा?",
                "कोई बात नहीं, मैं आपकी परेशानी समझ सकता हूँ।", "ठीक है, तो हम शुक्रवार की तारीख तय कर लेते हैं।"],
    "enhi:en": ["hello, i am calling about your loan account.", "could you tell me when you will be able to pay?",
                "no problem, i understand that things can be difficult.", "alright, so we will fix friday as the date."],
    "bn": ["নমস্কার, আমি আপনার লোনের ব্যাপারে কথা বলতে চাই।", "আপনি কবে নাগাদ টাকাটা দিতে পারবেন বলবেন?",
           "কোনো সমস্যা নেই, আমি আপনার অসুবিধাটা বুঝতে পারছি।", "ঠিক আছে, তাহলে আমরা শুক্রবার দিনটা ঠিক করে নিই।"],
}


def read_wav(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as w:
        rate, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"{path.name}: only 16-bit WAV is supported")
    a = np.frombuffer(raw, "<i2").astype(np.float32).reshape(-1, ch).mean(1) / 32768
    return a, rate


def resample(a, src: int, dst: int):
    import numpy as np

    if src == dst or a.size == 0:
        return a
    n = int(round(a.size * dst / src))
    return np.interp(np.linspace(0, a.size - 1, n), np.arange(a.size), a).astype(np.float32)


def trim(a, rate: int, db: float = -42.0, keep_s: float = 0.04):
    """Cut the silence the models leave before and after a sentence (keeping a short margin)."""
    import torch

    if a.numel() == 0:
        return a
    frame = max(1, int(rate * 0.01))
    n = a.numel() // frame
    if n < 3:
        return a
    energy = a[: n * frame].reshape(n, frame).pow(2).mean(1).sqrt()
    loud = torch.nonzero(energy > energy.max() * 10 ** (db / 20)).flatten()
    if loud.numel() == 0:
        return a
    keep = int(rate * keep_s)
    return a[max(0, int(loud[0]) * frame - keep): min(a.numel(), (int(loud[-1]) + 1) * frame + keep)]


class VoiceEngine:
    def __init__(self, device: str = "auto", threads: int = 4, models: Path = ROOT / "models/voice",
                 refs: Path = ROOT / "voice/refs"):
        import torch

        from models import IndicVoice, ToneConverter

        t0 = time.time()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(max(1, threads))
        if device != "cpu" and getattr(torch.version, "hip", None):
            # MIOpen compiles and tunes kernels for every new input length (0.8-1.3 s per stage on this card, and every
            # sentence has a new length). PyTorch's own convolutions need no tuning: ~0.05 s per second of speech.
            torch.backends.cudnn.enabled = False
        self.torch, self.device, self.models, self.refs = torch, device, models, refs
        self.voices = {name: IndicVoice(models / "indic" / name, device)
                       for name in ("enhi", "bn") if (models / "indic" / name / "meta.json").exists()}
        if not self.voices:
            raise FileNotFoundError(f"No Indic-TTS voices in {models / 'indic'}")
        self.converter = ToneConverter(models / "openvoice_v2", device)
        self.rate = self.converter.rate
        self._src: dict[str, object] = {}
        self._tgt: dict[str, object] = {}
        for agent in sorted(p.name for p in refs.iterdir() if p.is_dir()) if refs.exists() else []:
            self.target(agent)
        self.load_s = time.time() - t0

    # -- tone colours -------------------------------------------------------------------------------------------------

    def target(self, ref: str):
        """The agent's own tone colour, from its reference clips."""
        if ref not in self._tgt:
            clips = []
            for path in sorted((self.refs / ref).glob("*.wav")):
                a, rate = read_wav(path)
                clips.append(self.torch.from_numpy(resample(a, rate, self.rate)))
            if not clips:
                raise FileNotFoundError(f"No reference clips in {self.refs / ref}")
            self._tgt[ref] = self.converter.embedding(clips)
        return self._tgt[ref]

    def source(self, voice: str):
        """The tone colour of an Indic-TTS speaker ("enhi:hindimale"), learned once and cached."""
        if voice not in self._src:
            import numpy as np

            cache = self.models / "cache" / f"se_{voice.replace(':', '_')}.npy"
            if cache.exists():
                self._src[voice] = self.torch.from_numpy(np.load(cache, allow_pickle=False)).to(self.device)
            else:
                model, speaker = voice.split(":")
                lang = "bn" if model == "bn" else ("enhi:hi" if speaker.startswith("hindi") else "enhi:en")
                clips = [self.raw(voice, s) for s in CALIBRATION[lang]]
                se = self.converter.embedding([c.float() for c in clips])
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, se.float().cpu().numpy(), allow_pickle=False)
                self._src[voice] = se
        return self._src[voice]

    # -- speech -------------------------------------------------------------------------------------------------------

    def raw(self, voice: str, text: str, speed: float = 1.0):
        model, speaker = voice.split(":")
        return self.voices[model].synthesize(text, speaker, length_scale=speed)

    def say(self, text: str, voice: str, ref: str | None, speed: float = 1.0, tau: float = 0.3):
        """-> (float32 samples on the CPU, rate, synthesis seconds, conversion seconds)."""
        t0 = time.time()
        audio = trim(self.raw(voice, text, speed), self.rate)      # silence first: less for the converter to do
        self._sync()
        t1 = time.time()
        if ref and audio.numel() > 2048:
            audio = self.converter.convert(audio, self.source(voice), self.target(ref), tau=tau)
        audio = trim(audio.float().cpu(), self.rate, keep_s=0.03)
        t2 = time.time()
        return audio.numpy(), self.rate, t1 - t0, t2 - t1

    def _sync(self) -> None:
        if self.device != "cpu":
            self.torch.cuda.synchronize()

    def warm_up(self, refs: list[str]) -> None:
        for voice in [f"{m}:{s}" for m, v in self.voices.items() for s in v.speakers if s.isalpha()]:
            self.source(voice)
        for ref in refs:            # a few lengths, so the first real sentences do not pay for start-up work
            for text in ("नमस्ते।", CALIBRATION["enhi:hi"][0], CALIBRATION["enhi:hi"][0] + " " + CALIBRATION["enhi:hi"][1]):
                self.say(text, "enhi:hindimale", ref)

    def vram_mb(self) -> int:
        if self.device == "cpu":
            return 0
        return int(self.torch.cuda.max_memory_reserved() / 2 ** 20)


# ---------------------------------------------------------------------------------------------------------------------


def serve(args) -> None:
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    inp = os.fdopen(os.dup(0), "rb")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)                                   # libraries that print must not corrupt the message stream
    lock = threading.Lock()

    def send(ev: str, data: bytes = b"", **info) -> None:
        head = json.dumps({"ev": ev, **info}).encode()
        blob = struct.pack("<II", len(head), len(data)) + head + data
        with lock:
            view = memoryview(blob)
            while view:
                view = view[out.write(view):]

    def read_exact(n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            part = inp.read(n - len(buf))
            if not part:
                raise EOFError
            buf += part
        return buf

    jobs: "queue.Queue[dict | None]" = queue.Queue()

    def reader() -> None:
        try:
            while True:
                a, b = struct.unpack("<II", read_exact(8))
                msg = json.loads(read_exact(a))
                read_exact(b)
                if msg.get("op") == "quit":
                    break
                jobs.put(msg)
        except (EOFError, OSError, ValueError):
            pass
        jobs.put(None)

    threading.Thread(target=reader, daemon=True).start()
    try:
        engine = VoiceEngine(args.device, args.threads)
        engine.warm_up([p.name for p in engine.refs.iterdir() if p.is_dir()] if engine.refs.exists() else [])
    except Exception as exc:  # noqa: BLE001 - tell the app, which falls back to Piper
        send("error", text=f"{type(exc).__name__}: {exc}", fatal=True)
        return
    send("ready", device=engine.device, load_s=round(engine.load_s, 2), vram_mb=engine.vram_mb(), rate=engine.rate)
    while True:
        msg = jobs.get()
        if msg is None:
            break
        if msg.get("op") != "say":
            continue
        try:
            audio, rate, ts, tc = engine.say(str(msg["text"]), str(msg["voice"]), msg.get("ref"),
                                             float(msg.get("speed", 1.0)), float(msg.get("tau", 0.3)))
            send("audio", audio.astype("<f4").tobytes(), id=msg.get("id"), rate=rate,
                 ms=[round(ts * 1000), round(tc * 1000)])
        except Exception as exc:  # noqa: BLE001
            send("error", id=msg.get("id"), text=f"{type(exc).__name__}: {exc}")


def bench(args) -> None:
    import numpy as np

    engine = VoiceEngine(args.device, args.threads)
    print(f"device {engine.device}, loaded in {engine.load_s:.1f} s")
    engine.warm_up(["male", "female"])
    lines = {
        "en": ("enhi:{}", "can you make the payment today?"),
        "hi": ("enhi:hindi{}", "क्या आप आज पेमेंट कर पाएंगे?"),
        "bn": ("bn:{}", "আজ কি পেমেন্ট করতে পারবেন?"),
        "en-long": ("enhi:{}", "i understand, but the payment is already twenty days late, so could you pay it by friday?"),
        "hi-long": ("enhi:hindi{}", "मैं समझ सकता हूँ, लेकिन किस्त पहले ही बीस दिन लेट है, क्या आप शुक्रवार तक जमा कर देंगे?"),
        "bn-long": ("bn:{}", "আমি বুঝতে পারছি, কিন্তু কিস্তি এর মধ্যেই কুড়ি দিন দেরি হয়ে গেছে, শুক্রবারের মধ্যে দিতে পারবেন?"),
    }
    for agent in ("male", "female"):
        for name, (voice, text) in lines.items():
            runs = [engine.say(text, voice.format(agent), agent) for _ in range(4)]
            first = (runs[0][2] + runs[0][3]) * 1000
            runs = runs[1:]
            audio, rate = runs[-1][0], runs[-1][1]
            ts, tc = np.median([r[2] for r in runs]), np.median([r[3] for r in runs])
            print(f"{agent:6s} {name:8s} audio {audio.size / rate:4.2f} s | synth {ts * 1000:4.0f} ms + convert "
                  f"{tc * 1000:4.0f} ms = {(ts + tc) * 1000:4.0f} ms (first time {first:4.0f} ms)")
    print(f"peak VRAM reserved by PyTorch: {engine.vram_mb()} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    (bench if args.bench else serve)(args)


if __name__ == "__main__":
    main()
