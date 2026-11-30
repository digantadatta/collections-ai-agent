"""A WhatsApp demo call: only to somebody marked as a demo, the label always in the picture, exact sound blocks."""

import numpy as np
import pytest
from PIL import Image

from collector.engine import Engine, Runtime
from collector.whatsapp_link import VCAM_SIZE, Blocks, letterbox, to_16k_mono

from conftest import FakeAudio, FakeLLM, FakeSTT, FakeTTS
from test_engine import wait_for


def _engine(config, store, tmp_path, demo):
    record = {k: v for k, v in store.get("B001").items() if k not in ("status", "attempts")}
    store.upsert({**record, "demo": demo} if demo else record, "B001")
    audio = FakeAudio()
    engine = Engine(Runtime(config=config, store=store, stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), data_dir=tmp_path),
                    audio_factory=lambda: FakeAudio(), ring_timeout=2.0)
    engine._whatsapp_audio = lambda: audio
    engine.whatsapp = True
    engine.start(warm_up=False)
    return engine, audio


def test_only_a_demo_customer_may_be_called_over_whatsapp(config, store, tmp_path):
    engine, audio = _engine(config, store, tmp_path, False)
    try:
        engine.trigger_call("B001")
        ev, _ = wait_for(engine, "error")
        assert "demo" in ev["message"] and not audio.played
    finally:
        engine.shutdown()


def test_a_demo_call_starts_without_ringing_and_says_so_first(config, store, tmp_path):
    engine, audio = _engine(config, store, tmp_path, True)
    try:
        engine.trigger_call("B001")
        ev, seen = wait_for(engine, "transcript")
        assert "असली लोन नहीं" in ev["text"] and audio.ring_history in ([], [False])
        engine.hangup()
        wait_for(engine, "call_finished")
    finally:
        engine.shutdown()


@pytest.mark.parametrize("rate,channels", [(48000, 2), (44100, 2), (16000, 1), (96000, 8)])
def test_the_other_persons_sound_arrives_at_16k_mono(rate, channels):
    t = np.arange(rate) / rate
    tone = (np.sin(2 * np.pi * 300 * t) * 12000).astype("<i2")
    out = to_16k_mono(np.repeat(tone[:, None], channels, axis=1).tobytes(), rate, channels)
    assert abs(out.size - 16000) <= 2
    spectrum = np.abs(np.fft.rfft(out[:16000]))
    assert abs(int(spectrum.argmax()) - 300) <= 1


def test_blocks_are_exactly_20_ms_and_nothing_is_lost():
    got = []
    blocks = Blocks(got.append)
    rng = np.random.default_rng(1)
    data = rng.integers(-3000, 3000, 16000).astype(np.float32)
    k = 0
    while k < data.size:
        n = int(rng.integers(1, 700))
        blocks.add(data[k:k + n])
        k += n
    assert all(len(b) == 640 for b in got) and len(got) == 50
    assert np.array_equal(np.frombuffer(b"".join(got), "<i2"), data.astype("<i2"))


def test_the_ai_label_is_in_the_virtual_camera_picture():
    """The whole picture is shown, never a crop: the label is at its bottom edge."""
    picture = Image.new("RGB", (384, 480), (10, 10, 10))
    picture.paste((255, 255, 255), (0, 470, 384, 480))
    out = letterbox(picture)
    assert out.size == VCAM_SIZE and out.getpixel((320, 476)) == (255, 255, 255)


@pytest.mark.parametrize("default,expected", [(0, "Headphones"), (2, "Speakers")])
def test_you_listen_on_real_speakers_even_if_the_cable_is_the_default(monkeypatch, default, expected):
    import sounddevice as sd

    from collector import whatsapp_link

    devices = [{"name": n, "max_output_channels": 2, "hostapi": 0} for n in ("CABLE Input (VB-Audio)", "Headphones (HD Audio)", "Speakers (HD Audio)")]
    monkeypatch.setattr(sd, "query_devices", lambda *a: devices)
    monkeypatch.setattr(sd, "default", type("D", (), {"device": (0, default), "hostapi": 0})())
    assert whatsapp_link.your_speakers()[1].startswith(expected)


def test_the_end_of_the_whatsapp_call_is_noticed_once_it_is_certain():
    from collector.whatsapp_link import CallWatch

    states = iter([False, False, True, True, False, True, False, False, False, False])
    watch = CallWatch(lambda: next(states))
    assert [watch.over() for _ in range(9)] == [False] * 8 + [True]


def test_a_program_that_never_used_the_microphone_ends_nothing():
    from collector.whatsapp_link import CallWatch

    watch = CallWatch(lambda: False)
    assert not any(watch.over() for _ in range(50))


def test_when_whatsapp_hangs_up_the_app_does_too(config, store, tmp_path, monkeypatch):
    from collector import engine as mod

    class Over:
        n = 0

        def over(self):
            Over.n += 1
            return Over.n >= 2

    monkeypatch.setattr(mod, "CallWatch", Over)
    engine, _audio = _engine(config, store, tmp_path, True)
    try:
        engine.trigger_call("B001")
        ev, _ = wait_for(engine, "call_ended", timeout=8) if "timeout" in wait_for.__code__.co_varnames else wait_for(engine, "call_ended")
        assert ev["outcome"] == "borrower_hung_up"
    finally:
        engine.shutdown()


def test_a_normal_call_is_not_watched(config, store, tmp_path, monkeypatch):
    from collector import engine as mod

    monkeypatch.setattr(mod, "CallWatch", lambda: 1 / 0)
    engine, _audio = _engine(config, store, tmp_path, True)
    engine.whatsapp = False
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine.accept()
        wait_for(engine, "transcript")
        engine.hangup()
        wait_for(engine, "call_finished")
    finally:
        engine.shutdown()
