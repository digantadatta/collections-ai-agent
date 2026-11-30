"""One compressed file per call: nothing lost, nothing that was never heard, and never the customer's camera."""

import json
import time

import av
import numpy as np
import pytest
from PIL import Image

from collector import recorder as rec_mod
from collector.recorder import CallRecorder, read_voices


def _tone(hz, seconds, rate, level=0.4):
    t = np.arange(int(rate * seconds)) / rate
    return (np.sin(2 * np.pi * hz * t) * level * 32767).astype("<i2").tobytes()


def _strength(sound, hz, rate=24000):
    if sound.size < 100:
        return 0.0
    spectrum = np.abs(np.fft.rfft(sound)) / sound.size
    return float(spectrum[max(0, int(hz * sound.size / rate) - 3): int(hz * sound.size / rate) + 4].max())


@pytest.fixture
def rec(tmp_path):
    return CallRecorder(tmp_path, "abc123", "Rahul Sharma")


def _close(rec):
    rec.close({"outcome": "x"})
    rec.wait(30)
    return sorted(p.name for p in rec.dir.iterdir())


def test_a_voice_call_is_one_small_audio_file(rec):
    rec.mic(_tone(300, 20, 16000))
    rec.agent_audio(_tone(900, 20, 24000))
    assert _close(rec) == ["call.m4a", "call.txt", "timeline.jsonl"]
    raw = 20 * (16000 + 24000) * 2
    assert (rec.dir / "call.m4a").stat().st_size < raw / 8


def test_both_voices_are_in_it_and_can_be_told_apart(rec):
    rec.mic(_tone(300, 3, 16000))
    rec.agent_audio(_tone(900, 3, 24000))
    _close(rec)
    customer, agent = read_voices(rec.dir / "call.m4a")
    assert _strength(customer, 300) > 10 * _strength(customer, 900)
    assert _strength(agent, 900) > 10 * _strength(agent, 300)


def test_both_voices_are_heard_in_both_ears(rec):
    rec.mic(_tone(300, 3, 16000))
    rec.agent_audio(_tone(900, 3, 24000))
    _close(rec)
    with av.open(str(rec.dir / "call.m4a")) as f:
        sound = np.concatenate([x.to_ndarray() for x in f.decode(audio=0)], axis=1)
    for ear in sound:
        assert _strength(ear, 300) > 0.01 and _strength(ear, 900) > 0.01


def test_what_the_customer_interrupted_is_not_in_it(rec):
    rec.agent_audio(_tone(900, 10, 24000))
    time.sleep(0.4)
    rec.agent_cut()
    rec.mic(_tone(300, 8, 16000))
    _close(rec)
    _c, agent = read_voices(rec.dir / "call.m4a")
    assert _strength(agent[:6000], 900) > 0.05 and _strength(agent[24000:48000], 900) < 0.002


def test_after_an_interruption_the_next_words_are_not_pushed_back(rec):
    rec.agent_audio(_tone(900, 10, 24000))
    rec.agent_cut()
    rec.agent_audio(_tone(900, 1, 24000))
    assert rec._segments[-1][0] < 24000


def test_a_video_call_is_one_video_file_with_sound(rec):
    rec.agent_audio(_tone(900, 2, 24000))
    for k in range(30):
        rec.frame(Image.new("RGB", (384, 480), (k * 8, 100, 100)))
        time.sleep(0.02)
    assert _close(rec) == ["call.mp4", "call.txt", "timeline.jsonl"]
    with av.open(str(rec.dir / "call.mp4")) as f:
        assert f.streams.video[0].codec_context.name == "h264" and f.streams.audio[0].codec_context.name == "aac"
        times = [float(x.pts * x.time_base) for x in f.decode(video=0)]
    assert len(times) >= 20 and all(b > a for a, b in zip(times, times[1:]))
    assert abs((times[-1] - times[0]) - 29 * 0.02) < 0.5                  # real time, not sped up


def test_utterances_are_places_in_the_call_not_files(rec):
    rec.mic(_tone(300, 5, 16000))
    assert rec.utterance(b"\0\0" * 16000) == "utt_01"
    names = _close(rec)
    assert not any(n.endswith(".wav") for n in names)
    [u] = [x for x in map(json.loads, (rec.dir / "timeline.jsonl").read_text(encoding="utf-8").splitlines()) if x["kind"] == "utterance"]
    assert (u["start"], u["end"]) == (4.0, 5.0)


def test_if_compressing_fails_the_sound_is_kept(rec, monkeypatch):
    rec.mic(_tone(300, 1, 16000))
    monkeypatch.setattr(rec_mod, "check", lambda *a: 1 / 0)
    names = _close(rec)
    assert "customer.part" in names and "agent.part" in names and not {"call.m4a", "call.mp4"} & set(names)


def test_a_broken_result_is_noticed_before_anything_is_deleted(tmp_path, rec):
    rec.mic(_tone(300, 2, 16000))
    _close(rec)
    with pytest.raises(ValueError):
        rec_mod.check(rec.dir / "call.m4a", 60.0, False)
    with pytest.raises(Exception):
        rec_mod.check(rec.dir / "call.m4a", 2.0, True)


def test_a_call_with_no_sound_at_all_does_not_crash(rec):
    assert "call.txt" in _close(rec)


def test_the_customers_own_picture_never_reaches_the_recording():
    """The window records the picture before the customer's small self-view is pasted into it."""
    import inspect

    from collector.gui import App

    code = inspect.getsource(App._draw_video)
    assert code.index("record_frame(picture.copy())") < code.index("picture.paste(small")


def test_nothing_is_recorded_after_the_end(rec):
    rec.mic(_tone(300, 1, 16000))
    rec.close()
    rec.mic(_tone(300, 1, 16000)), rec.agent_audio(_tone(1, 1, 24000)), rec.frame(Image.new("RGB", (8, 8)))
    rec.event("late")
    rec.wait(30)
    customer, _a = read_voices(rec.dir / "call.m4a")
    assert abs(customer.size / 24000 - 1.0) < 0.2
