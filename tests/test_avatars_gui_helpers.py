"""The caller pictures exist and are valid, and the engine survives a bad microphone block."""

import struct
import time

import pytest

from collector import avatars
from collector.engine import Engine, Runtime

from conftest import FakeAudio, FakeLLM, FakeSTT, FakeTTS
from test_engine import wait_for


def _png_size(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


@pytest.mark.parametrize("gender,name", [("male", "rohit"), ("female", "riya")])
def test_each_caller_has_a_picture_and_a_round_avatar(gender, name):
    assert avatars.caller_key(gender) == name
    full, small = avatars.picture_path(gender), avatars.avatar_path(gender)
    assert full is not None and small is not None, "run scripts/make_caller_pictures.py"
    assert _png_size(full) == (768, 768)
    assert _png_size(small) == (132, 132)


def test_the_two_callers_look_different():
    assert avatars.picture_path("male").read_bytes() != avatars.picture_path("female").read_bytes()


def test_unknown_gender_falls_back_to_rohit():
    assert avatars.caller_key("other") == "rohit"


def test_the_app_icon_exists():
    icon = avatars.icon_path()
    assert icon is not None and icon.read_bytes()[:4] == b"\x00\x00\x01\x00"   # ICO header


def test_a_failing_microphone_block_does_not_end_the_call(config, store, tmp_path):
    rt = Runtime(config=config, store=store, stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), data_dir=tmp_path)
    audio = FakeAudio()
    engine = Engine(rt, audio_factory=lambda: audio, ring_timeout=2.0)
    engine.headphones = True
    engine.start(warm_up=False)
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine.accept()
        wait_for(engine, "transcript")                   # the agent has greeted: the call is live
        calls = []

        async def failing_on_mic(chunk):
            calls.append(len(chunk))
            raise RuntimeError("bad block")

        engine.session.on_mic = failing_on_mic
        audio.on_block(b"\x00\x00" * 320)
        audio.on_block(b"\x00\x00" * 320)                # a second block still gets handled: the loop survived
        deadline = time.monotonic() + 3
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(calls) == 2
        engine.hangup()
        wait_for(engine, "call_finished")
    finally:
        engine.shutdown()


def test_every_call_is_recorded_with_audio_timeline_and_utterance_clips(config, store, tmp_path):
    import json

    rt = Runtime(config=config, store=store, stt=FakeSTT(["yes this is Rahul"]), llm=FakeLLM(), tts=FakeTTS(),
                 data_dir=tmp_path)
    audio = FakeAudio()
    engine = Engine(rt, audio_factory=lambda: audio, ring_timeout=2.0)
    engine.headphones = True
    engine.start(warm_up=False)
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine.accept()
        rec_event, _ = wait_for(engine, "recording")
        wait_for(engine, "transcript")
        audio.on_block(b"\x01\x00" * 480)                  # the customer's microphone
        engine.session.rec.utterance(b"\x02\x00" * 1600)   # a clip handed to speech recognition
        engine.hangup()
        wait_for(engine, "call_finished")
    finally:
        engine.shutdown()

    folder = tmp_path / "recordings"
    [call_dir] = [d for d in folder.iterdir() if d.is_dir()]
    assert str(call_dir) == rec_event["path"] and "RahulSharma" in call_dir.name
    end = time.monotonic() + 15
    while not (call_dir / "call.m4a").exists() and time.monotonic() < end:
        time.sleep(0.05)
    while list(call_dir.glob("*.part")) and time.monotonic() < end:
        time.sleep(0.05)
    assert sorted(p.name for p in call_dir.iterdir()) == ["call.m4a", "call.txt", "timeline.jsonl"]
    kinds = [json.loads(l)["kind"] for l in (call_dir / "timeline.jsonl").read_text(encoding="utf-8").splitlines()]
    assert kinds[0] == "call_start" and kinds[-1] == "call_end"
    assert "AGENT:" in (call_dir / "call.txt").read_text(encoding="utf-8")


def test_recording_can_be_switched_off(config, store, tmp_path):
    config.calling.record_calls = False
    rt = Runtime(config=config, store=store, stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), data_dir=tmp_path)
    audio = FakeAudio()
    engine = Engine(rt, audio_factory=lambda: audio, ring_timeout=2.0)
    engine.start(warm_up=False)
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine.accept()
        wait_for(engine, "transcript")
        engine.hangup()
        wait_for(engine, "call_finished")
    finally:
        engine.shutdown()
    assert not (tmp_path / "recordings").exists()
