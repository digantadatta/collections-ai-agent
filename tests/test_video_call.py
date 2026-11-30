"""The video call: English only, picture follows the sound, never holds the call up, and what the camera may and may not do."""

import asyncio
import importlib.util
import io
import json
import struct
import sys
import textwrap
import time

import pytest
from PIL import Image

from collector.engine import Engine, Runtime
from collector.session import _CAMERA_ON, _OTHERS_THERE, CallSession
from collector.video_call import FPS, Clip, VideoHelper
from collector.video_look import LABEL, SIZE, Connection, call_picture

from conftest import ROOT, FakeAudio, FakeLLM, FakeSTT, FakeTTS
from test_engine import wait_for


def _jpg(color=(90, 120, 200), size=(512, 512)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


# -- the look ------------------------------------------------------------------------------------------------------

def test_the_connection_is_good_almost_all_the_time():
    for seed in range(20):
        c = Connection(seed)
        samples = [c.at(i / 10) for i in range(6000)]                  # ten minutes
        bad = sum(level > 0 for level, _f in samples) / len(samples)
        frozen = sum(f for _l, f in samples) / len(samples)
        assert 0.01 < bad < 0.10 and frozen < 0.03
        assert all(c.at(i / 10)[0] == 0 for i in range(0, 119))       # never at the very start


def test_a_dip_is_short():
    c, run, longest = Connection(3), 0, 0
    for i in range(6000):
        run = run + 1 if c.at(i / 10)[0] > 0 else 0
        longest = max(longest, run)
    assert 0 < longest <= 31


def test_the_connection_effect_can_be_switched_off():
    c = Connection(1, enabled=False)
    assert all(c.at(t) == (0.0, False) for t in range(0, 600))


@pytest.mark.parametrize("level", [0.0, 0.4, 1.0])
def test_the_ai_label_stays_readable_however_bad_the_connection(level):
    """It is drawn after the effects: the label area must be identical to a perfect connection's."""
    frame = Image.new("RGB", (512, 512), (128, 128, 128))
    box = (8, SIZE[1] - 45, 50, SIZE[1] - 8)
    reference, picture = call_picture(frame, 0.0).crop(box), call_picture(frame, level).crop(box)
    bright = lambda im: sum(p > 235 for p in im.convert("L").tobytes())  # noqa: E731
    assert picture.size == reference.size and bright(reference) > 12
    assert abs(bright(picture) - bright(reference)) <= 3
    assert "AI" in LABEL


def test_the_picture_has_the_size_of_a_phone_video():
    assert call_picture(Image.new("RGB", (1024, 1024))).size == SIZE


# -- which frame is shown ----------------------------------------------------------------------------------------------

def _helper(**kw):
    h = VideoHelper(ROOT, **kw)
    h.state = "ready"
    return h


def test_the_frame_follows_the_sound():
    h = _helper()
    clip = Clip(1, 50, [bytes([i]) for i in range(50)], start=1000)
    h._clips = [clip]
    assert h.speaking_frame(999) is None                          # not started yet
    assert h.speaking_frame(1000) == bytes([0])
    assert h.speaking_frame(1000 + 24000) == bytes([12])          # one second later: 12.5 frames
    assert h.speaking_frame(1000 + int(50 * 24000 / FPS)) is None     # finished


def test_a_late_frame_holds_the_last_one_instead_of_going_blank():
    h = _helper()
    h._clips = [Clip(1, 50, [b"a", b"b"], start=0)]
    assert h.speaking_frame(24000) == b"b"


def test_idle_movement_has_no_jump():
    h = _helper()
    h.idle = [bytes([i]) for i in range(10)]
    shown = [h.idle_frame(k / FPS + 0.001)[0] for k in range(60)]
    assert all(abs(a - b) <= 1 for a, b in zip(shown, shown[1:])) and set(shown) == set(range(10))


def test_a_slow_card_gets_a_longer_head_start_and_a_fast_one_almost_none():
    h = _helper()
    h.fps = 40.0
    assert h.head_start(100) == 2
    h.fps = 10.0
    assert 20 <= h.head_start(100) <= 40
    assert h.head_start(2) == 2


async def test_the_voice_is_never_held_back_for_long():
    h = _helper()
    h.fps = 5.0
    started = time.monotonic()
    await h.wait_for(Clip(1, 100))                                # no frame ever comes
    assert time.monotonic() - started < 3.0


def test_interrupting_drops_the_picture_too():
    h = _helper()
    h._clips = [Clip(1, 50, [b"x"] * 50, start=0)]
    h.cancel()
    assert h.speaking_frame(100) is None


# -- the helper process --------------------------------------------------------------------------------------------------

FAKE_SERVER = textwrap.dedent("""
    import json, struct, sys
    def send(ev, data=b"", **k):
        h = json.dumps({"ev": ev, **k}).encode()
        sys.stdout.buffer.write(struct.pack("<II", len(h), len(data)) + h + data); sys.stdout.buffer.flush()
    while True:
        head = sys.stdin.buffer.read(8)
        if len(head) < 8: break
        a, b = struct.unpack("<II", head)
        m = json.loads(sys.stdin.buffer.read(a)); d = sys.stdin.buffer.read(b)
        if m["op"] == "face":
            send("idle", b"I0", i=0, n=2); send("idle", b"I1", i=1, n=2); send("ready", fps=50.0)
        elif m["op"] == "say":
            if m["emotion"] == 0: sys.exit(3)
            for i in range(len(d) // 2 * 25 // 48000): send("frame", b"F%d" % i, id=m["id"], i=i, n=0)
        elif m["op"] == "camera" and m["on"]:
            send("cues", present=True, others=True, looking=True, mood="upset")
""")


@pytest.fixture
def helper(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    seen = []
    h = VideoHelper(tmp_path, python=sys.executable, script=script, on_event=seen.append)
    h.seen = seen
    h.start(tmp_path / "face.png")
    _until(lambda: h.ready)
    yield h
    h.stop()


def _until(cond, seconds=5.0):
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_the_helper_answers_with_frames(helper):
    clip = helper.say(b"\0\0" * 24000, 4, first=True)
    _until(lambda: len(clip.frames) == 12)
    assert clip.frames[3] == b"F3" and helper.idle == [b"I0", b"I1"]


def test_a_helper_that_dies_leaves_a_voice_call(helper):
    helper.say(b"\0\0" * 24000, 0)                   # the fake crashes on this
    _until(lambda: helper.state == "error")
    assert helper.say(b"\0\0" * 100) is None
    helper.camera(True)                             # must not raise


def test_a_missing_helper_is_not_an_error(tmp_path):
    h = VideoHelper(tmp_path)
    assert not h.installed(None) and not h.installed(tmp_path / "x.png")
    h.start(tmp_path / "x.png")
    assert h.state == "error" and h.say(b"\0\0") is None


# -- in a call -----------------------------------------------------------------------------------------------------------

def _engine(config, store, tmp_path, language="en"):
    b = store.get("B001")
    store.update("B001", language=language)
    rt = Runtime(config=config, store=store, stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), data_dir=tmp_path)
    audio = FakeAudio()
    engine = Engine(rt, audio_factory=lambda: audio, ring_timeout=2.0)
    return engine, audio, b


@pytest.mark.parametrize("language,expected", [("en", True), ("hi", True), ("hinglish", True), ("bn", True), ("auto", True)])
def test_video_works_in_every_call_language(config, store, tmp_path, language, expected):
    engine, _a, _b = _engine(config, store, tmp_path, language)
    engine.video.state, engine.video_wanted = "ready", True
    engine.session = type("S", (), {"borrower": store.get("B001")})()
    assert engine.video_live() is expected


def test_video_carries_on_when_the_call_switches_to_bengali(config, store, tmp_path):
    engine, _a, _b = _engine(config, store, tmp_path)
    engine.video.state, engine.video_wanted = "ready", True
    s = type("S", (), {"borrower": store.get("B001")})()
    engine.session = s
    assert engine.video_live()
    s.borrower = {**s.borrower, "language": "bn"}
    assert engine.video_live()


def test_no_video_unless_it_was_asked_for(config, store, tmp_path):
    engine, _a, _b = _engine(config, store, tmp_path)
    engine.video.state = "ready"
    engine.session = type("S", (), {"borrower": store.get("B001")})()
    assert not engine.video_live()


def test_the_camera_cannot_be_opened_outside_a_video_call(config, store, tmp_path):
    engine, _a, _b = _engine(config, store, tmp_path)
    opened = []
    engine.video.camera = lambda on, **k: opened.append(on)
    engine.set_camera(True)
    assert engine.camera_on is False and True not in opened


def test_the_agents_sound_still_plays_when_video_fails_mid_call(config, store, tmp_path):
    engine, audio, _b = _engine(config, store, tmp_path)
    engine.headphones, engine.video_wanted, engine.video.state = True, True, "ready"
    engine.video.say = lambda *a, **k: None
    engine.start(warm_up=False)
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine.accept()
        wait_for(engine, "transcript")
        _until(lambda: len(audio.played) > 0)
    finally:
        engine.hangup()
        wait_for(engine, "call_finished")
        engine.shutdown()


# -- the customer's camera ------------------------------------------------------------------------------------------------

def _session(config, store, tmp_path, llm=None, language="en", recorder=None):
    store.update("B001", language=language)
    sent = []

    async def send_json(ev):
        sent.append(ev)

    async def send_audio(pcm):
        pass

    s = CallSession(config, store, store.get("B001"), FakeSTT(), llm or FakeLLM(), FakeTTS(), send_json, send_audio,
                    calls_path=str(tmp_path / "calls.jsonl"), events_path=str(tmp_path / "events.jsonl"), recorder=recorder)
    s.sent = sent
    s.said = lambda: [e["text"] for e in sent if e["type"] == "transcript" and e["role"] == "bot"]
    return s


async def test_cues_are_ignored_until_the_customer_turns_the_camera_on(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s.on_video_cues({"present": True, "mood": "upset"})
    assert s._cues == {} and s._camera_note() == ""


async def test_turning_the_camera_on_is_acknowledged_once_and_honestly(config, store, tmp_path):
    config.calling.record_customer_camera = False
    s = _session(config, store, tmp_path)
    for on in (True, False, True):
        s.on_camera(on)
    await asyncio.sleep(0.4)
    assert s.said().count(_CAMERA_ON["en"]) == 1
    assert all(w in _CAMERA_ON["en"] for w in ("can see you", "isn't recorded", "turn it off"))


async def test_when_the_camera_is_recorded_the_customer_is_told_so(config, store, tmp_path):
    from collector.session import _CAMERA_ON_RECORDED

    config.calling.record_customer_camera = True
    s = _session(config, store, tmp_path)
    s.on_camera(True)
    await asyncio.sleep(0.4)
    assert s.said() == [_CAMERA_ON_RECORDED["en"]] and "is recorded" in s.said()[0]
    config.calling.record_customer_camera = False


async def test_turning_it_off_forgets_what_was_seen(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s.on_camera(True)
    s.on_video_cues({"present": True, "mood": "upset"})
    assert s._camera_note()
    s.on_camera(False)
    assert s._cues == {} and s._camera_note() == ""


@pytest.mark.parametrize("cues,word", [({"mood": "upset"}, "gentle"), ({"mood": "tense"}, "frustrating"),
                                       ({"mood": "happy"}, "warm"), ({"looking": False}, "short"), ({"present": False}, "out of view")])
async def test_each_cue_changes_the_manner(config, store, tmp_path, cues, word):
    s = _session(config, store, tmp_path)
    s.on_camera(True)
    s.on_video_cues({"present": True, "others": False, "looking": True, "mood": "neutral", **cues})
    assert word in s._camera_note()


async def test_an_upset_customer_is_not_pressed_and_their_face_is_not_described(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s.on_camera(True)
    s.on_video_cues({"present": True, "looking": True, "mood": "upset"})
    assert "Do not press" in s._camera_note() and "do not describe their face" in s._camera_note()


async def test_the_camera_works_in_a_bengali_video_call(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="bn")
    s.on_camera(True)
    s._camera_said = True
    s.on_video_cues({"present": True, "mood": "upset", "others": True})
    s._identity_ok = True
    assert "upset" in s._camera_note()
    assert await s._others_first("হ্যাঁ") and s.said()[-1] == _OTHERS_THERE["bn"]


async def test_with_someone_else_in_view_the_loan_waits_for_an_ok(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s._stage, s._identity_ok = "consent", True
    s.on_camera(True)
    s._camera_said = True
    s.on_video_cues({"present": True, "others": True, "looking": True, "mood": "neutral"})
    handled, _n = await s._guided_step("Yes, sure")
    assert handled and s.said()[-1] == _OTHERS_THERE["en"] and s.executor.consent is None
    assert not any(w in _OTHERS_THERE["en"].lower() for w in ("loan", "emi", "overdue", "payment", "due"))
    handled, _n = await s._guided_step("Yes, it's fine")
    assert handled and s.executor.consent is True                      # asked once, then they decide


async def test_with_someone_else_in_view_a_no_reveals_nothing(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s._stage, s._identity_ok = "consent", True
    s.on_camera(True)
    s.on_video_cues({"present": True, "others": True})
    await s._guided_step("Yes, sure")
    await s._guided_step("No, call me later")
    assert s.executor.consent is not True and not any("overdue" in t.lower() for t in s.said())


async def test_what_the_camera_saw_is_not_kept_anywhere(config, store, tmp_path):
    from collector.recorder import CallRecorder

    rec = CallRecorder(tmp_path / "rec", "abc", "Test")
    s = _session(config, store, tmp_path, llm=FakeLLM([("I understand. Take your time.", [])]), recorder=rec)
    s.on_camera(True)
    s._camera_said = True
    s.on_video_cues({"present": True, "looking": True, "mood": "upset"})
    await s.finish("no_resolution")
    rec.close({})
    kept = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "rec").rglob("*.jsonl"))
    kept += (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "upset" not in kept and "mood" not in kept
    assert '"customer_camera"' in kept and not list((tmp_path / "rec").rglob("*.jp*g"))


async def test_a_nod_or_a_smile_never_saves_a_promise(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s.on_camera(True)
    for _ in range(50):
        s.on_video_cues({"present": True, "looking": True, "mood": "happy", "nod": True})
    assert s.executor.promise is None and s.executor.consent is None


# -- what counts as a cue (the helper's own logic) ---------------------------------------------------------------------------

def _cue_logic():
    spec = importlib.util.spec_from_file_location("cues", ROOT / "video" / "engine" / "cues.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CueLogic()


NORMAL = {"smile": 0.1, "frown": 0.05, "brow_down": 0.1, "brow_inner_up": 0.1, "eyes_closed": 0.1, "yaw": 0.0, "pitch": 0.0}


def _feed(logic, t, seconds, faces=1, **change):
    out = {}
    for k in range(int(seconds * 5)):
        out = logic.update(t + k / 5, faces, {**NORMAL, **change} if faces else None)
    return t + seconds, out


def test_a_naturally_stern_face_is_not_read_as_tense():
    """Everyone is compared with their own normal, not with some average person."""
    logic, t = _cue_logic(), 0.0
    t, _ = _feed(logic, t, 5, brow_down=0.6, frown=0.5)
    t, out = _feed(logic, t, 5, brow_down=0.6, frown=0.5)
    assert out["mood"] == "neutral"


def test_a_lasting_change_counts_and_a_passing_one_does_not():
    logic, t = _cue_logic(), 0.0
    t, _ = _feed(logic, t, 5)
    t, out = _feed(logic, t, 0.4, frown=0.9)
    assert out["mood"] == "neutral"
    t, _ = _feed(logic, t, 4)
    t, out = _feed(logic, t, 6, frown=0.9)
    assert out["mood"] == "upset"


def test_gone_looking_away_and_company():
    logic, t = _cue_logic(), 0.0
    t, _ = _feed(logic, t, 5)
    t, out = _feed(logic, t, 2, faces=2)
    assert out["others"] is True
    t, out = _feed(logic, t, 6, yaw=50.0)
    assert out["looking"] is False and out["others"] is False
    t, out = _feed(logic, t, 2, faces=0)
    assert out["present"] is False


def test_cues_hold_nothing_that_could_identify_anyone():
    logic, t = _cue_logic(), 0.0
    _t, out = _feed(logic, t, 8)
    assert set(out) == {"present", "others", "looking", "mood", "scene"}
    assert out["mood"] in {"neutral", "happy", "upset", "tense"}
    assert json.dumps(out)


# -- personality -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("gender", ["male", "female"])
def test_each_agent_has_a_personality_without_a_made_up_life(config, store, gender):
    from collector.prompt import _PERSONALITY, build_system_prompt

    config.set_agent_gender(gender)
    prompt = build_system_prompt(config, store.get("B001"))
    assert _PERSONALITY[gender] in prompt and _PERSONALITY["male"] != _PERSONALITY["female"]
    assert "stop collecting for this turn" in prompt
    assert "never pretend to" in prompt and "Never claim to be human" in prompt
    assert "do not use their trouble" in prompt


# -- a demo call to a real person ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("language,words", [("en", "no real loan"), ("hi", "कोई असली लोन नहीं"), ("hinglish", "कोई असली लोन नहीं"),
                                            ("auto", "कोई असली लोन नहीं"), ("bn", "কোনো আসল লোন নেই")])
def test_a_demo_call_says_first_that_nothing_is_owed(config, store, language, words):
    from collector.prompt import opening_line

    b = {**store.get("B001"), "language": language}
    demo = opening_line(config, {**b, "demo": True})
    assert words in demo[:120] and demo.endswith(opening_line(config, b)[-30:])
    assert words not in opening_line(config, b)


def test_the_demo_mark_survives_saving_the_form():
    from collector.borrowers import validate_customer

    data = {"name": "A", "phone": "+910000000000", "loan_id": "X", "emi_amount": "1", "late_fee": "0", "outstanding_amount": "1",
            "due_date": "2026-11-01", "demo": True}
    assert validate_customer(data, False)[0].get("demo") is True
    assert "demo" not in validate_customer({**data, "demo": False}, False)[0]


def test_resetting_keeps_a_copy_of_what_was_there(store):
    store.update("B001", status_text="PTP on 7th Dec")
    store.reset()
    copy = store.state_path.with_name("state.before-reset.json")
    assert not store.state_path.exists() and "PTP on 7th Dec" in copy.read_text(encoding="utf-8")


async def test_hindi_video_lines_are_in_hindi(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="hi")
    s.on_camera(True)
    await asyncio.sleep(0.4)
    assert any("कैमरा" in t for t in s.said())
    s.on_video_cues({"present": True, "mood": "upset"})
    assert "gentle" in s._camera_note()


# -- where they are, very roughly ------------------------------------------------------------------------------------------

def _cues_module():
    spec = importlib.util.spec_from_file_location("cues", ROOT / "video" / "engine" / "cues.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_scenes_are_a_closed_list_without_anything_personal():
    scenes = _cues_module().SCENES
    assert set(scenes) == {"home", "office", "vehicle", "outdoors"}
    words = " ".join(p for ps in scenes.values() for p in ps).lower()
    assert not any(w in words for w in ("rich", "poor", "expensive", "luxury", "temple", "mosque", "church", "ill", "hospital", "old", "woman", "man "))


def test_a_scene_needs_several_sure_looks_in_a_row():
    logic = _cues_module().SceneLogic()
    sure, unsure = {"home": 0.95, "office": 0.05}, {"home": 0.6, "office": 0.4}
    assert [logic.update(sure) for _ in range(3)] == ["unknown", "unknown", "home"]
    assert logic.update({"home": 0.1, "office": 0.9}) == "home"          # one odd look changes nothing
    logic2 = _cues_module().SceneLogic()
    assert all(logic2.update(unsure) == "unknown" for _ in range(10))


def test_only_the_part_around_the_face_is_looked_at():
    import numpy as np

    rgb = np.zeros((1000, 2000, 3), np.uint8)
    rgb[:, :600] = 255                                                     # a chat list on the left
    part = _cues_module().around_face(rgb, (0.70, 0.4, 0.78, 0.56))
    assert part.size and part.max() == 0


@pytest.mark.parametrize("language,word", [("en", "at home"), ("hi", "घर पर")])
async def test_one_remark_about_the_room_and_only_once(config, store, tmp_path, language, word):
    s = _session(config, store, tmp_path, language=language)
    s._stage, s._identity_ok, s._camera, s._camera_said = "consent", True, True, True
    s.on_video_cues({"present": True, "others": False, "looking": True, "mood": "neutral", "scene": "home"})
    await s._guided_step("Yes, sure" if language == "en" else "हाँ बताइए")
    assert word in s.said()[-1] and s._scene_remark() == ""


async def test_the_day_off_is_mentioned_on_a_sunday_at_home_only(config, store, tmp_path, monkeypatch):
    from datetime import datetime

    for day, scene, expected in ((29, "home", True), (30, "home", False), (29, "office", False)):
        s = _session(config, store, tmp_path)
        s._camera = True
        s.on_video_cues({"present": True, "scene": scene})
        monkeypatch.setattr(type(config.calling), "now", lambda self, d=day: datetime(2026, 11, d, 12))
        assert ("Sunday" in s._scene_remark()) is expected


async def test_somebody_in_a_vehicle_is_asked_first_and_hears_nothing_about_money(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s._stage, s._identity_ok, s._camera, s._camera_said = "consent", True, True, True
    s.on_video_cues({"present": True, "others": False, "scene": "vehicle"})
    await s._guided_step("Yes, sure")
    assert "driving" in s.said()[-1] and "rupees" not in s.said()[-1] and s.executor.consent is None


async def test_no_camera_no_remark(config, store, tmp_path):
    s = _session(config, store, tmp_path)
    s._cues = {"scene": "home"}
    assert s._scene_remark() == ""


def test_looking_away_or_out_of_view_for_a_second_is_nothing():
    logic, t = _cue_logic(), 0.0
    t, _ = _feed(logic, t, 5)
    _t, out = _feed(logic, t, 0.9, faces=0)
    assert out["present"] is True


async def test_silence_is_counted_from_the_end_of_the_agents_line(config, store, tmp_path, monkeypatch):
    from collector import session as mod

    monkeypatch.setattr(mod, "_IDLE_PROMPT_AFTER_S", 1.5)
    s = _session(config, store, tmp_path)
    s._last_activity = time.monotonic() - 20            # handed over long ago, finished speaking just now
    s._playback_end = time.monotonic()
    task = asyncio.create_task(s._idle_watch())
    await asyncio.sleep(1.2)
    early = list(s.said())
    await asyncio.sleep(1.5)
    task.cancel()
    assert early == [] and len(s.said()) == 1


@pytest.mark.parametrize("language,word", [("hi", "चुप रहने से"), ("en", "Staying quiet")])
async def test_silent_on_video_is_called_out_then_escalated(config, store, tmp_path, monkeypatch, language, word):
    from collector import session as mod

    monkeypatch.setattr(mod, "_IDLE_PROMPT_AFTER_S", 0.2)
    s = _session(config, store, tmp_path, language=language)
    s._stage, s._identity_ok, s._camera, s._camera_said = "model", True, True, True
    s.executor.dispatch("record_consent", {"consented": True})
    s.on_video_cues({"present": True, "scene": "unknown"})
    await asyncio.wait_for(s._idle_watch(), 12)
    assert word in s.said()[0] and s.executor.outcome == "escalated_strategy"


async def test_the_silence_line_says_nothing_before_they_agreed_to_talk(config, store, tmp_path, monkeypatch):
    from collector import session as mod

    monkeypatch.setattr(mod, "_IDLE_PROMPT_AFTER_S", 0.2)
    s = _session(config, store, tmp_path, language="hi")
    s._camera = s._camera_said = True
    s.on_video_cues({"present": True})
    task = asyncio.create_task(s._idle_watch())
    await asyncio.sleep(1.4)
    task.cancel()
    assert s.said() and "पेमेंट" not in s.said()[0]


def test_the_silence_line_is_never_an_insult():
    from collector.session import _SILENT

    assert not any(w in " ".join(_SILENT.values()).lower() for w in ("गूंग", "गूँग", "बहर", "mute", "dumb", "stupid"))


@pytest.mark.parametrize("text", ["मैं साथ दिसंबर को 50 दूंगा", "7 दिसंबर को 50 रुपये भरूंगा", "50 देंगे सात दिसंबर को"])
def test_a_number_that_makes_no_sense_is_asked_about_not_replaced_by_the_full_amount(text):
    from datetime import date

    from collector.negotiation import Deal, hear

    deal = Deal(8950, 4475, date(2026, 12, 14))
    deal.take(hear(text, date(2026, 11, 29), date(2026, 12, 14), None))
    assert deal.date == date(2026, 12, 7) and deal.amount is None and deal.partial


def test_a_day_number_is_not_mistaken_for_an_amount():
    from datetime import date

    from collector.negotiation import Deal, hear

    deal = Deal(8950, 4475, date(2026, 12, 14))
    deal.take(hear("मैं 7 तारीख को दूंगा", date(2026, 11, 29), date(2026, 12, 14), None))
    assert deal.date == date(2026, 12, 7) and not deal.partial
