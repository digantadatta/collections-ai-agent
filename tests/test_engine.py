import queue
import time

import pytest

from collector.engine import Engine, Runtime

from conftest import FakeAudio, FakeLLM, FakeSTT, FakeTTS


@pytest.fixture
def engine(config, store, tmp_path):
    rt = Runtime(config=config, store=store, stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), data_dir=tmp_path)
    audio = FakeAudio()
    eng = Engine(rt, audio_factory=lambda: audio, ring_timeout=0.6)
    eng.fake_audio = audio
    eng.start(warm_up=False)
    yield eng
    eng.shutdown()


def wait_for(engine, wanted, timeout=6.0):
    """Collect events until one of type `wanted` arrives."""
    seen, deadline = [], time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            event = engine.events.get(timeout=0.1)
        except queue.Empty:
            continue
        seen.append(event)
        if event["type"] == wanted:
            return event, seen
    raise AssertionError(f"never saw {wanted!r}; got {[e['type'] for e in seen]}")


def test_trigger_rings_the_customer_phone_then_accept_starts_the_call(engine, store):
    assert engine.trigger_call("B001")
    incoming, _ = wait_for(engine, "incoming")
    assert incoming["borrower"]["name"] == "Rahul Sharma" and engine.fake_audio.ringing
    engine.accept()
    wait_for(engine, "status")                              # connected
    assert engine.fake_audio.ring_history == [True, False]
    wait_for(engine, "transcript")                          # the agent speaks first
    assert len(engine.fake_audio.played) > 0
    engine.hangup()
    ended, _ = wait_for(engine, "call_ended")
    wait_for(engine, "call_finished")
    assert ended["outcome"] == "borrower_hung_up" and not engine.active
    assert store.get("B001")["status_text"] == "Hung up, follow up"
    assert engine.fake_audio.closed


def test_declining_is_logged(engine, store):
    engine.trigger_call("B002")
    wait_for(engine, "incoming")
    engine.decline()
    ended, _ = wait_for(engine, "call_ended")
    assert ended["outcome"] == "declined" and ended["status_text"] == "Declined the call"
    wait_for(engine, "call_finished")
    assert store.get("B002")["next_follow_up"]


def test_unanswered_call_times_out(engine, store):
    engine.trigger_call("B003")
    wait_for(engine, "incoming")
    ended, _ = wait_for(engine, "call_ended")
    assert ended["outcome"] == "no_answer"
    wait_for(engine, "call_finished")


def test_do_not_call_customers_are_blocked(engine, store):
    store.update("B004", do_not_call=True)
    engine.trigger_call("B004")
    err, _ = wait_for(engine, "error")
    assert err["fatal"] and "do-not-call" in err["message"]
    wait_for(engine, "call_finished")


def test_attempt_limit_per_day_is_enforced(engine, store):
    for _ in range(3):
        store.add_attempt("B005")
    engine.trigger_call("B005")
    err, _ = wait_for(engine, "error")
    assert "3 times today" in err["message"]
    wait_for(engine, "call_finished")


def test_only_one_call_at_a_time(engine):
    assert engine.trigger_call("B001")
    wait_for(engine, "incoming")
    assert not engine.trigger_call("B002")
    engine.decline()
    wait_for(engine, "call_finished")


def test_switching_agent_changes_name_and_voice(engine):
    assert engine.set_agent_gender("female")
    assert engine.rt.config.company.agent_name == "Riya"
    assert (engine.rt.data_dir / "settings.json").exists()
    wait_for(engine, "status_info")   # the voice reload finishes in the background
    assert engine.set_agent_gender("male")
    assert engine.rt.config.company.agent_name == "Rohit"
    wait_for(engine, "status_info")
