from datetime import date, timedelta

import numpy as np

from collector.audio import FRAME_BYTES, Endpointer, resample
from collector.borrowers import validate_customer
from collector.config import load_config
from collector.prompt import adapt_gender, build_system_prompt, opening_line

from conftest import ROOT

GOOD_FORM = {
    "name": "Test Person", "name_hi": "", "phone": "+91 98000 00099", "language": "hinglish", "loan_id": "LN-1",
    "loan_type": "Personal Loan", "emi_amount": "5,000", "late_fee": "200", "total_outstanding": "60000",
    "due_date": (date.today() - timedelta(days=9)).isoformat(), "birth_year": "1990", "pincode": "400001",
}


# ---- customers -----------------------------------------------------------------

def test_valid_customer_is_cleaned():
    clean, errors = validate_customer(GOOD_FORM)
    assert errors == {}
    assert clean["phone"] == "+919800000099" and clean["emi_amount"] == 5000
    assert clean["verification"] == {"birth_year": "1990", "pincode": "400001"}


def test_bad_customer_fields_are_reported():
    _, errors = validate_customer({**GOOD_FORM, "name": "", "emi_amount": "abc", "due_date": "15/11/2026",
                                   "birth_year": "89", "pincode": "ab", "phone": "12"})
    assert set(errors) == {"name", "emi_amount", "due_date", "birth_year", "pincode", "phone"}
    _, errors = validate_customer({**GOOD_FORM, "total_outstanding": "100"})
    assert "total_outstanding" in errors


def test_store_adds_edits_and_deletes_customers(store):
    clean, _ = validate_customer(GOOD_FORM)
    created = store.upsert(clean)
    assert created["id"].startswith("C") and created["days_past_due"] == 9    # derived from the due date
    store.update(created["id"], status="promise_to_pay")
    edited = store.upsert({**clean, "name": "Renamed"}, created["id"])
    assert edited["name"] == "Renamed" and edited["status"] == "promise_to_pay"
    store.delete(created["id"])
    assert store.get(created["id"]) is None


def test_reset_clears_status_but_keeps_details(store):
    store.update("B001", status="refused", do_not_call=True)
    store.reset()
    assert store.get("B001")["status"] == "pending" and not store.get("B001")["do_not_call"]


# ---- audio -----------------------------------------------------------------------

def frames(voiced, count):
    return (b"\x01\x00" if voiced else b"\x00\x00") * (FRAME_BYTES // 2) * count


def make_endpointer():
    return Endpointer(silence_ms=700, is_speech=lambda frame: frame[0] == 1)


def test_endpointer_returns_one_utterance_after_silence():
    ep = make_endpointer()
    events = ep.feed(frames(True, 15))
    assert [e[0] for e in events] == ["speech_start"] and ep.in_speech
    events = ep.feed(frames(False, 30))
    # A short pause first (recognition may start early), then the utterance once the silence is long enough.
    assert [e[0] for e in events] == ["pause", "utterance"] and not ep.in_speech
    assert len(events[1][1]) >= 15 * FRAME_BYTES
    assert events[1][1].startswith(events[0][1]) and ep.last_utterance_matches_pause


def test_endpointer_pause_is_not_reused_when_the_speaker_carries_on():
    ep = make_endpointer()
    ep.feed(frames(True, 15))
    first = ep.feed(frames(False, 10))
    assert [e[0] for e in first] == ["pause"]
    ep.feed(frames(True, 10))                       # they kept talking after the pause
    events = ep.feed(frames(False, 30))
    assert [e[0] for e in events] == ["pause", "utterance"]
    assert ep.last_utterance_matches_pause          # the second pause covers everything said
    assert len(events[0][1]) > len(first[0][1])


def test_endpointer_ignores_a_short_blip():
    ep = make_endpointer()
    assert ep.feed(frames(True, 2) + frames(False, 40)) == []


def test_endpointer_reports_sustained_speech_for_barge_in():
    ep = make_endpointer()
    ep.feed(frames(True, 20))
    assert ep.sustained_speech_ms >= 400
    ep.reset()
    assert ep.sustained_speech_ms == 0 and not ep.in_speech


def test_resample_changes_length_proportionally():
    out = resample(np.zeros(16000, dtype=np.float32), 16000, 24000)
    assert len(out) == 24000


# ---- persona -------------------------------------------------------------------------

def test_male_agent_is_rohit_with_masculine_hindi(config):
    assert config.company.agent_name == "Rohit" and config.company.agent_gender == "male"
    line = opening_line(config, {"name": "Rahul Sharma", "name_hi": "राहुल शर्मा", "language": "hinglish"})
    assert "Rohit" in line and "रहा हूँ" in line and "रही हूँ" not in line and "का virtual assistant" in line
    assert "Diganta Finance" in line and "record" in line


def test_female_agent_is_riya_with_feminine_hindi():
    config = load_config(ROOT / "config.yaml")
    config.set_agent_gender("female")
    assert config.company.agent_name == "Riya"
    assert config.models.tts.voice_en == "en_GB-vctk-medium#87" and config.models.tts.voice_hi == "hi_IN-priyamvada-medium"
    line = opening_line(config, {"name": "Neha Iyer", "name_hi": "नेहा अय्यर", "language": "hi"})
    assert "Riya" in line and "रही हूँ" in line


def test_voices_follow_the_gender(config):
    assert config.models.tts.voice_en == "en_GB-vctk-medium#26" and config.models.tts.voice_hi == "hi_IN-pratham-medium"
    assert len(config.models.tts.all_voices()) == 6      # en + hi + a gender-matched Bengali speaker for each agent
    assert config.models.tts.voice_bn == "bn_BD-google-medium#0"
    config.set_agent_gender("female")
    assert config.models.tts.voice_bn == "bn_BD-google-medium#15"     # Riya no longer turns into a low voice in Bengali
    config.set_agent_gender("male")


def test_english_opening_discloses_assistant_and_recording(config):
    line = opening_line(config, {"name": "Amit Patel", "language": "en"})
    assert "Rohit calling from Diganta Finance" in line
    assert "virtual assistant" in line and "recorded" in line and "Amit Patel" in line


def test_adapt_gender_only_changes_male_text():
    assert adapt_gender("मैं बोल रही हूँ, समझ गई", "male") == "मैं बोल रहा हूँ, समझ गया"
    assert adapt_gender("मैं बोल रही हूँ", "female") == "मैं बोल रही हूँ"


def test_system_prompt_carries_the_playbook_and_guardrails(config, store):
    prompt = build_system_prompt(config, store.get("B001"), today=date(2026, 11, 27))
    for must in ("ALWAYS ask for payment TODAY first", "Customer Strategy expert", "escalate_to_strategy_expert",
                 "record_consent", "HOW SAVING WORKS", "CALL FACTS", "Never threaten", "OTP", "virtual assistant",
                 "Never claim to be human", "You are a man", "2026-11-27"):
        assert must in prompt, must
    assert "रही हूँ" not in prompt
    assert "loan" not in opening_line(config, store.get("B001")).lower()
