"""Interest is stated with the date it is for, and an absurd offer is met with a question about hardship, never accepted."""

from datetime import date, datetime

import pytest

from collector.borrowers import validate_customer

from test_video_call import _session


@pytest.fixture(autouse=True)
def today(config, monkeypatch):
    monkeypatch.setattr(type(config.calling), "now", lambda self: datetime(2026, 11, 29, 12, tzinfo=self.tz()))


def _ready(config, store, tmp_path, language="hi", rate=18, due="2026-11-15"):
    seed = {k: v for k, v in store.get("B001").items() if k not in ("status", "attempts", "days_past_due")}
    store.upsert({**seed, "interest_rate": rate, "due_date": due}, "B001")
    s = _session(config, store, tmp_path, language=language)
    s._stage, s._identity_ok = "model", True
    s.executor.dispatch("record_consent", {"consented": True})
    return s


async def _say(s, text):
    s._user_turns += 1
    await s._screen_signals(text)
    return await s._deal_step(text)


def test_the_interest_is_simple_and_only_on_the_emi(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    assert s.executor.interest_until(date(2026, 12, 7)) == round(8500 * 18 * 22 / 36500) == 92
    assert s.executor.interest_until(date(2026, 11, 15)) == 0 and s.executor.interest_until(date(2026, 11, 1)) == 0


def test_without_a_rate_on_file_no_interest_is_ever_invented(config, store, tmp_path):
    s = _ready(config, store, tmp_path, rate=0)
    assert s.executor.interest_until(date(2026, 12, 7)) == 0


@pytest.mark.parametrize("language,word", [("hi", "ब्याज बानवे रुपये"), ("en", "Interest up to"), ("bn", "সুদ")])
async def test_it_is_said_before_they_say_yes(config, store, tmp_path, language, word):
    s = _ready(config, store, tmp_path, language)
    await _say(s, "मैं सात दिसंबर को पाँच हज़ार दूँगा")
    assert word in s.said()[-1] and s.executor.promise is None


async def test_it_is_not_repeated_for_the_same_date_but_is_for_a_new_one(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    for text in ("मैं सात दिसंबर को पाँच हज़ार दूँगा", "नहीं, छह हज़ार सात दिसंबर को", "आठ दिसंबर को छह हज़ार"):
        await _say(s, text)
    assert ["ब्याज" in t for t in s.said()] == [True, False, True]


async def test_no_rate_no_word_about_interest(config, store, tmp_path):
    s = _ready(config, store, tmp_path, rate=0)
    await _say(s, "मैं सात दिसंबर को पाँच हज़ार दूँगा")
    assert "ब्याज" not in s.said()[-1]


@pytest.mark.parametrize("text", ["पचास रुपये दूंगा अगले महीने", "मैं 50 रुपये दूंगा", "सात दिसंबर को 100 रुपये दूँगा", "500 रुपये ले लो सात दिसंबर को"])
async def test_an_absurd_offer_is_never_accepted_and_hardship_is_asked_about(config, store, tmp_path, text):
    s = _ready(config, store, tmp_path)
    await _say(s, text)
    assert s.said() and "परेशानी" in s.said()[-1] and s.executor.promise is None
    await _say(s, "हाँ ठीक है")
    assert s.executor.promise is None or s.executor.promise["amount"] >= s.executor.min_partial_amount()


async def test_a_low_but_serious_offer_gets_the_normal_minimum(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _say(s, "सात दिसंबर को तीन हज़ार दूँगा")
    assert "कम से कम" in s.said()[-1] and "परेशानी" not in s.said()[-1]


def test_the_rate_is_checked_in_the_form():
    data = {"name": "A", "phone": "+910000000000", "loan_id": "X", "emi_amount": "8500", "total_outstanding": "9000", "due_date": "2026-11-01"}
    assert validate_customer({**data, "interest_rate": "18"}, False)[0]["interest_rate"] == 18
    assert "interest_rate" in validate_customer({**data, "interest_rate": "180"}, False)[1]
    assert "interest_rate" not in validate_customer(data, False)[0]


def test_the_interest_on_the_rest_is_worked_out_in_two_steps(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    first = round(8500 * 18 * 22 / 36500)                    # the whole EMI until 7 December
    then = round(3500 * 18 * 31 / 36500)                     # what is left of it until 7 January
    assert s.executor.interest_on_rest(5000, date(2026, 12, 7), date(2027, 1, 7)) == first + then == 146


@pytest.mark.parametrize("when,about", [("सात जनवरी को", False), ("जनवरी में", True)])
async def test_the_call_ends_with_what_january_will_cost(config, store, tmp_path, when, about):
    s = _ready(config, store, tmp_path)
    await _say(s, f"मैं सात दिसंबर को पाँच हज़ार दूँगा, बाकी {when}")
    await _say(s, "हाँ ठीक है")
    end = s.said()[-1]
    assert "कम से कम पाँच हज़ार" in end and "ब्याज" in end and "समय से पेमेंट ज़रूर" in end and ("लगभग" in end) is about
    assert "टीम" in end                                       # what they SAID for January, not an approved extension
    assert s.executor.promise["amount"] == 5000 and s.executor.remaining["amount"] == 3950
    if not about:
        from collector.dates import spoken_amount

        assert spoken_amount(3950 + 146, "hi") in end and spoken_amount(146, "hi") in end


async def test_without_a_rate_the_ending_names_no_interest(config, store, tmp_path):
    s = _ready(config, store, tmp_path, rate=0)
    await _say(s, "मैं सात दिसंबर को पाँच हज़ार दूँगा, बाकी सात जनवरी को")
    await _say(s, "हाँ ठीक है")
    assert "ब्याज" not in s.said()[-1] and s.executor.promise["amount"] == 5000


@pytest.mark.parametrize("text,mood", [
    ("हाहा, यह अच्छा कहा आपने।", "amused"), ("अफ़सोस हुआ सुनकर।", "sad"), ("चलिए अच्छा हुआ, बात बन गई।", "relieved"), ("अरे, सच में?", "surprised"),
    ("सब ठीक तो है जी?", "worried"), ("मैं समझ सकता हूँ।", "empathy"), ("बहुत धन्यवाद जी।", "warm"), ("ऐसे नहीं चलेगा जी।", "stern"),
    ("क्या आप यह पेमेंट आज कर पाएँगे?", "question"), ("Haha, good one.", "amused"), ("I'm so sorry to hear that.", "sad")])
def test_every_feeling_has_a_voice_and_a_face(text, mood):
    from collector.tts import speech_style
    from collector.video_call import EMOTION

    assert speech_style(text)[0] == mood and mood in EMOTION


def test_every_face_mood_is_one_the_voice_knows():
    import re

    from collector.video_call import EMOTION
    from conftest import ROOT

    source = (ROOT / "video/engine/ditto_amd.py").read_text(encoding="utf-8")
    moods = set(re.findall(r'"(\w+)": \(', source[source.index("MOODS = {"): source.index("def mood_shape")]))
    assert moods and moods <= set(EMOTION)


@pytest.mark.parametrize("gender", ["male", "female"])
def test_it_still_never_claims_to_be_human_and_the_mark_stays(config, store, gender):
    from collector.prompt import build_system_prompt, opening_line
    from collector.video_look import LABEL

    config.set_agent_gender(gender)
    assert LABEL == "AI" and "Never claim to be human" in build_system_prompt(config, store.get("B001"))
    assert "AI" in opening_line(config, {**store.get("B001"), "demo": True})[:40]
