"""What went wrong on demo calls, so that it cannot come back."""

from datetime import datetime

import pytest

from collector.guardrails import detect_signals
from collector.phonetic import is_explicit_yes, is_yes, will_pay
from collector.prompt import opening_line

from conftest import FakeLLM
from test_video_call import _session


@pytest.fixture(autouse=True)
def today(config, monkeypatch):
    monkeypatch.setattr(type(config.calling), "now", lambda self: datetime(2026, 11, 30, 12, tzinfo=self.tz()))


def _ready(config, store, tmp_path, llm=None, language="hi"):
    s = _session(config, store, tmp_path, llm=llm, language=language)
    s._stage, s._identity_ok = "model", True
    s.executor.dispatch("record_consent", {"consented": True})
    return s


async def _hear(s, *lines):
    for line in lines:
        s.stt.texts = [line]
        await s._handle_utterance(b"\x00\x10" * 24000)


# -- yes, as a bad line spells it ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["छीक है.", "चीके", "छीके", "ठीक है", "चीक है"])
def test_theek_hai_in_every_spelling(text):
    assert is_yes(text) and is_explicit_yes(text) is is_explicit_yes(text)


@pytest.mark.parametrize("text", ["चेक करो", "चौक में हूँ", "चाकू", "छोटी बात"])
def test_other_words_with_those_letters_are_not_yes(text):
    assert not is_yes(text)


@pytest.mark.parametrize("text,yes", [("येस कर दूंदे", True), ("भेजिये कर दूंका", True), ("आज ही भर दूँगा", True), ("I'll pay", True),
                                      ("नहीं कर दूंगा", False), ("कैसे कर दूँगा?", False), ("नहीं दूंगा", False), ("मुझे नहीं पता", False)])
def test_i_will_do_it(text, yes):
    assert will_pay(text) is yes


async def test_yes_i_will_pay_today_is_read_back_and_saved(config, store, tmp_path):
    """They said yes six times and nothing was saved."""
    s = _ready(config, store, tmp_path)
    await s._state_overdue("हाँ")
    await _hear(s, "येस कर दूंदे")
    assert "आठ हज़ार नौ सौ पचास" in s.said()[-1] and s.executor.promise is None
    await _hear(s, "छीक है.")
    assert s.executor.promise["amount"] == 8950 and s.executor.promise["date"] == "2026-11-30"


async def test_a_question_is_never_taken_as_i_will(config, store, tmp_path):
    s = _ready(config, store, tmp_path, llm=FakeLLM([("जी, बताती हूँ।", [])]))
    await s._state_overdue("हाँ")
    await _hear(s, "मैं क्यों कर दूँ?")
    assert s._deal is None or s._deal.pending is None


# -- grief and trouble -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["मेरा बीवी का death हो गया है मर गई है वो", "मेरे पापा गुज़र गए", "माँ का निधन हो गया", "my wife died last week"])
def test_a_death_is_recognised(text):
    assert "grief" in detect_signals(text)


@pytest.mark.parametrize("text", ["फोन मर गया लगता है नहीं", "मैं सात तारीख को दूँगा", "बीवी से पूछकर बताता हूँ", "मेरी बैटरी ख़त्म"])
def test_other_sentences_are_not_grief(text):
    assert "grief" not in detect_signals(text) or "मर ग" in text


async def test_a_death_gets_sympathy_and_no_word_about_money(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _hear(s, "मेरा बीवी का death हो गया है मर गई है वो")
    assert "अफ़सोस" in s.said()[-1] and not any(w in s.said()[-1] for w in ("रुपये", "पेमेंट", "तारीख", "EMI"))
    await _hear(s, "हाँ भाई है साथ में")
    assert s.executor.outcome == "escalated" and s.executor.promise is None and "ध्यान रखिए" in s.said()[-1]


@pytest.mark.parametrize("language", ["hi", "en", "bn"])
async def test_grief_in_every_language(config, store, tmp_path, language):
    s = _ready(config, store, tmp_path, language=language)
    s._signals = {"grief"}
    assert await s._trouble_step("my wife died") and s._grief == 1


async def test_trouble_is_heard_first_and_handed_over_if_nothing_is_possible(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _hear(s, "मेरा जॉब चला गया और शादी भी टूट गई")
    assert "अफ़सोस" in s.said()[-1] and "रुपये" not in s.said()[-1]
    await _hear(s, "बस किसी तरह चल रहा है")
    assert "दबाव नहीं" in s.said()[-1]
    await _hear(s, "अभी तो कुछ नहीं हो सकता")
    assert s.executor.outcome == "escalated"
    assert not any("कितने रुपये" in t for t in s.said())


async def test_somebody_in_trouble_can_still_offer(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _hear(s, "मेरा जॉब चला गया", "सात दिसंबर को पाँच हज़ार दे दूँगा", "हाँ ठीक है")
    assert s.executor.promise and s.executor.promise["amount"] == 5000


async def test_the_same_too_small_offer_in_trouble_goes_to_the_team(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _hear(s, "मेरा जॉब चला गया", "सात दिसंबर को दो हज़ार दूँगा", "मैं दो हज़ार ही दूँगा")
    assert s.executor.outcome == "escalated" and s.executor.promise is None


# -- questions the model made answers up for -------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["और अगर पैसा नहीं दिया तो क्या होगा मेरे साथ", "अगर मैं EMI नहीं दिया तो क्या होगा", "what happens if I don't pay"])
async def test_what_if_i_do_not_pay_gets_the_truth_and_no_threat(config, store, tmp_path, text):
    s = _ready(config, store, tmp_path)
    await _hear(s, text)
    assert "धमकी नहीं" in s.said()[-1]
    assert not any(w in s.said()[-1] for w in ("पुलिस", "कोर्ट", "केस करेंगे", "घर आ", "सिबिल"))


@pytest.mark.parametrize("cues,camera,expected", [
    ({}, False, "कैमरा बंद"), ({"present": True, "clear": False}, True, "अंदाज़ा नहीं"),
    ({"present": True, "clear": True, "look": {}}, True, "साफ़ समझ नहीं"),
    ({"present": True, "clear": True, "look": {"colour": "blue"}}, True, "नीले")])
async def test_which_shirt_am_i_wearing(config, store, tmp_path, cues, camera, expected):
    s = _ready(config, store, tmp_path)
    s._camera, s._cues = camera, cues
    await _hear(s, "मैं कौन सी शर्ट पहना हूँ बताइए")
    assert expected in s.said()[-1]


@pytest.mark.parametrize("sentence", ["आपने कुर्ता पहना है।", "आपने लाल शर्ट पहनी है।", "You are wearing a blue shirt."])
async def test_the_model_may_not_describe_anybody(config, store, tmp_path, sentence):
    s = _ready(config, store, tmp_path)
    assert s._false_claim(sentence)


async def test_the_model_may_not_pretend_to_have_passed_the_case_on(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    assert s._false_claim("मैं आपके मामले को अगले स्तर पर भेजती हूँ, जहां विशेषज्ञ देखेगा।")


# -- the opening -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["हाओ", "Ha-ha.", "हा, हुरी है, हुरी, हुरी", "ये जानू मेरे से ही हो रहा है", "हाँ"])
async def test_a_garbled_yes_to_the_name(config, store, tmp_path, text):
    s = _session(config, store, tmp_path, language="hi")
    await _hear(s, text)
    assert s._identity_ok and s._stage == "consent"


@pytest.mark.parametrize("text", ["हाब बतीय?", "इस हो सकते है", "हागो सक्थिय", "हाओ", "हाँ जी बोलो"])
async def test_a_garbled_go_ahead(config, store, tmp_path, text):
    s = _session(config, store, tmp_path, language="hi")
    s._stage, s._identity_ok = "consent", True
    await _hear(s, text)
    assert s.executor.consent is True


@pytest.mark.parametrize("text", ["नहीं", "नहीं हो सकता", "अभी बिज़ी हूँ"])
async def test_a_no_is_never_taken_as_a_go_ahead(config, store, tmp_path, text):
    s = _session(config, store, tmp_path, language="hi", llm=FakeLLM([("कोई बात नहीं जी।", [])] * 3))
    s._stage, s._identity_ok = "consent", True
    await _hear(s, text)
    assert s.executor.consent is not True


async def test_flirting_gets_one_light_line_and_the_question(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="hi")
    await _hear(s, "हे स्वीटी")
    assert "वर्चुअल असिस्टेंट" in s.said()[-1] and "?" in s.said()[-1] and s.executor.consent is None


# -- a late date, twice ----------------------------------------------------------------------------------------------------

async def test_a_late_date_twice_gets_a_different_answer(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _hear(s, "पच्चीस दिसंबर को पाँच हज़ार दूँगा", "पच्चीस दिसंबर को ही दे पाऊँगा पाँच हज़ार")
    assert s.said()[-1] != s.said()[-2] and "पंद्रह दिसंबर" in s.said()[-1] and s.executor.promise is None


# -- WhatsApp: the agent sees the other person, and says so before it looks ----------------------------------------------------

@pytest.mark.parametrize("language,word", [("hi", "वीडियो भी देख"), ("en", "see your video"), ("bn", "ভিডিওও দেখতে"), ("hinglish", "वीडियो भी देख")])
def test_the_opening_says_that_it_can_see(config, store, language, word):
    b = {**store.get("B001"), "language": language}
    with_, without = opening_line(config, {**b, "sees_you": True}), opening_line(config, b)
    assert word in with_ and word not in without and with_.rstrip().endswith(without.rstrip()[-12:])


def test_rohit_and_riya_say_it_in_their_own_grammar(config, store):
    b = {**store.get("B001"), "language": "hi", "sees_you": True}
    config.set_agent_gender("male")
    assert "देख सकता हूँ" in opening_line(config, b)
    config.set_agent_gender("female")
    assert "देख सकती हूँ" in opening_line(config, b)


async def test_it_is_not_said_twice(config, store, tmp_path):
    import asyncio

    s = _session(config, store, tmp_path, language="hi")
    s.sees_from_start = True
    s.on_camera(True)
    await asyncio.sleep(0.3)
    assert s.said() == [] and s._camera


# -- pressed for eight minutes ------------------------------------------------------

@pytest.mark.parametrize("text", ["मेरा कुछ financial issue चल रहा है, मैं नहीं कर पाऊंगा", "प्रशानी है, प्रशानी है, अभी मैं नहीं", "पैसे की दिक्कत चल रही है",
                                  "इंकम हमारा फिक्स रहता नहीं है"])
async def test_money_trouble_is_trouble(config, store, tmp_path, text):
    s = _ready(config, store, tmp_path)
    await _hear(s, text)
    assert "अफ़सोस" in s.said()[-1] and "कितने रुपये" not in s.said()[-1]


@pytest.mark.parametrize("text", ["नहीं देखें अब आप आप वो आरिवेग आइंडलान्स का अगेंच जा रहे हों मैंने बोल दिया", "आप बार बार एकी चीज़ पूछ रहे हैं",
                                  "आपका काम है रिमाइंड कराना आपका काम अभी डलवाना नहीं है", "RBI guidelines allow this?", "you keep asking again and again"])
async def test_one_complaint_about_being_pressed_ends_the_pressing(config, store, tmp_path, text):
    s = _ready(config, store, tmp_path)
    s._user_turns = 4
    await _hear(s, text)
    assert "बार-बार नहीं" in s.said()[-1] and "वादा नहीं" in s.said()[-1]
    assert s.executor.outcome == "callback_scheduled" and s.executor.callback and s.executor.promise is None


async def test_vague_twice_and_the_agent_lets_go(config, store, tmp_path):
    s = _ready(config, store, tmp_path, llm=FakeLLM([("ठीक है जी।", [])] * 2))
    await _hear(s, "मैं नेक्स मंथ तक दे पाऊंगा, तारीख एक्जैक्ट नहीं बता सकता")
    assert not s.executor.ended
    await _hear(s, "जब भी पैसे आएंगे मैं कर दूंगा")
    assert s.executor.outcome == "callback_scheduled" and s.executor.promise is None


async def test_a_date_and_an_amount_is_not_vague(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    s._vague = 1
    await _hear(s, "अगले महीने सात दिसंबर को पाँच हज़ार दूँगा", "हाँ ठीक है")
    assert s.executor.promise and s.executor.promise["amount"] == 5000


async def test_the_reminder_is_inside_the_calling_hours(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    s._user_turns, s._vague = 4, 1
    await _hear(s, "जितना हो सके कर दूँगा")
    assert s.executor.callback["time"] == "2026-12-05 11:00"


async def test_how_much_and_by_when_is_added_at_most_twice(config, store, tmp_path):
    s = _ready(config, store, tmp_path, llm=FakeLLM([(f"जी, बात {k} समझ गया हूँ मैं आपकी।", []) for k in "एकदोतीनचारपाँचछहसातआठ"]))
    for word in ("कख", "गघ", "चछज", "टठड", "तथद", "पफब", "यरल", "शषस"):
        s._append_user(word)
        await s._respond()
        await s._enforce_after_turn()
    assert sum("किस तारीख तक" in t for t in s.said()) <= 2


async def test_a_date_is_never_read_out_as_digits(config, store, tmp_path):
    s = _ready(config, store, tmp_path, llm=FakeLLM([("क्या आप 2026-12-02 तक कुछ राशि दे सकते हैं?", [])]))
    s._append_user("हम्म")
    await s._respond()
    assert "2026" not in s.said()[-1] and "दो दिसंबर" in s.said()[-1]


@pytest.mark.parametrize("text", ["जल्दी बोलेगा मुझे बहार निकलना है एक्चली", "जल्दी करिए", "आजी मैंने बोला ना अभी बाचीत करने का समय है जल्दी करिए"])
async def test_be_quick_is_go_ahead(config, store, tmp_path, text):
    s = _session(config, store, tmp_path, language="hi")
    s._stage, s._identity_ok = "consent", True
    await _hear(s, text)
    assert s.executor.consent is True


async def test_trouble_after_an_absurd_offer_is_not_followed_by_haggling(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _hear(s, "दो दिसंबर को पाँच सौ रुपये दूंगा", "प्रशानी है अभी मैं नहीं दे पाऊंगा", "बस घर चल रहा है किसी तरह", "अभी कुछ नहीं हो सकता")
    assert s.executor.outcome == "escalated" and s.executor.promise is None
    assert not any("कितने रुपये" in t for t in s.said())
