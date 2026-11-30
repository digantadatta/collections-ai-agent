"""Fixes from a real test call: dates, no-salary customers, abuse, language switching, early transcripts."""

import asyncio
from datetime import date

import pytest

from collector import guardrails
from collector.dates import date_note, find_dates, spoken_amount, spoken_date
from collector.prompt import build_system_prompt
from conftest import FakeSTT
from test_session import build, start, verify_now

TODAY = date(2026, 11, 28)


@pytest.mark.parametrize("text, expected", [
    ("मैं अगले साथ तरिक को जब सेलरी आएगा महीने पे तब भर सकता हो", ["2026-12-07"]),   # "साथ" = misheard "सात"
    ("मैं सात तारिक को बरुंगा", ["2026-12-07"]),
    ("अभी पन्द्र नवंबर पार हो चुका है", ["2026-11-15"]),
    ("मैं कल भर दूँगा", ["2026-11-29"]),
    ("परसों कर दूँगा", ["2026-11-30"]),
    ("I will pay on 5th December", ["2026-12-05"]),
    ("can I pay on December 10", ["2026-12-10"]),
    ("15 tarikh", ["2026-12-15"]),
    ("आठ हज़ार नौ सौ पचास रुपये", []),
    ("मैं आपके साथ हूँ", []),
])
def test_dates_the_customer_says_are_understood(text, expected):
    assert [d.isoformat() for d in find_dates(text, TODAY)] == expected


def test_date_note_accepts_an_allowed_date_and_flags_past_and_far_ones():
    latest = date(2026, 12, 13)
    ok = date_note([date(2026, 12, 7)], TODAY, latest, "आठ हज़ार नौ सौ पचास रुपये", "hinglish")
    assert "IS allowed" in ok and "2026-12-07" in ok and "सात दिसंबर" in ok
    past = date_note([date(2026, 11, 15)], TODAY, latest, "x", "hinglish")
    assert "PAST" in past and "Never offer it" in past
    far = date_note([date(2026, 12, 25)], TODAY, latest, "x", "en")
    assert "later than the latest" in far and "thirteenth December" in far


def test_amounts_and_dates_are_spoken_in_the_call_language():
    assert spoken_amount(450, "hinglish") == "चार सौ पचास रुपये"
    assert spoken_amount(450, "en") == "four hundred fifty rupees"
    assert spoken_date(date(2026, 12, 7), "hi") == "सात दिसंबर"


@pytest.mark.parametrize("text", [
    "मेरे अभी सलर नहीं है, तो ये मैं कैसे बहुरु",
    "मेरा बेंग बलेंज जीरो है",
    "ना मैं कैसे ब्रुम मेरे आपास उतना पैसा है नहीं अभी",
    "I have no money right now",
    "হাতে টাকা নেই",
])
def test_no_money_yet_is_a_cash_shortage_not_a_refusal(text):
    signals = guardrails.detect_signals(text)
    assert "cash_shortage" in signals and "refusal" not in signals


def test_abuse_is_detected_without_false_alarms():
    assert "abuse" in guardrails.detect_signals("साले तू पैसे माँगता है")
    assert "abuse" in guardrails.detect_signals("শালা টাকা চাইছিস")
    assert "abuse" not in guardrails.detect_signals("मसाले खरीदने हैं")


def test_abuse_note_sets_a_calm_boundary_then_a_firmer_one():
    first = guardrails.abuse_note(1, "hi")
    assert "गाली-गलौज से यह मामला हल नहीं होगा" in first
    second = guardrails.abuse_note(2, "en")
    assert "can't continue" in second


def test_prompt_has_a_real_calendar(config, store):
    borrower = {**store.get("B001"), "days_past_due": 13}
    prompt = build_system_prompt(config, borrower, today=TODAY)
    assert "Tomorrow: 2026-11-29" in prompt and "ALREADY PASSED" in prompt
    assert "Latest payment date you may accept: 2026-12-13" in prompt
    assert "STAND YOUR GROUND" in prompt


async def test_customer_speaking_another_language_switches_the_call(config, store):
    class BengaliSTT(FakeSTT):
        def transcribe(self, pcm, hint_lang=None, cancel=None):
            return (self.texts.pop(0) if self.texts else ""), "bn"

    session, llm, _ = build(config, store, "B001", [], [("ঠিক আছে।", [])])
    session.stt = BengaliSTT(["আচ্ছা বাংলাতে কথা বলো আমি বাংলা বুঝি আর কি বলবেন"])
    await start(session)
    verify_now(session)
    await session._handle_utterance(b"audio")
    assert session.borrower["language"] == "bn" and session.executor.language == "bn"
    assert session._hint_lang() == "bn"
    user = [m["content"] for m in session.messages if m["role"] == "user"][-1]
    assert "Bengali" in user                       # an explicit request or noticed automatically


async def test_early_recognition_is_reused_when_the_customer_stopped(config, store):
    calls = []

    class CountingSTT(FakeSTT):
        def transcribe(self, pcm, hint_lang=None, cancel=None):
            calls.append(len(pcm))
            return "हाँ बोलिए", hint_lang or "hi"

    session, llm, events = build(config, store, "B001", [], [("जी।", [])])
    session.stt = CountingSTT()
    await start(session)
    verify_now(session)
    session._start_early_stt(b"a" * 6400)
    await session._early[1]
    await session._on_utterance(b"a" * 6400 + b"\x00" * 3200, reuse_early=True)
    await session._turn_task
    assert calls == [6400]                         # recognised once, at the pause
    assert any(e.get("type") == "transcript_draft" for e in events)


def test_voice_style_follows_what_is_said():
    from collector.tts import speech_style
    assert speech_style("जी, मैं समझ सकता हूँ।")[0] == "empathy"
    assert speech_style("लेकिन गाली-गलौज से यह मामला हल नहीं होगा।")[0] == "firm"
    assert speech_style("धन्यवाद जी।")[0] == "warm"
    assert speech_style("आपकी salary कब आएगी?")[0] == "question"
    slow, normal = speech_style("I understand.")[1], speech_style("Okay.")[1]
    assert slow["length_scale"] > normal["length_scale"]


def test_prompt_states_the_smallest_part_payment(config, store):
    prompt = build_system_prompt(config, {**store.get("B001"), "days_past_due": 13}, today=TODAY)
    assert "Smallest part payment you may accept: चार हज़ार चार सौ पचहत्तर रुपये" in prompt


# ---- second test call: offers ignored, sentences lost -----------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("दिसमबर पे पाच्छाजारी पेखर सकते है आपको", [5000]),      # Whisper's garble of "पाँच हज़ार"
    ("ना मैं पासचचाजार भरुंगा दिसमवर पे", [5000]),
    ("मैं पाँच हज़ार दूँगा", [5000]),
    ("चार हज़ार चार सौ पचहत्तर", [4475]),
    ("I can pay 5000", [5000]),
    ("five thousand rupees", [5000]),
    ("मैं सात तारीख को दूँगा", []),
])
def test_amounts_the_customer_says_are_understood(text, expected):
    from collector.dates import find_amounts
    assert find_amounts(text) == expected


def test_an_offer_built_over_two_turns_is_accepted_as_said():
    from collector.dates import offer_note
    offer = {}
    offer_note("अह मैं अगले महनेका साथ तरिक को कर दूंगा", offer, TODAY, date(2026, 12, 13), 4475, 8950, "hinglish")
    note = offer_note("दिसमबर पे पाच्छाजारी पेखर सकते है आपको", offer, TODAY, date(2026, 12, 13), 4475, 8950,
                      "hinglish")
    assert "amount 5000, promise_date 2026-12-07" in note and "do not escalate" in note
    assert "तीन हज़ार नौ सौ पचास" in note          # the rest is still due


def test_an_offer_below_the_minimum_is_not_accepted():
    from collector.dates import offer_note
    note = offer_note("मैं दो हज़ार दे सकता हूँ", {}, TODAY, date(2026, 12, 13), 4475, 8950, "hinglish")
    assert "below the smallest part payment" in note


def test_a_stutter_at_the_end_no_longer_throws_the_sentence_away():
    from collector.stt import is_unreliable, trim_repetition
    raw = "तेरा दिसमबर को मैं नहीं भर पाँंगा मैं वो जैनवरी में भर जुँँँँँँँँँँँँँँँ\ufffd"
    kept = trim_repetition(raw)
    assert kept.startswith("तेरा दिसमबर को मैं नहीं भर") and not is_unreliable(raw, kept)
    loop = "आप आप आप आप आप आप आप आप आप आप आप आ\ufffd"
    assert is_unreliable(loop, trim_repetition(loop))


def test_hello_are_you_there_is_a_line_check():
    assert "are_you_there" in guardrails.detect_signals("हलो आप होके लैंपे")
    assert "are_you_there" not in guardrails.detect_signals("हां में लाईन पे हूँ")


async def test_no_escalation_while_the_customer_is_making_an_offer(config, store):
    session, llm, _ = build(config, store, "B001", ["दिसमबर पे पाच्छाजारी पेखर सकते है आपको"], [("जी।", [])])
    await start(session)
    verify_now(session)
    session.executor._today = TODAY
    session._deal_for().date = date(2026, 12, 7)
    session._long_note_turn = 0                    # a long call: normally the next turn would hand over
    await session._handle_utterance(b"audio")
    await session._enforce_after_turn()
    assert not session.executor.escalated_strategy
    assert session._deal.pending == (5000, date(2026, 12, 7))       # read back, waiting for a yes


async def test_speech_that_comes_out_empty_gets_a_say_again(config, store):
    session, llm, _ = build(config, store, "B001", [""], [])
    await start(session)
    verify_now(session)
    await session._handle_utterance(b"\x01\x00" * 32000)     # 2 s of speech, recognised as nothing
    assert "एक बार फिर" in [t["text"] for t in session.transcript if t["role"] == "bot"][-1]


def test_auto_detect_opens_in_hinglish_and_is_the_default(config):
    from collector.borrowers import LANGUAGES
    from collector.prompt import borrower_language
    assert LANGUAGES[0] == "auto"
    assert borrower_language(config, {"language": "auto"}) == "hinglish"
    assert borrower_language(config, {"language": "en"}) == "en"


def test_phone_feel_adds_air_but_keeps_the_speech():
    import numpy as np
    from collector.tts import add_phone_feel
    speech = np.ones(24000 * 2, dtype=np.float32) * 0.1
    rng = np.random.default_rng(1)
    with_breath = add_phone_feel(speech, "talk", 24000, rng=rng, breath_chance=1.0)
    stern = add_phone_feel(speech, "stern", 24000, rng=np.random.default_rng(1), breath_chance=1.0)
    assert with_breath.size > stern.size > speech.size        # a breath before; never when stern
    assert np.abs(stern[-1000:] - 0.1).max() < 0.02             # the hiss is faint


def test_stern_mood_sounds_firmer():
    from collector.tts import speech_style
    mood, style = speech_style("देखिए, मैं साफ़ बात करता हूँ। यह तीसरी बार है जब आप बात टाल रहे हैं।")
    assert mood == "stern" and style["length_scale"] < 1
    assert style["volume"] > speech_style("Okay.")[1]["volume"]          # louder than normal talk, never clipped


def test_dodging_gets_pinned_down_then_a_firmer_tone():
    assert "evasive" in guardrails.detect_signals("पता नहीं यार, देखेंगे")
    assert "evasive" in guardrails.detect_signals("we will see")
    first, second, third = (guardrails.evasive_note(n, "hi") for n in (1, 2, 3))
    assert "do not call schedule_callback" in first and "irritated" not in first
    assert "दूसरी बार" in second and "irritated" in second
    assert "बार-बार" in third and "never rude" in third


# ---- third test call: recorded the wrong amount without a yes, ignored "manager" and "bye" ------------------------

def test_a_promise_needs_a_clear_yes():
    assert guardrails.is_confirmation("हाँ ठीक है")
    assert guardrails.is_confirmation("ঠিক আছে")
    assert not guardrails.is_confirmation("बई तु के बुदबख है क्या? मैं क्या बोल रहो? सुनेगे")
    assert not guardrails.is_confirmation("ना साथ दिसमबर को मैं पाचर भरूंगा")


def test_birth_year_is_not_money_and_squashed_five_thousand_is():
    from collector.dates import find_amounts
    assert find_amounts("1989") == [] and find_amounts("2000 रुपये") == [2000]
    assert find_amounts("ना साथ दिसमबर को मैं पाचर भरूंगा") == [5000]


@pytest.mark.parametrize("text, signal", [
    ("भाई तु अपने मैंनजर को बात करा", "human_request"),
    ("बाई बाई", "goodbye"),
    ("अब आप हैंग़ब कर दीजे फोन को", "goodbye"),
    ("अप कर दीजी ये फोन", "goodbye"),
    ("बई तु के बुदबख है क्या? मैं क्या बोल रहो? सुनेगे", "not_listening"),
])
def test_manager_goodbye_and_frustration_are_noticed(text, signal):
    assert signal in guardrails.detect_signals(text)


def test_bhai_is_not_bye():
    assert "goodbye" not in guardrails.detect_signals("बाई मैं, बाई मैं, अलो, मैं सात तारीख को दूँगा")


async def test_customer_saying_bye_ends_the_call_with_their_promise(config, store):
    session, llm, _ = build(config, store, "B001", ["बाई बाई"], [])
    await start(session)
    verify_now(session)
    session.executor.promise = {"amount": 5000.0, "date": "2026-12-07", "method": "other"}
    await session._handle_utterance(b"audio")
    assert session.executor.ended and session.executor.outcome == "promise_to_pay"
    assert "पाँच हज़ार" in [t["text"] for t in session.transcript if t["role"] == "bot"][-1]


async def test_asking_for_the_manager_hands_over(config, store):
    session, llm, _ = build(config, store, "B001", ["भाई तु अपने मैंनजर को बात करा"], [])
    await start(session)
    verify_now(session)
    await session._handle_utterance(b"audio")
    assert session.executor.ended and session.executor.outcome == "escalated"


async def test_a_quiet_blip_does_not_cancel_the_reply(config, store):
    session, llm, _ = build(config, store, "B001", [], [])
    await start(session)
    session._turn_phase = "llm"
    sentinel = asyncio.ensure_future(asyncio.sleep(10))
    session._turn_task = sentinel
    await session._on_utterance(b"\x05\x00" * 32000)          # 2 s at -76 dBFS: a breath, not words
    assert session._turn_task is sentinel and not sentinel.cancelled()
    sentinel.cancel()


def test_bengali_requests_in_hindi_letters_are_understood():
    from collector.guided import detect_language_request, sounds_bengali
    assert detect_language_request("तुमी की बंगला बोज हो") == "bn"
    assert detect_language_request("मैं बेंगुली में बात करने जाता हूँ") == "bn"
    assert sounds_bengali("तुमी की बंगला बोज हो")


def test_replies_lose_emojis_and_broken_words():
    from collector.session import _clean_reply
    assert _clean_reply("ठीक है जी, फोन के लिए धन्यवाद। 😊") == "ठीक है जी, फोन के लिए धन्यवाद।"
    assert _clean_reply("😊") == ""
    assert "-d" not in _clean_reply("अगर कोई समस्या हो, तो बेझि-d तां।")


def test_bengali_amounts_and_dates_are_read_and_spoken():
    from collector.dates import find_amounts, find_dates, spoken_amount, spoken_date
    assert [d.isoformat() for d in find_dates("আমি সাত তারিখে পাঁচ হাজার টাকা দেব।", TODAY)] == ["2026-12-07"]
    assert find_amounts("আট হাজার নয়শো পঞ্চাশ টাকা") == [8950]
    assert find_amounts("अमी शाद तारीके पाचाज़े तक का देव") == [5000]
    assert spoken_date(date(2026, 12, 7), "bn") == "সাত ডিসেম্বর" and spoken_amount(5000, "bn") == "পাঁচ হাজার টাকা"


def test_one_voice_per_sentence():
    from collector.tts import one_voice, split_by_script
    assert [lang for lang, _ in split_by_script(one_voice("मैं आपको WhatsApp पर लिंक भेजूँगा।"))] == ["hi"]
    assert [lang for lang, _ in split_by_script(one_voice("আমি WhatsApp এ লিংক পাঠাচ্ছি।"))] == ["bn"]
    assert [lang for lang, _ in split_by_script(one_voice("I will send it on WhatsApp."))] == ["en"]


# ---- hanging up by itself when the call is done -----------------------------------------------------------------

async def test_call_ends_when_the_agent_says_goodbye(config, store):
    session, llm, _ = build(config, store, "B001", ["ठीक है"], [("धन्यवाद जी, अपना ध्यान रखिए, नमस्ते।", [])])
    await start(session)
    verify_now(session)
    session._bot_turn = 3
    await session._handle_utterance(b"audio")
    assert session.executor.ended and session.ended.is_set()


async def test_thanks_after_a_saved_promise_ends_the_call(config, store):
    session, llm, _ = build(config, store, "B001", ["ठीक है धन्यवाद"], [])
    await start(session)
    verify_now(session)
    session.executor.promise = {"amount": 5000.0, "date": "2026-12-07", "method": "other"}
    session._promise_turn = 0
    await session._handle_utterance(b"audio")
    assert session.executor.ended and session.executor.outcome == "promise_to_pay"
    assert "पाँच हज़ार" in [t["text"] for t in session.transcript if t["role"] == "bot"][-1]


async def test_a_question_after_the_promise_does_not_end_the_call(config, store):
    session, llm, _ = build(config, store, "B001", ["ठीक है लेकिन लिंक कब आएगा?"], [("अभी भेज रहा हूँ जी।", [])])
    await start(session)
    verify_now(session)
    session.executor.promise = {"amount": 5000.0, "date": "2026-12-07", "method": "other"}
    session._promise_turn = 0
    await session._handle_utterance(b"audio")
    assert not session.executor.ended


# ---- fourth test call ---------------------------------------------------------------------------------------------

def test_long_note_it_down_is_a_yes_and_not_paying_is_a_refusal():
    assert guardrails.is_confirmation("आई ये नोट कर लिजे, और ये भी लिखिए जैनवरी पे मैं बाखी का पैसा देदोंगा उसके सा")
    assert not guardrails.is_confirmation("ना, नोट मत कीजिए")
    for text in ("तरे बुदबक तु मेरे बाद सुर, मैं नहीं देरे पैसा, okay?", "मैं नहीं दुंगा पैसा",
                 "मैं दूंग ही नहीं पैसे"):
        assert "refusal" in guardrails.detect_signals(text)
    assert "abuse" in guardrails.detect_signals("अप क्या थोर से गान्दू हो")
    assert "confused" in guardrails.detect_signals("क्या बोल्त्रे है आप?")
    assert "goodbye" not in guardrails.detect_signals("मैं नहीं बोलुंगा मेरे सल्री का बायागा")


def test_more_misheard_amounts_and_dates():
    from collector.dates import find_amounts, find_dates
    assert find_amounts("साथ दिसमबर को में पाछे जर भरुंगा") == [5000]
    assert find_amounts("ना शाद दिसम्वर को में पाच्जर परूंगा") == [5000]
    assert [d.isoformat() for d in find_dates("ना में नेक्स मन्त, सात्तरिक दवो", TODAY)] == ["2026-12-07"]


def test_bengali_is_spoken_by_the_agents_own_voice():
    from collector.hindi_speech import bengali_to_devanagari
    from collector.tts import split_by_script
    text = bengali_to_devanagari("আমি এখনই পেমেন্ট লিংক পাঠিয়ে দিচ্ছি।")
    assert text == "आमि एखनइ पेमेन्ट लिंक पाठिये दिच्छि।"
    assert [lang for lang, _ in split_by_script(text)] == ["hi"]       # the Hindi (agent's) voice
    assert bengali_to_devanagari("যদি") == "जदि"


def test_which_company_is_answered_and_mixed_script_words_are_dropped():
    from collector.session import _clean_reply
    assert "who_are_you" in guardrails.detect_signals("और पूच रहता आप कुईन्सा कंपनी से बोल्रो?")
    assert "দ्वারা" not in _clean_reply("পেমেন্ট লিংক স্মস দ्वারা পাঠানো হবে।")
    assert _clean_reply("আমি নোট করেছি।") == "আমি নোট করেছি।"


# ---- fifth test call: the opening broke on "who are you?" -------------------------------------------------------

async def test_who_are_you_in_the_opening_gets_an_answer_not_a_miss(config, store):
    session, llm, _ = build(config, store, "B001", ["आप आप कुन हो मतलब किस लिए कोल कियो?", "हाँ, मैं राहुल शर्मा हूँ",
                                                    "हा बताये किस लिए फोन की है"], [("जी।", [])], guided_opening=True)
    await start(session)
    for _ in range(3):
        await session._handle_utterance(b"audio")
    said = [t["text"] for t in session.transcript if t["role"] == "bot"]
    assert "Diganta Finance" in said[1] and "ज़रूरी बात" in said[1] and "लोन" not in said[1]   # nothing about the loan yet
    assert "दो मिनट" in said[2]
    assert session.executor.consent is True and session.executor.verified          # "हाँ बताइए…" = yes


async def test_a_lone_yes_does_not_switch_the_call_to_english(config, store):
    class EnglishYes(FakeSTT):
        def transcribe(self, pcm, hint_lang=None, cancel=None):
            return (self.texts.pop(0) if self.texts else ""), "en"

    session, llm, _ = build(config, store, "B001", [], [("जी।", [])])
    session.stt = EnglishYes(["Yes."])
    await start(session)
    verify_now(session)
    await session._handle_utterance(b"audio")
    assert session._lang_key() == "hi"


def test_bengali_in_english_letters_is_noticed():
    from collector.guided import sounds_bengali_roman
    assert sounds_bengali_roman("Arre hai, akhon bolo ki bolbe.")
    assert not sounds_bengali_roman("Bolo Bolo")
