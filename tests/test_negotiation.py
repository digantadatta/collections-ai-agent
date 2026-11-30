"""Offer -> read back -> yes -> saved -> the rest -> goodbye, all in code. Sentences are from real calls unless noted."""

import json
from datetime import date

import pytest

from collector import guided, phonetic
from collector.negotiation import hear
from conftest import FakeSTT
from test_session import bot_lines, build, start, verify_now

TODAY, LATEST, DEC7, JAN7 = date(2026, 11, 29), date(2026, 12, 14), date(2026, 12, 7), date(2027, 1, 7)


async def talk(config, store, lines, rounds=()):
    """Run the customer's lines through a verified call. The model has nothing useful to say unless rounds are given."""
    session, llm, events = build(config, store, "B001", list(lines), list(rounds) or [("जी।", [])] * 20)
    await start(session)
    verify_now(session)
    session.executor._today = TODAY
    for _ in lines:
        if session.executor.ended:
            break
        await session._handle_utterance(b"audio")
    return session, llm


# ---- what was heard ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, known, want", [
    ("अबही तो मेरा हो नहीं पयगा सेलर निया अगले महीने साथ तरीक को शवेत कर सकता", None, {"date": DEC7}),
    ("मैं 7 तरीक दिसमपर का मैं पाच्छदर दूंगा और जैनूरी पे मैं बाखी का दे दूंगा", None,
     {"date": DEC7, "amount": 5000, "partial": True, "rest_month": date(2027, 1, 1)}),
    ("मैं सात्तारीख, दिसंबर का, मैं पाचज़ार दूंगा, और जनवरी पे मैं बाकी का दे दूंगा", None,
     {"date": DEC7, "amount": 5000, "partial": True, "rest_month": date(2027, 1, 1)}),
    ("नहीं, साथ दिसमबर को में पाचेर तो बहरी रहो, और में साथ जनवरी में बागी का रखम दे दुं", DEC7,
     {"date": DEC7, "amount": 5000, "partial": True, "rest_date": JAN7}),
    ("साथ जनवरी को दूंगा और साथ दसमपर को दूंगा ये दोनो दें", DEC7, {"date": DEC7, "rest_date": JAN7}),
    ("सात जन्वरी पे", DEC7, {"rest_date": JAN7}),
    ("और बाखी का मैं जनरे पे दूँँगा, तेके", DEC7, {"partial": True, "rest_month": date(2027, 1, 1)}),
    ("साथ दिसमबर को में पाछे जर भरुंगा बाखी के पैसा अगले महिना", None,
     {"date": DEC7, "amount": 5000, "partial": True, "rest_month": date(2027, 1, 1)}),
    ("5,0 बरुंगा अगले मन्त पे, और इसके बाद मैं ख्लीर कर दुग़ूँ", DEC7, {"partial": True}),     # amount cut off: ask
    ("मैं 6,008 दिसमबर को दूंगा", None, {"date": date(2026, 12, 8), "amount": 6000}),           # "छह हज़ार आठ दिसंबर"
    ("I can pay 5,000 on 7th December", None, {"date": DEC7, "amount": 5000}),
    ("चार हज़ार चार सौ पचहत्तर नहीं, पाँच हज़ार दूँगा", None, {"amount": 5000}),
    ("आज नहीं हो पाएगा", None, {}),
    ("तेरह दिसंबर को मैं नहीं भर पाऊँगा", None, {}),
    ("अच्छा है बाखी", None, {}),
])
def test_what_was_offered(text, known, want):
    h = hear(text, TODAY, LATEST, known)
    got = {k: v for k, v in h.__dict__.items() if v}
    assert got == want


@pytest.mark.parametrize("text", ["तीके", "आ, तीके, अपी.", "अके", "तेख ये, अगे", "तीक है, अगर", "Uh-huh. Take it. Okay.",
                                  "तीके तेंक्य। तेंक्य। देदूंगा नो इश्", "और बाखी का मैं जनरे पे दूँँगा, तेके", "ठीक है ना"])
def test_a_yes_is_recognised_by_sound(text):
    assert phonetic.is_yes(text)


@pytest.mark.parametrize("text", ["हा बताये किस लिए फून की है", "हा बताईए", "हाँ बोलिए", "हा, मैं राहुल शर्मा ही हूँ", "हा भाई, बुलो",
                                  "अच्छा", "thank you", "हाँ सुन रहा हूँ", "ठीक है बताइए", "हाँ मैं सोच के बताता हूँ",
                                  "ठीक है मैं देखता हूँ", "ना, नोट मत कीजिए", "नोट मत करना", "हाँ हाँ समझ गया आगे बोलो",
                                  "नहीं", "ठीक नहीं है", "हाँ नहीं", "ok no", "ना ठीक नहीं है", "ठीक है लेकिन लिंक कब आएगा", "एक", "कल तक", "Huh", "अगे",
                                  "मैं नहीं दुंगा पैसा", "क्या बोल रहे हो", "बई तु के बुदबख है क्या", "मेरी सैलरी सात को आएगी"])
def test_these_are_not_a_yes(text):
    assert not phonetic.is_yes(text)


@pytest.mark.parametrize("text", ["अगे बेबे", "ताटा बैबे", "Okay, bye bye", "अगर, बाय बाय", "अब आप हैंग़ब कर दीजे फोन को"])
def test_a_goodbye_is_recognised_by_sound(text):
    assert phonetic.is_farewell(text)


@pytest.mark.parametrize("text", ["हा, बाय, बोलो", "बाई मैं, बाई मैं", "पापा", "मैं नहीं बोलुंगा मेरे सल्री का बायागा"])
def test_these_are_not_a_goodbye(text):
    assert not phonetic.is_farewell(text)


# ---- the sixth call, as it was heard that day -------------------------------------------------------------------

SIXTH_CALL = ["अबही तो मेरा हो नहीं पयगा सेलर निया अगले महीने साथ तरीक को शवेत कर सकता",
              "5,0 बरुंगा अगले मन्त पे, और इसके बाद मैं ख्लीर कर दुग़ूँ", "मदब समजनी आप दूगुर मतलप",
              "मैं 7 तरीक दिसमपर का मैं पाच्छदर दूंगा और जैनूरी पे मैं बाखी का दे दूंगा", "आ, तीके, अपी."]


async def test_the_sixth_call_is_saved_with_the_january_rest_and_hangs_up(config, store):
    session, llm = await talk(config, store, SIXTH_CALL)
    said = bot_lines(session)
    assert "कितने रुपये" in said[2]                                   # "5,0": asks, does not read back the full amount
    assert session.executor.promise == {"amount": 5000.0, "date": "2026-12-07", "method": "other"}
    saved = store.get("B001")
    assert saved["promise"]["amount"] == 5000
    assert saved["remaining"]["amount"] == 3950 and saved["remaining"]["month"] == "2027-01"
    assert saved["status_text"] == "PTP on 7th Dec · ₹5,000 · rest ₹3,950 in Jan (to confirm)"
    assert session.ended.is_set() and said[-1].endswith("नमस्ते।") and "जनवरी" in said[-1]
    record = json.loads(open(session.calls_path, encoding="utf-8").read().splitlines()[-1])
    assert record["remaining"]["amount"] == 3950 and record["outcome"] == "promise_to_pay"


async def test_the_rest_is_asked_for_once_and_saved_with_its_date(config, store):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "तेख ये, अगे", "सात जन्वरी पे"])
    assert "बाकी तीन हज़ार नौ सौ पचास रुपये" in bot_lines(session)[2]
    rest = store.get("B001")["remaining"]
    assert rest["date"] == "2027-01-07" and rest["status"] == "customer_stated" and rest["within_limit"] is False
    assert "कन्फ़र्म" in bot_lines(session)[-1]                       # noted, never presented as an approved extension
    assert session.ended.is_set()


async def test_a_rest_without_a_date_is_still_in_the_database_and_the_call_ends(config, store):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "ठीक है", "वो देखते हैं"])
    rest = store.get("B001")["remaining"]
    assert rest["amount"] == 3950 and rest["date"] is None and rest["status"] == "date_not_given"
    assert session.ended.is_set()


async def test_theek_hai_bye_saves_but_okay_bye_is_asked_once_and_then_lets_them_go(config, store):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "तीक है बाय बाय"])
    assert session.executor.promise["amount"] == 5000 and session.ended.is_set()
    store.update("B001", promise=None)
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "अखे बाई बाई", "ओके बाय बाय"])
    assert "हाँ या ना" in bot_lines(session)[-2]
    assert session.executor.promise is None and session.ended.is_set()
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "अखे बाई बाई", "हाँ"])
    assert session.executor.promise["amount"] == 5000


async def test_all_of_it_in_january_is_too_late_and_does_not_reuse_an_earlier_date(config, store):
    session, _ = await talk(config, store, ["सात दिसंबर को पाँच हज़ार दूँगा", "जनवरी में पूरा दे दूँगा"])
    assert "चौदह दिसंबर" in bot_lines(session)[-1] and session._deal.pending is None and session._deal.date is None


async def test_below_the_minimum_is_never_offered_by_the_model(config, store):
    session, _ = await talk(config, store, ["सात दिसंबर को दो हज़ार दूँगा", "नहीं इतना नहीं हो पाएगा"],
                            [("जी, मैं समझ सकता हूँ। तो क्या आप आज दो हज़ार रुपये भरेंगे?", [])] * 2)
    assert not any("आज दो हज़ार" in s for s in bot_lines(session))


async def test_a_yes_to_how_much_and_when_is_not_taken_as_an_earlier_sentence(config, store):
    session, _ = await talk(config, store, ["पता नहीं", "येस"],
                            [("EMI आज से पहले भरनी थी। आप कितने रुपये दे पाएँगे?", [])] * 3)
    assert session._deal.pending is None


async def test_paying_everything_leaves_no_rest(config, store):
    session, _ = await talk(config, store, ["सात दिसंबर को पूरा दे दूँगा", "हाँ ठीक है"])
    assert session.executor.promise["amount"] == 8950 and store.get("B001")["remaining"] is None
    assert session.ended.is_set()


async def test_the_call_closes_by_itself_when_the_line_goes_quiet_after_the_promise(config, store, monkeypatch):
    import collector.session as module
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "तीके"])
    assert not session.ended.is_set()
    monkeypatch.setattr(module, "_WRAP_UP_SILENCE_S", 0.0)
    session._playback_end = 0.0
    import asyncio
    await asyncio.wait_for(session.ended.wait(), 10)
    assert session.executor.outcome == "promise_to_pay" and store.get("B001")["remaining"]["amount"] == 3950


# ---- nothing may be saved that was not read back and agreed to ---------------------------------------------------

async def test_okay_without_a_read_back_saves_nothing(config, store):
    session, _ = await talk(config, store, ["ठीक है", "हाँ ठीक है", "अके"])
    assert session.executor.promise is None and not store.get("B001").get("promise")


async def test_a_salary_date_followed_by_okay_to_something_else_saves_nothing(config, store):
    session, _ = await talk(config, store, ["मेरी सैलरी सात तारीख को आएगी"])
    assert session._deal.pending == (8950, DEC7)                      # read back, waiting
    session._signals = set()
    session.stt = FakeSTT(["आप कौन हो", "मैं नहीं दुंगा पैसा", "ठीक है"])
    for _ in range(3):
        await session._handle_utterance(b"audio")
    assert session.executor.promise is None                           # the refusal took the read-back off the table


@pytest.mark.parametrize("answer", ["हा बताये किस लिए फून की है", "हा, मैं राहुल शर्मा ही हूँ", "हाँ बोलिए", "अच्छा",
                                    "ठीक है मैं देखता हूँ", "नहीं", "ठीक नहीं है", "हाँ पर अभी नहीं", "ना", "नहीं नहीं", "मुझे नहीं पता", "एक मिनट", "Huh", "क्या", "अगे"])
async def test_anything_but_a_yes_saves_nothing(config, store, answer):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", answer])
    assert session.executor.promise is None


async def test_a_correction_is_read_back_again_before_it_is_saved(config, store):
    session, _ = await talk(config, store, ["सात दिसंबर को पूरा दे दूँगा", "नहीं, पाँच हज़ार दूँगा"])
    assert session.executor.promise is None and session._deal.pending == (5000, DEC7)


async def test_the_model_cannot_save_or_claim_it_saved(config, store):
    call = {"function": {"name": "record_promise_to_pay",
                         "arguments": {"amount": 8950, "promise_date": "2026-12-07", "customer_confirmed": True}}}
    session, _ = await talk(config, store, ["हाँ ठीक है"],
                            [("", [call]), ("मैंने नोट कर लिया है। आप तीन हज़ार रुपये दे दीजिए। जी बताइए।", [])])
    assert session.executor.promise is None
    assert not any("नोट कर" in s or "तीन हज़ार" in s for s in bot_lines(session)[1:])


async def test_an_offer_below_the_minimum_is_not_saved_as_it_is(config, store):
    session, _ = await talk(config, store, ["सात दिसंबर को दो हज़ार दूँगा"])
    assert "कम से कम" in bot_lines(session)[-1] and session.executor.promise is None


async def test_only_a_far_date_is_not_accepted(config, store):
    session, _ = await talk(config, store, ["जनवरी में पूरा दे दूँगा", "ठीक है"])
    assert session.executor.promise is None and "चौदह दिसंबर" in bot_lines(session)[1]


@pytest.mark.parametrize("answer", ["आई ये नोट कर लिजे, और ये भी लिखिए जैनवरी पे मैं बाखी का पैसा देदोंगा उसके सा",
                                    "तीक है तो मतलब अबही आम लोक तो बात तो फिखस हो गयना, कि साथ तरीख को पाँँ",
                                    "हाँ सात दिसंबर को पक्का", "तीक है, ओके", "यस", "হ্যাঁ ঠিক আছে"])
async def test_real_ways_of_saying_yes_save(config, store, answer):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", answer])
    assert session.executor.promise == {"amount": 5000.0, "date": "2026-12-07", "method": "other"}


async def test_naming_a_month_for_the_rest_means_it_is_a_part_payment(config, store):
    session, _ = await talk(config, store, ["सात दिसंबर को दूँगा और बाकी जनवरी में"])
    assert "कितने रुपये" in bot_lines(session)[-1] and session._deal.pending is None


async def test_restating_the_same_terms_is_a_yes_but_not_with_a_no_or_a_question(config, store):
    for answer, saved in (("सात दिसंबर को मैं पाँच हज़ार भरूँगा", True), ("नना साथ दिसंबर को में पाछी डर परूंगा", False),
                          ("क्या सात दिसंबर को पाँच हज़ार देना है", False)):
        store.update("B001", promise=None)
        session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", answer])
        assert bool(session.executor.promise) is saved, answer


async def test_a_yes_to_can_you_pay_today_is_read_back_not_saved(config, store):
    session, _ = await talk(config, store, ["पता नहीं", "यस"], [("क्या आप इसे आज ही भर सकते हैं?", [])] * 3)
    assert session._deal.pending == (8950, TODAY) and session.executor.promise is None
    assert "नोट कर लूँ" in bot_lines(session)[-1]


async def test_a_question_during_the_read_back_is_answered_and_the_read_back_stands(config, store):
    session, llm = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "अच्छ, और पूँष रहता आप कुन्सा कंपनी से बोल्रो?"],
                              [("मैं Diganta Finance से Rohit बोल रहा हूँ।", [])] * 3)
    assert "Diganta Finance" in bot_lines(session)[-1] and session._deal.pending == (5000, DEC7)


async def test_i_did_not_understand_repeats_the_read_back(config, store):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "मदब समजनी आप दूगुर मतलप"])
    assert bot_lines(session)[-1] == bot_lines(session)[-2] and session._deal.pending == (5000, DEC7)


async def test_a_reply_that_asks_nothing_gets_the_question_added(config, store):
    session, _ = await talk(config, store, ["हा भाई, बुलो"], [("जी, राहुल शर्मा जी।", [])])
    assert bot_lines(session)[-1] == "आप कितने रुपये, और किस तारीख तक दे पाएँगे?"


@pytest.mark.parametrize("text", ["मैं अस्पताल में हूँ", "मैंने पहले ही भर दिया है", "I want to kill myself"])
async def test_nobody_in_trouble_is_asked_for_money_by_the_code(config, store, text):
    session, _ = await talk(config, store, [text], [("मुझे बहुत दुख है।", [])])
    assert not any("कितने रुपये" in s for s in bot_lines(session))


async def test_the_model_cannot_claim_a_link_was_sent(config, store):
    session, _ = await talk(config, store, ["पता नहीं"], [("ठीक है जी। मैं आपको पेमेंट लिंक भेज देता हूँ।", [])] * 2)
    assert not any("लिंक भेज देता" in s for s in bot_lines(session))


async def test_after_consent_the_amount_is_stated_and_payment_is_asked_for(config, store):
    session, llm, _ = build(config, store, "B001", ["मैं राहुल बोल रहा हूँ", "हा बताईए"], [], guided_opening=True)
    await start(session)
    for _ in range(2):
        await session._handle_utterance(b"audio")
    assert "आठ हज़ार नौ सौ पचास रुपये" in bot_lines(session)[-1] and bot_lines(session)[-1].endswith("?")
    assert llm.calls == 0 and session.executor.verified


async def test_plain_hindi_in_a_bengali_call_goes_back_to_hindi(config, store):
    session, _ = await talk(config, store, ["আমি বাংলায় কথা বলতে চাই", "क्या बोल्ट्रे है आप?"])
    assert session._lang_key() == "hi"


def test_long_bengali_sentences_fit_in_whispers_limit(config):
    import numpy as np
    from collector.stt import WhisperSTT
    stt, seen = WhisperSTT(config.models.stt), {}

    class Model:
        def transcribe(self, audio, **kw):
            seen.update(kw)
            return [], None
    stt._model = Model()
    for language in ("bn", "hi"):
        stt.expect_money_words = True
        stt._run(np.zeros(16000 * 20, np.float32), language)
        assert seen["max_new_tokens"] + 100 <= 448


# ---- who may hear about the loan ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["राहुल घर पर नहीं है", "मैं राहुल का भाई बोल रहा हूँ", "Rahul is not here"])
async def test_someone_else_on_the_phone_is_not_taken_for_the_customer(config, store, text):
    session, _, _ = build(config, store, "B001", [text, "हाँ बताइए"], [("जी, मैं बाद में कॉल करूँगा।", [])] * 4,
                          guided_opening=True)
    await start(session)
    await session._handle_utterance(b"audio")
    await session._handle_utterance(b"audio")
    assert guided.speaks_for_someone_else(text)
    assert not session.executor.verified and not session._identity_ok
    assert session.executor.outcome == "wrong_person" and session.ended.is_set()
    assert not any(w in " ".join(bot_lines(session)) for w in ("लोन", "EMI", "loan", "रुपये"))


async def test_a_yes_never_verifies_someone_who_did_not_confirm_the_name(config, store):
    ask = ("क्या अभी दो मिनट बात करने का सही समय है?", [])
    session, _, _ = build(config, store, "B001", ["उम्म", "हम्म", "अम्म", "उह", "हाँ बताइए", "किस लिए फोन किया"], [ask] * 6,
                          guided_opening=True)
    await start(session)
    session._stage = "model"                                          # the opening gave up before the name was confirmed
    session.messages.append({"role": "assistant", "content": ask[0]})
    for _ in range(6):
        await session._handle_utterance(b"audio")
    assert not session.executor.verified


# ---- the rest of what went wrong -----------------------------------------------------------------------------------

async def test_hidden_notes_do_not_pile_up_in_the_models_memory(config, store):
    session, _ = await talk(config, store, ["पैसे नहीं हैं", "देखेंगे", "सैलरी नहीं आई", "पैसे नहीं हैं", "देखेंगे"])
    noted = [m for m in session.messages if m["role"] == "user" and "[Internal note" in m["content"]]
    assert len(noted) <= 1


def test_the_word_list_has_no_amounts_no_bye_and_is_off_for_short_clips_and_before_consent(config):
    from collector.stt import WhisperSTT
    stt = WhisperSTT(config.models.stt)
    assert stt._hotwords(5.0, "hi") is None                           # before consent
    stt.expect_money_words = True
    words = stt._hotwords(5.0, "hi")
    assert "बाकी" in words and "बाय" not in words and "पाँच" not in words and "सात" not in words
    assert stt._hotwords(1.5, "hi") is None and stt._hotwords(5.0, "en") is None


def test_a_run_of_no_is_kept_and_a_syllable_loop_is_dropped():
    from collector.stt import is_unreliable, trim_repetition
    raw = "नहीं, नहीं, नहीं, नहीं, नहीं, नहीं, नहीं, न"
    assert not is_unreliable("नहीं, नहीं, नहीं, नहीं", trim_repetition("नहीं, नहीं, नहीं, नहीं"))
    assert trim_repetition("पाँवावावावावावावावा").startswith("पाँ") and len(trim_repetition("पाँवावावावावावावावा")) < 8
    assert raw.startswith("नहीं")


@pytest.mark.parametrize("seconds, chosen", [(2.2, "hi"), (4.0, "en")])
def test_a_short_clip_cannot_switch_the_language(config, seconds, chosen):
    import numpy as np
    from collector.stt import WhisperSTT, _LanguageGate
    stt = WhisperSTT(config.models.stt)
    stt._model = object()
    gate = stt._gate = _LanguageGate(None)

    def run(audio, language, *a, **kw):            # Whisper is sure this is English ("Uh-huh. Take it. Okay.")
        gate.chosen = gate.decide({"en": 0.81, "hi": 0.09, "bn": 0.01})
        return "Uh-huh. Take it. Okay."
    stt._run = run
    tone = (np.sin(np.arange(int(16000 * seconds)) / 20) * 8000).astype(np.int16).tobytes()
    assert stt.transcribe(tone, "hi")[1] == chosen


async def test_the_rest_is_on_record_even_if_they_hang_up_before_answering(config, store):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", "तीके"])
    await session.hangup()
    saved = store.get("B001")
    assert saved["remaining"]["amount"] == 3950 and saved["remaining"]["date"] is None
    assert saved["status_text"] == "PTP on 7th Dec · ₹5,000 · rest ₹3,950, date not given"


@pytest.mark.parametrize("answer", ["यह नहीं हो पाएगा ठीक है", "इतना नहीं दे सकता ओके", "लिंक कब आएगा ठीक है",
                                    "और ब्याज कितना लगेगा ओके"])
async def test_a_no_or_a_question_that_ends_in_theek_hai_saves_nothing(config, store, answer):
    session, _ = await talk(config, store, ["सात दिसमबर को मैं पाच हजार भरुंगा", answer])
    assert session.executor.promise is None


@pytest.mark.parametrize("key", ["confirm", "again", "minimum", "late", "rest", "close_rest", "overdue", "when"])
def test_rohit_never_speaks_in_the_feminine(key):
    from collector.negotiation import LINES
    from collector.prompt import adapt_gender
    line = adapt_gender(LINES[key]["hi"], "male")
    assert not any(w in line for w in ("रही हूँ", "सकती हूँ", "समझ गई", "नहीं पाई", "लेती", "देती", "ूँगी"))
