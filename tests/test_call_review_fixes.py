"""Regressions from the recorded calls of 28-29 Nov 2026 (data/recordings): every case here went wrong on a real call."""

from datetime import date

import numpy as np

from collector import guided
from collector.dates import find_amounts, find_dates
from collector.guardrails import detect_signals
from collector.negotiation import Deal, hear
from collector.tts import level
from tests.conftest import FakeLLM
from tests.test_video_call import _session

TODAY, LATEST = date(2026, 11, 29), date(2026, 12, 14)


def test_two_thousand_is_money_not_a_birth_year():
    # "मैं 2000 दूंगा" was dropped as a year, and the full ₹25,900 was read back instead
    assert find_amounts("14 डिसम्बर तक अगर आप तारिक नोट कीजिये तो मैं 2000 दूंगा शयद") == [2000]
    assert find_amounts("14 नावंबर को मैं 2000 दे दूंगा") == [2000]
    assert find_amounts("मेरा जन्म 1989 में हुआ") == [] and find_amounts("1995") == []


def test_an_amount_said_twice_is_not_added_up():
    assert hear("दो हजार दो हजार भरेंगे 14 डिसमबर को", TODAY, LATEST).amount == 2000


def test_february_as_people_say_it():
    for said in ("फेबरुरी बारा को", "फेवरुरी 12 को", "फैवरी 12 को"):
        assert find_dates(said, TODAY) == [date(2027, 2, 12)], said


def test_hindi_hardship_abuse_and_a_question_about_consequences():
    assert "hardship" in detect_signals("मेरा अभी जॉब चला गया तो मैं अभी जॉब ढूंड रहो")
    assert "abuse" in detect_signals("आप मादर चोद हो") and "abuse" in detect_signals("भडवी हो आप")


def test_a_soft_hoarse_yes_is_a_yes():
    for said in ("हाओ", "Ha-ha.", "हागो सक्थिय", "हा, हुरी है"):
        assert guided.is_affirmative(said), said
    assert not guided.is_affirmative("हार गया")


def test_voices_are_levelled_and_never_hit_full_scale():
    loud = np.sin(np.linspace(0, 400, 24000)).astype(np.float32)          # peaks at 1.0, like Piper's output
    quiet = loud * 0.1
    a, b = level(loud), level(quiet)
    rms = lambda x: float(np.sqrt(np.mean(x[np.abs(x) > 0.02] ** 2)))     # noqa: E731
    assert abs(rms(a) - rms(b)) < 0.01 and np.abs(a).max() < 0.93 and a[0] == 0.0


async def test_a_question_about_interest_goes_to_the_model_with_the_figures(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="hi")
    s._identity_ok, s._stage = True, "model"
    s.executor.dispatch("record_consent", {"consented": True})
    deal = s._deal_for()
    assert await s._deal_step("तब तक ब्याज कितना हो जाएगा, टोटल कितना होगा") is False
    facts = s._call_facts("फेबरुरी बारा को ब्याज कितना होगा")
    assert "CALL FACTS" in facts and "ANSWER IT FIRST" in facts and deal.pending is None


async def test_the_same_scripted_question_is_not_asked_twice_in_a_row(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="hi")
    line = "समझ गई जी, पर कम से कम बारह हज़ार नौ सौ पचास रुपये तो देने होंगे। क्या इतना हो पाएगा?"
    assert await s._deal_say("नहीं", line) is True
    s._bot_turn += 1
    assert await s._deal_say("मेरा जॉब चला गया", line) is False       # the model answers instead


async def test_phrased_lines_keep_the_numbers_or_fall_back(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="hi")
    s._identity_ok = True
    s.executor.dispatch("record_consent", {"consented": True})
    s.llm.can_phrase = True
    s.messages.append({"role": "user", "content": "दो हजार दूंगा"})
    fixed = "समझ गई जी, पर कम से कम बारह हज़ार नौ सौ पचास रुपये तो देने होंगे। क्या इतना हो पाएगा?"
    s.llm.rounds = [("अरे, दो हज़ार से तो बात नहीं बनेगी जी। कम से कम बारह हज़ार नौ सौ पचास रुपये चाहिए, इतना हो पाएगा?", [])]
    assert await s._phrase(fixed) != fixed                                 # same amount, own words: used
    s.llm.rounds = [("ठीक है जी, दस हज़ार दे दीजिए, चलेगा?", [])]
    assert await s._phrase(fixed) == fixed                                 # a different amount: never spoken


def test_no_no_go_ahead_im_free_is_a_go_ahead():
    for said in ("नाना अभी बोलिए अभी मैं बाहर हूँ पर फ्री हूँ", "नहीं नहीं बोलिए", "no no, go ahead", "না না, বলুন"):
        assert guided.says_go_ahead(said) and not guided.is_negative(said), said
    assert guided.is_negative("नहीं, अभी बिज़ी हूँ, बाद में बोलिए")


async def test_when_they_cannot_hear_the_agent_gets_louder(config, store, tmp_path):
    from collector.session import _CANT_HEAR

    for said in ("आपका वैस कट गया सॉरी रिपीट करिये", "आवाज़ नहीं आ रही", "थोड़ा ज़ोर से बोलिए", "I can't hear you",
                 "আওয়াজ আসছে না"):
        assert _CANT_HEAR.search(said), said
    s = _session(config, store, tmp_path, language="hi")
    s.tts.loudness = 1.0
    note = s._speak_up()
    s._speak_up(); s._speak_up()
    assert "louder" in note and s.tts.loudness == 2.0                       # capped at +6 dB


def test_the_customers_camera_goes_in_a_corner_of_the_recording():
    import io

    from PIL import Image

    from collector.engine import picture_in_picture

    agent = Image.new("RGB", (640, 480), (0, 0, 0))
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (255, 0, 0)).save(buf, "JPEG")
    out = picture_in_picture(agent, buf.getvalue())
    assert out.size == (640, 480) and out.getpixel((600, 440))[0] > 200 and out.getpixel((10, 10)) == (0, 0, 0)
    assert picture_in_picture(agent, b"not a jpeg") is agent


async def test_can_you_see_me_is_answered_from_the_camera_honestly(config, store, tmp_path):
    from collector.session import _JOKE, _SEE_ME

    for said in ("क्या आप मुझे देख सकते हैं?", "मैं दिख रहा हूँ?", "can you see me", "আমাকে দেখতে পাচ্ছেন?"):
        assert _SEE_ME.search(said), said
    assert _JOKE.search("हाहा मज़ाक कर रहा था") and not _JOKE.search("मेरा जॉब चला गया")
    s = _session(config, store, tmp_path, language="hi")
    assert "camera is off" in s._see_me_note()
    s._camera = True
    s._cues = {"present": True, "clear": False}
    assert "cannot see them clearly" in s._see_me_note()
    s._cues = {"present": True, "clear": True, "scene": "home", "look": {"glasses": True, "colour": "blue", "top": "shirt"}}
    note = s._see_me_note()
    assert "glasses" in note and "blue shirt" in note and "at home" in note and "never face" in note


async def test_a_slow_model_never_holds_up_a_fixed_line(config, store, tmp_path):
    # On a busy graphics card the model took 17 s to re-word "is this a good time?" and the customer heard nothing
    import asyncio
    import time

    class SlowLLM:
        can_phrase, closed = True, False

        async def stream_chat(self, messages, tools=None):
            try:
                await asyncio.sleep(30)
                yield "text", "never"
            finally:
                SlowLLM.closed = True

    s = _session(config, store, tmp_path, llm=SlowLLM(), language="hi")
    s.messages.append({"role": "user", "content": "हाँ, मैं राहुल बोल रहा हूँ"})
    fixed = "धन्यवाद राहुल जी। क्या अभी दो मिनट बात करने का सही समय है?"
    began = time.monotonic()
    assert await s._phrase(fixed) == fixed and time.monotonic() - began < 2.5 and SlowLLM.closed
    began = time.monotonic()                                                  # after one miss: no more waiting this call
    assert await s._phrase(fixed) == fixed and time.monotonic() - began < 0.1


async def test_a_cut_off_reply_is_taken_out_of_the_history(config, store, tmp_path):
    import time
    s = _session(config, store, tmp_path, language="hi")
    s.messages.append({"role": "assistant", "content": "आपकी EMI बाकी है। कल तक हो पाएगा?"})
    now = time.monotonic()
    s._played = [(now - 1, "आपकी EMI बाकी है।"), (now + 3, "कल तक हो पाएगा?")]
    s._note_cut_off()
    assert "कल तक" not in s.messages[-1]["content"] and "कल तक हो पाएगा?" in s._cut_note
