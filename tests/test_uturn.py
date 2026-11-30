"""They agree, then back out: the agent says so like a person would, and no promise stays in the books."""

import pytest

from collector.guardrails import detect_signals

from test_video_call import _session


@pytest.fixture(autouse=True)
def today(config, monkeypatch):
    """The sentences name dates in December 2026."""
    from datetime import datetime

    monkeypatch.setattr(type(config.calling), "now", lambda self: datetime(2026, 11, 29, 12, tzinfo=self.tz()))


async def _agreed(config, store, tmp_path, language="hi", saved=False):
    s = _session(config, store, tmp_path, language=language)
    s._stage, s._identity_ok = "model", True
    s.executor.dispatch("record_consent", {"consented": True})
    for text in (["मैं सात दिसंबर को पाँच हज़ार दूँगा"] + (["हाँ ठीक है"] if saved else [])):
        await _say(s, text)
    return s


async def _say(s, text):
    s._user_turns += 1
    await s._screen_signals(text)
    return await s._deal_step(text)


@pytest.mark.parametrize("text", ["मैं पेमेंट नहीं करूँगा", "नहीं करूंगा पेमेंट", "मुझे नहीं देना है पैसा", "माइंड चेंज कर लिया", "पैसा नहीं दूंगा",
                                  "अब नहीं देना", "nahi karunga payment", "I changed my mind, I'm not paying", "मैं नहीं दूँगा"])
def test_refusals_are_recognised(text):
    assert "refusal" in detect_signals(text)


@pytest.mark.parametrize("text", ["मैं नहीं बोलूँगा", "OTP नहीं देना चाहिए ना", "मैं सात तारीख को दूँगा", "मुझे नहीं पता", "समझ नहीं आया"])
def test_other_sentences_are_not_refusals(text):
    assert "refusal" not in detect_signals(text)


@pytest.mark.parametrize("text", ["नहीं, मैं पेमेंट नहीं करूँगा", "मैं नहीं दूँगा", "माइंड चेंज कर लिया, नहीं करूँगा"])
async def test_backing_out_is_called_out(config, store, tmp_path, text):
    s = await _agreed(config, store, tmp_path)
    assert await _say(s, text) and "अभी तो आप बोले थे" in s.said()[-1] and "नहीं चलेगा" in s.said()[-1]
    assert s.executor.promise is None


async def test_a_saved_promise_that_is_taken_back_does_not_stay(config, store, tmp_path):
    s = await _agreed(config, store, tmp_path, saved=True)
    assert s.executor.promise and s.executor.promise["amount"] == 5000
    await _say(s, "नहीं मैं पेमेंट नहीं करूँगा")
    assert s.executor.promise is None and store.get("B001").get("promise") is None
    assert s.executor.final_status("refused")[0] != "promise_to_pay"
    assert "promise_withdrawn" in (tmp_path / "events.jsonl").read_text(encoding="utf-8")


async def test_it_is_said_once_only(config, store, tmp_path):
    s = await _agreed(config, store, tmp_path)
    await _say(s, "मैं पेमेंट नहीं करूँगा")
    await _say(s, "ठीक है, सात दिसंबर को पाँच हज़ार दूँगा")
    await _say(s, "मैं पेमेंट नहीं करूँगा")
    assert sum("अभी तो आप बोले थे" in t for t in s.said()) == 1 and s.executor.promise is None


async def test_after_it_they_can_still_agree(config, store, tmp_path):
    s = await _agreed(config, store, tmp_path)
    await _say(s, "मैं पेमेंट नहीं करूँगा")
    await _say(s, "अच्छा ठीक है, आठ दिसंबर को पाँच हज़ार दूँगा")
    await _say(s, "हाँ ठीक है")
    assert s.executor.promise and s.executor.promise["date"] == "2026-12-08"


@pytest.mark.parametrize("text", ["मेरी नौकरी चली गई, मैं नहीं दे पाऊँगा", "मैं नहीं दे पाऊँगा, अस्पताल में हूँ", "I can't pay, I lost my job"])
async def test_trouble_is_not_called_out(config, store, tmp_path, text):
    s = await _agreed(config, store, tmp_path)
    await _say(s, text)
    assert not any("अभी तो आप बोले थे" in t for t in s.said())


async def test_another_date_is_an_offer_not_a_uturn(config, store, tmp_path):
    s = await _agreed(config, store, tmp_path)
    await _say(s, "नहीं, सात को नहीं दूँगा, नौ दिसंबर को दूँगा")
    assert not any("अभी तो आप बोले थे" in t for t in s.said())


async def test_without_an_agreement_a_refusal_is_just_a_refusal(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="hi")
    s._stage, s._identity_ok = "model", True
    s.executor.dispatch("record_consent", {"consented": True})
    assert not await _say(s, "मैं पेमेंट नहीं करूँगा")


@pytest.mark.parametrize("language,word", [("en", "you just told me"), ("bn", "এইমাত্র তো বললেন")])
async def test_in_every_language(config, store, tmp_path, language, word):
    s = await _agreed(config, store, tmp_path, language=language)
    await _say(s, "I won't pay" if language == "en" else "মাইন্ড চেঞ্জ, मैं पेमेंट नहीं करूँगा")
    assert word in s.said()[-1]


def test_the_line_never_threatens():
    from collector.negotiation import LINES

    words = " ".join(LINES["uturn"].values()).lower()
    assert not any(w in words for w in ("police", "court", "legal", "पुलिस", "कोर्ट", "केस", "घर", "পুলিশ", "আদালত"))
