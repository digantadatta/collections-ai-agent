"""The WhatsApp call of 29 November went in circles ("जी, मैं समझ गया। क्या आप कल तक हो पाएगा?"). It must not be able to."""

from datetime import datetime

import pytest

from collector.phonetic import is_no
from collector.stt_gpu import as_hindi

from conftest import FakeLLM
from test_stt_gpu import CPU, Engine, _pcm, _stt, speech  # noqa: F401
from test_video_call import _session


@pytest.fixture(autouse=True)
def today(config, monkeypatch):
    monkeypatch.setattr(type(config.calling), "now", lambda self: datetime(2026, 11, 29, 12, tzinfo=self.tz()))


class Heard(CPU):
    def __init__(self, text):
        super().__init__()
        self.text = text

    def transcribe(self, pcm, hint=None, cancel=None):
        self.calls += 1
        return self.text, hint or "hi"


# -- hearing -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["Nei.", "nei, nei", "नहीं", "nehi", "nahi"])
def test_every_spelling_of_no(text):
    assert is_no(as_hindi(text, "hi")[0]) and is_no(text)


@pytest.mark.parametrize("text,logprob,other,expected", [
    ("Hvað vilja?", -0.47, "हाँ बोलिए", "हाँ बोलिए"),            # looks like Icelandic: the other engine decides
    ("Hvað vilja?", -0.47, "", ""),                              # nobody is sure: ask, do not guess
    ("Nei, nei, Gárhunga.", -1.04, "नहीं नहीं करोंगा", "नहीं नहीं करोंगा"),
    ("और खजय कर दो", -0.86, "", ""),                             # a guess at noise went to the model as if he had said it
    ("yes", -1.10, "यस", "यस"),
    ("थोड़ा धीरे बोलिए", -0.60, "", "थोड़ा धीरे बोलिए"),
])
def test_unclear_speech(text, logprob, other, expected):
    cpu = Heard(other)
    assert _stt(Engine(text, logprob), cpu).transcribe(_pcm(), "hi")[0] == expected and cpu.calls == 1


@pytest.mark.parametrize("text", ["Nei.", "हाँ बोलिये", "मैं सात दिसंबर को 5000 दूंगा", "ok bye"])
def test_clear_speech_is_not_slowed_down(text):
    cpu = Heard("x")
    assert _stt(Engine(text, -0.2), cpu).transcribe(_pcm(), "hi")[0] and cpu.calls == 0


@pytest.mark.parametrize("first,other,expected", [
    ("झाल", "नदाई", ""),                 # two mumbles that differ: ask again
    ("ने", "नहीं", "नहीं"),               # one of them means something
    ("अगा", "", ""),
    ("सैलरी", "सेलरी", "सैलरी"),          # both hear the same word
])
def test_a_short_mumble_needs_both_engines(first, other, expected):
    cpu = Heard(other)
    assert _stt(Engine(first, -0.2), cpu).transcribe(_pcm(), "hi")[0] == expected


def test_the_second_listening_has_no_word_list():
    seen = []
    cpu = Heard("तारीख")
    cpu.transcribe = lambda *a: (seen.append(cpu.expect_money_words) or ("", "hi"))
    stt = _stt(Engine("झाल", -0.2), cpu)
    cpu.expect_money_words = True
    stt.transcribe(_pcm(), "hi")
    assert seen == [False] and cpu.expect_money_words is True


# -- answering ---------------------------------------------------------------------------------------------------------------

def _ready(config, store, tmp_path, llm=None, language="hi"):
    s = _session(config, store, tmp_path, llm=llm, language=language)
    s._stage, s._identity_ok = "model", True
    s.executor.dispatch("record_consent", {"consented": True})
    return s


async def _no(s, text="नहीं"):
    s._user_turns += 1
    await s._screen_signals(text)
    return await s._deal_step(text) or await s._no_ladder(text)


@pytest.mark.parametrize("language", ["hi", "en", "bn"])
async def test_no_five_times_is_five_different_answers_and_then_the_expert(config, store, tmp_path, language):
    s = _ready(config, store, tmp_path, language=language)
    for _ in range(5):
        assert await _no(s)
    assert len(set(s.said())) == len(s.said()) >= 5
    assert s.executor.outcome == "escalated_strategy" and s.executor.promise is None


async def test_the_ladder_asks_about_trouble_before_it_names_a_minimum(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    for _ in range(3):
        await _no(s)
    assert "परेशानी" in s.said()[1] and "कम से कम" in s.said()[2]


async def test_a_yes_to_the_minimum_is_followed_up(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    for _ in range(3):
        await _no(s)
    await _no(s, "हाँ ठीक है")
    assert s.executor.promise is None and "तारीख" in s.said()[-1]


async def test_an_offer_leaves_the_ladder(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    await _no(s)
    await _no(s, "सात दिसंबर को पाँच हज़ार दूँगा")
    await _no(s, "हाँ ठीक है")
    assert s.executor.promise and s.executor.promise["amount"] == 5000


async def test_before_they_agreed_to_talk_there_is_no_ladder(config, store, tmp_path):
    s = _session(config, store, tmp_path, language="hi")
    s._stage = "model"
    assert not await s._no_ladder("नहीं") and not s.said()


@pytest.mark.parametrize("text", ["नहीं, मेरी माँ अस्पताल में है", "नहीं आप कौन हो?", "नहीं, मैनेजर से बात कराओ", "नहीं मैंने पहले ही भर दिया है"])
async def test_a_no_that_says_more_is_for_the_model_and_the_guardrails(config, store, tmp_path, text):
    s = _ready(config, store, tmp_path)
    s._user_turns += 1
    await s._screen_signals(text)
    assert not await s._no_ladder(text)


async def test_the_model_cannot_go_in_circles(config, store, tmp_path):
    """Exactly what it answered on that call, turn after turn."""
    loop = [("जी, मैं समझ गया। क्या कल तक हो पाएगा?", []), ("जी, मैं समझ गया। क्या आप कल तक हो पाएगा?", []),
            ("जी, मैं समझ गया। क्या आप कल तक हो पाएगा?", []), ("जी, मैं समझ गया। क्या आप कल तक हो पाएगा?", [])]
    s = _ready(config, store, tmp_path, llm=FakeLLM(loop))
    for _ in loop:
        s._append_user("हा ओजय को")
        await s._respond()
    said = s.said()
    assert all(a != b for a, b in zip(said, said[1:]))
    assert max(said.count(x) for x in said) == 1


async def test_a_bad_line_is_named_after_two_misses(config, store, tmp_path):
    s = _ready(config, store, tmp_path)
    s.stt.texts = [""] * 3
    for _ in range(3):
        await s._handle_utterance(b"\x00\x10" * 32000)
    assert "लाइन में दिक्कत" in s.said()[-1] and "लाइन में दिक्कत" not in s.said()[0]


@pytest.mark.parametrize("text,go", [("हाँ जी बोलो", True), ("आजी बोले?", True), ("जी बताइए", True), ("बोलिये", True),
                                     ("नहीं", False), ("नहीं अभी मत बोलो", False), ("बाद में बोलो", False)])
async def test_go_ahead_and_talk(config, store, tmp_path, text, go):
    s = _session(config, store, tmp_path, language="hi", llm=FakeLLM([("ठीक है जी।", [])]))
    s._stage, s._identity_ok = "consent", True
    await s._guided_step(text)
    assert (s.executor.consent is True) is go
