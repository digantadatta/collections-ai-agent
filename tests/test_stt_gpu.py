"""The GPU speech engine's guards: silence and noise, garbage, language, and falling back to the processor."""

import numpy as np
import pytest

from collector import stt_gpu
from collector.config import STTConfig
from collector.phonetic import is_explicit_yes, is_farewell, is_yes
from collector.guardrails import detect_signals
from collector.stt_gpu import GpuSTT, mostly_latin


class CPU:
    """Stands in for the faster-whisper engine."""

    def __init__(self, scores=None):
        self.expect_money_words, self.calls, self._model, self.scores = False, 0, self, scores or {"hi": 0.9}

    def transcribe(self, pcm, hint=None, cancel=None):
        self.calls += 1
        return "from the processor", hint or "hi"

    def warm_up(self):
        pass

    def detect_language(self, audio):
        return None, None, list(self.scores.items())


class Engine:
    def __init__(self, text="मैं सात दिसंबर को भरूंगा", logprob=-0.1, error=None):
        self.text, self.logprob, self.error, self.languages = text, logprob, error, []

    def run(self, audio, language):
        self.languages.append(language)
        if self.error:
            raise self.error
        return self.text, self.logprob


def _pcm(seconds=3.0, level=0.3):
    t = np.arange(int(16000 * seconds)) / 16000
    return (np.sin(2 * np.pi * 200 * t) * level * 32767).astype("<i2").tobytes()


@pytest.fixture(autouse=True)
def speech(monkeypatch):
    monkeypatch.setattr(stt_gpu, "speech_seconds", lambda audio: 1.0)


def _stt(engine=None, cpu=None):
    return GpuSTT(STTConfig(), None, cpu or CPU(), engine or Engine())


def test_it_recognises():
    assert _stt().transcribe(_pcm(), "hi") == ("मैं सात दिसंबर को भरूंगा", "hi")


def test_noise_never_reaches_the_engine(monkeypatch):
    """On noise it invents words ("अजय कर दो"), so somebody must be talking first."""
    monkeypatch.setattr(stt_gpu, "speech_seconds", lambda audio: 0.0)
    engine = Engine("अजय कर दो")
    assert _stt(engine).transcribe(_pcm(), "hi") == ("", "hi") and engine.languages == []


def test_silence_is_silence():
    engine = Engine()
    assert _stt(engine).transcribe(b"\0\0" * 16000, "hi")[0] == "" and engine.languages == []


@pytest.mark.parametrize("text,logprob", [("ॐॐॐॐॐॐॐॐ", -0.2), ("कुछ भी", -1.6), ("आप आप आप आप आप आप", -0.3), ("", -0.1)])
def test_garbage_is_dropped(text, logprob):
    cpu = CPU()
    cpu.transcribe = lambda *a: ("", "hi")          # the other engine heard nothing either
    assert _stt(Engine(text, logprob), cpu).transcribe(_pcm(), "hi")[0] == ""


def test_a_stutter_at_the_end_is_cut_not_the_sentence():
    assert _stt(Engine("बाकी जनवरी में भरवगगगगग")).transcribe(_pcm(), "hi")[0].startswith("बाकी जनवरी में")


def test_a_failing_engine_hands_over_to_the_processor_for_good():
    engine, cpu = Engine(error=RuntimeError("device lost")), CPU()
    stt = _stt(engine, cpu)
    assert stt.transcribe(_pcm(), "hi")[0] == "from the processor"
    assert stt.transcribe(_pcm(), "hi")[0] == "from the processor"
    assert cpu.calls == 2 and len(engine.languages) == 1 and "device lost" in stt.failed


def test_a_missing_engine_is_the_processor(monkeypatch, tmp_path):
    monkeypatch.setattr(stt_gpu, "native_module_path", lambda: None)
    monkeypatch.delitem(stt_gpu.sys.modules, "_pywhispercpp", raising=False)
    stt = GpuSTT(STTConfig(), tmp_path / "none.bin", CPU())
    assert stt.transcribe(_pcm(), "hi")[0] == "from the processor"


def test_each_call_language_is_decoded_as_itself():
    """A Bengali call decoded as Hindi came out as Hindi-letter guesses or nothing, and the agent could not follow."""
    engine = Engine()
    stt = _stt(engine)
    for lang in ("bn", "hi", "en"):
        stt.transcribe(_pcm(), lang)
    assert engine.languages == ["bn", "hi", "en"]


def _settle(stt):
    if stt._pending is not None:
        stt._pending.result(2)


def test_bengali_is_noticed_in_the_background_and_counts_from_the_next_turn():
    stt = _stt(Engine("ना आम पुनरों तरीके"), CPU({"bn": 0.7, "hi": 0.2}))
    assert stt.transcribe(_pcm(), "hi")[1] == "hi"
    _settle(stt)
    assert stt.transcribe(_pcm(), "hi")[1] == "bn"


def test_a_short_clip_is_never_used_to_tell_the_language():
    stt = _stt(cpu=CPU({"bn": 0.99}))
    stt.transcribe(_pcm(1.5), "hi")
    assert stt._pending is None


def test_thank_you_in_hindi_does_not_switch_to_english():
    stt = _stt(Engine("ठीक है, thank you, thank you, दे दूंगा"), CPU({"en": 0.91}))
    stt.transcribe(_pcm(), "hi")
    _settle(stt)
    assert stt.transcribe(_pcm(), "hi")[1] == "hi"


def test_real_english_does():
    stt = _stt(Engine("Can you please tell me how much I have to pay"), CPU({"en": 0.95}))
    stt.transcribe(_pcm(), "hi")
    _settle(stt)
    assert stt.transcribe(_pcm(), "hi")[1] == "en"


def test_an_unsure_check_changes_nothing():
    stt = _stt(cpu=CPU({"bn": 0.5, "hi": 0.45}))
    stt.transcribe(_pcm(), "hi")
    _settle(stt)
    assert stt.transcribe(_pcm(), "hi")[1] == "hi"


def test_a_new_call_forgets_the_last_customers_language():
    stt = _stt(cpu=CPU({"bn": 0.9}))
    stt.transcribe(_pcm(), "hi")
    _settle(stt)
    stt.transcribe(_pcm(), "hi")
    stt.expect_money_words = False               # what the session does at the start of every call
    assert stt.transcribe(_pcm(1.0), "hi")[1] == "hi"


def test_a_failing_language_check_is_harmless():
    cpu = CPU()
    cpu.detect_language = lambda audio: 1 / 0
    stt = _stt(cpu=cpu)
    stt.transcribe(_pcm(), "hi")
    try:
        _settle(stt)
    except ZeroDivisionError:
        pass
    assert stt.transcribe(_pcm(), "hi")[1] == "hi"


def test_mostly_latin():
    assert mostly_latin("can you tell me more") and not mostly_latin("ठीक है thank you") and not mostly_latin("Yes okay")


# -- how this engine spells short answers ------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["Okay, bye-bye.", "okay, बाइब बाइब", "bye-bye"])
def test_its_goodbyes(text):
    assert is_farewell(text)


@pytest.mark.parametrize("text", ["येस्ट", "येश"])
def test_its_yes(text):
    assert is_yes(text)


def test_okay_bye_is_still_not_an_explicit_yes():
    assert not is_explicit_yes("Okay, bye-bye.")


@pytest.mark.parametrize("text,refused", [("मैं नहीं ब्दुन्गा", True), ("नहीं बदुनगा", True), ("मैं नहीं बोलूँगा", False),
                                          ("मैं नहीं आऊँगा", False)])
def test_its_refusals(text, refused):
    assert ("refusal" in detect_signals(text)) is refused


# -- a number that makes no sense ------------------------------------------------------------------------------------------

class Other(CPU):
    def __init__(self, text):
        super().__init__()
        self.text = text

    def transcribe(self, pcm, hint=None, cancel=None):
        self.calls += 1
        return self.text, "hi"


def test_fifty_rupees_gets_a_second_opinion():
    cpu = Other("मैं साथ दिसंबर को पांच हजार दूंगा")
    assert _stt(Engine("मैं साथ दिसंबर को 50 दूंगा"), cpu).transcribe(_pcm(), "hi")[0] == cpu.text


def test_the_second_opinion_only_wins_with_a_real_amount():
    cpu = Other("मैं साथ दिसंबर को पचास दूंगा")
    assert _stt(Engine("मैं साथ दिसंबर को 50 दूंगा"), cpu).transcribe(_pcm(), "hi")[0] == "मैं साथ दिसंबर को 50 दूंगा"


@pytest.mark.parametrize("text", ["मैं सात दिसंबर को 5000 दूंगा", "हाँ ठीक है", "7 तारीख को दूंगा", "7 दिसंबर को मैं 5000 भरूंगा बाकी अगले महीने"])
def test_ordinary_sentences_are_not_slowed_down(text):
    cpu = Other("x")
    assert _stt(Engine(text), cpu).transcribe(_pcm(), "hi")[0] == text and cpu.calls == 0


@pytest.mark.parametrize("text", ["मैं 5000 दूंगा", "8950 रुपये", "10000 rupees", "1800-000-0000", "2026-12-07 को 5000"])
def test_digits_are_never_cut_as_a_stutter(text):
    """"5000" became "50": the stutter cleaner squeezed the zeros, and a promise of 5,000 was read back as 8,950."""
    from collector.stt import trim_repetition

    assert trim_repetition(text) == text
