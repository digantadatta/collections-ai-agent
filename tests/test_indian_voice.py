"""The agents' English is an Indian voice, matching the Indian face, with the older voice as a fallback."""

import numpy as np
import pytest

from collector import setup_models
from collector.tts import PiperTTS


class Voice:
    def __init__(self):
        self.used = []

    def synthesize(self, text, syn_config=None):
        self.used.append(syn_config)
        return [type("C", (), {"audio_float_array": np.zeros(2205, np.float32), "sample_rate": 22050})()]


def _tts(config, gender, tmp_path, files):
    config.set_agent_gender(gender)
    for f in files:
        (tmp_path / f"{f}.onnx").write_bytes(b"x")
    tts = PiperTTS(config.models.tts.model_copy(update={"models_dir": str(tmp_path)}))
    tts._voices = {f: Voice() for f in files}
    return tts


@pytest.mark.parametrize("gender,speaker", [("male", 26), ("female", 87)])
def test_each_agent_is_their_own_indian_speaker(config, tmp_path, gender, speaker):
    tts = _tts(config, gender, tmp_path, ["en_GB-vctk-medium"])
    tts.synthesize("Hello, how are you today?")
    assert tts._voices["en_GB-vctk-medium"].used[0].speaker_id == speaker


@pytest.mark.parametrize("gender,old", [("male", "en_US-ryan-medium"), ("female", "en_US-amy-medium")])
def test_without_the_indian_voice_the_old_one_speaks(config, tmp_path, gender, old):
    tts = _tts(config, gender, tmp_path, [old])
    tts.synthesize("Hello there.")
    [used] = tts._voices[old].used
    assert used.speaker_id is None


def test_one_voice_file_is_listed_once_for_both_agents(config, monkeypatch):
    monkeypatch.setattr(setup_models, "_whisper_present", lambda m: True)
    keys = [i.key for i in setup_models.pending_items(config)]
    assert keys.count("piper:en_GB-vctk-medium") == 1 and not any("#" in k for k in keys)


def test_the_hindi_voice_never_gets_a_speaker_number(config, tmp_path):
    tts = _tts(config, "male", tmp_path, ["en_GB-vctk-medium", "hi_IN-pratham-medium"])
    tts.synthesize("नमस्ते, आप कैसे हैं?")
    assert tts._voices["hi_IN-pratham-medium"].used[0].speaker_id is None
