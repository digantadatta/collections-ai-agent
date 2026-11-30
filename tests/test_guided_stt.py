import numpy as np

from collector import guided
from collector.stt import looks_like_garbage, normalize_level

B = {"name": "Vikram Singh", "name_hi": "विक्रम सिंह"}


def test_the_real_transcript_garbage_is_rejected():
    assert looks_like_garbage("ॐ" * 80)
    assert looks_like_garbage("thank you thank you thank you thank you thank you")
    assert not looks_like_garbage("हाँ बोलिए")
    assert not looks_like_garbage("1998 1998")
    assert not looks_like_garbage("Yes, I will pay the EMI.")


def test_quiet_audio_is_brought_up_but_silence_is_left_alone():
    quiet = np.array([0.02, -0.05, 0.01], dtype=np.float32)
    assert 0.6 < float(np.max(np.abs(normalize_level(quiet)))) <= 0.71
    hiss = np.array([0.001, -0.002], dtype=np.float32)
    assert np.array_equal(normalize_level(hiss), hiss)


def test_affirmative_and_negative_answers_in_both_languages():
    for yes in ("Yes, tell me what is the reason", "हाँ बोलिए", "जी", "बताईए", "yeah sure", "No problem", "कोई दिक्कत नहीं"):
        assert guided.is_affirmative(yes) or not guided.is_negative(yes), yes
    for no in ("No, I am busy", "नहीं अभी नहीं", "abhi nahi", "wrong number", "call later"):
        assert guided.is_negative(no), no
    assert not guided.is_negative("No problem, go ahead")
    assert not guided.is_negative("कोई दिक्कत नहीं है")


def test_own_name_is_recognised_even_when_the_speech_is_a_little_off():
    assert guided.says_own_name("मैं विक्रम सिंगी बोल रहा हूँ", B)
    assert guided.says_own_name("I am Vikram Singh", B)
    assert not guided.says_own_name("who is this", B)


def test_birth_year_and_pincode_are_pulled_out_of_a_sentence():
    assert guided.extract_verification("1998 1998") == ("birth_year", "1998")
    assert guided.extract_verification("my birth year is 1 9 8 9") == ("birth_year", "1989")
    assert guided.extract_verification("मेरा पिन कोड 400053 है") == ("pincode", "400053")
    assert guided.extract_verification("मेरा जन्म १९८९ में हुआ") == ("birth_year", "1989")
    assert guided.extract_verification("I do not remember") is None


def test_whisper_style_numbers_still_give_a_year_or_pincode():
    assert guided.extract_verification("1,989.") == ("birth_year", "1989")
    assert guided.extract_verification("एक नाव आत नाव") == ("birth_year", "1989")
    assert guided.extract_verification("4, 0, 0, 0, 5, 3.") == ("pincode", "400053")
    assert guided.extract_verification("I have two kids") is None
