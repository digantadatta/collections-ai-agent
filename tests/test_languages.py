"""English, Hindi and Bengali: number words, the guardrails, and switching language when the customer asks."""

import pytest

from collector import guardrails
from collector.bengali_speech import BN_UNITS, number_to_bengali, to_bengali_speech
from collector.guided import detect_language_request
from collector.prompt import opening_line
from collector.tts import split_by_script

from test_session import bot_lines, build, start


def test_the_bengali_number_table_is_complete():
    assert len(BN_UNITS) == 100 and len(set(BN_UNITS)) == 100


def test_numbers_are_spoken_in_bengali():
    assert number_to_bengali(8950) == "আট হাজার নয়শো পঞ্চাশ"
    assert number_to_bengali(142000) == "এক লক্ষ বিয়াল্লিশ হাজার"
    assert number_to_bengali(450) == "চারশো পঞ্চাশ"
    assert number_to_bengali(15) == "পনেরো" and number_to_bengali(99) == "নিরানব্বই"


def test_a_bengali_sentence_with_english_amounts_becomes_one_script():
    out = to_bengali_speech("আপনার ইএমআই eight thousand nine hundred fifty rupees বকেয়া, due date fifteenth November।")
    assert "আট হাজার নয়শো পঞ্চাশ টাকা" in out and "পনেরো নভেম্বর" in out
    assert "₹" not in to_bengali_speech("আপনার ₹8,950 বকেয়া আছে।")
    assert "আট হাজার নয়শো পঞ্চাশ" in to_bengali_speech("আপনার ₹8,950 বকেয়া আছে।")
    names = {"Diganta Finance": "ডিগান্টা ফাইন্যান্স"}
    assert "ডিগান্টা ফাইন্যান্স থেকে" in to_bengali_speech("Diganta Finance থেকে বলছি", names)


def test_english_and_hindi_text_pass_through_the_bengali_converter_untouched():
    assert to_bengali_speech("Thank you, Rahul.") == "Thank you, Rahul."
    assert to_bengali_speech("नमस्ते, मैं Rohit हूँ") == "नमस्ते, मैं Rohit हूँ"


def test_the_voice_is_chosen_by_script():
    runs = split_by_script("নমস্কার, আমি Rohit বলছি। नमस्ते hello")
    assert [lang for lang, _ in runs] == ["bn", "en", "bn", "hi", "en"]


def test_bengali_opening_discloses_assistant_and_recording(config):
    line = opening_line(config, {"name": "Rahul Sharma", "name_bn": "রাহুল শর্মা", "language": "bn"})
    assert "রোহিত" in line and "ভার্চুয়াল অ্যাসিস্ট্যান্ট" in line and "রেকর্ড" in line and "রাহুল শর্মা" in line
    assert "ইএমআই" not in line and "লোন" not in line      # nothing about money before identity is confirmed


@pytest.mark.parametrize("text,wanted", [
    ("please speak in English", "en"), ("English please", "en"), ("अंग्रेजी में बोलिए", "en"),
    ("Hindi mein baat kijiye", "hi"), ("हिंदी में बात कीजिए", "hi"), ("hindi", "hi"),
    ("বাংলায় কথা বলুন", "bn"), ("can we talk in Bengali?", "bn"), ("bangla", "bn"),
    ("ইংরেজিতে কথা বলুন", "en"), ("हिन्दी में बोलो", "hi"),
])
def test_asking_for_another_language_is_recognised(text, wanted):
    assert detect_language_request(text) == wanted


@pytest.mark.parametrize("text", [
    "yes this is Rahul", "I know English but tell me about the loan please",
    "मैं हिंदी बोल सकता हूँ लेकिन लोन के बारे में बताइए", "English or Hindi, either is fine", "हाँ बोलिए",
])
def test_ordinary_sentences_do_not_switch_language(text):
    assert detect_language_request(text) is None


def test_bengali_guardrails_block_threats_and_money_talk_before_identity():
    assert guardrails.check_bot_text("পুলিশ আপনার বাড়িতে আসবে", True, "bn", "Rohit", "DF").reason == "threat"
    assert guardrails.check_bot_text("আপনার ওটিপি বলুন", True, "bn", "Rohit", "DF").reason == "credentials"
    blocked = guardrails.check_bot_text("আপনার লোনের টাকা বকেয়া আছে", False, "bn", "Rohit", "DF")
    assert blocked.reason == "preverify" and "টাকা" not in blocked.text and "লোন" not in blocked.text
    assert guardrails.check_bot_text("আপনার ইএমআই বকেয়া আছে", True, "bn", "Rohit", "DF").ok


def test_bengali_customer_signals_are_understood():
    assert "stop_calling" in guardrails.detect_signals("আর ফোন করবেন না")
    assert "refusal" in guardrails.detect_signals("আমি আর টাকা দেব না")
    assert "already_paid" in guardrails.detect_signals("আমি টাকা দিয়ে দিয়েছি")
    assert "distress" in guardrails.detect_signals("আমি আত্মহত্যা করতে চাই")


async def test_asking_for_english_in_the_scripted_opening_switches_and_repeats_the_question(config, store):
    session, llm, _ = build(config, store, "B001", ["please speak in English"], [], guided_opening=True)
    await start(session)
    assert session.borrower["language"] == "hinglish" and session._hint_lang() == "hi"
    await session._handle_utterance(b"audio")
    assert session.borrower["language"] == "en" and session._hint_lang() == "en"
    said = bot_lines(session)[-1]
    assert said.startswith("Sure, I'll continue in English.") and "Am I speaking with Rahul" in said
    assert llm.calls == 0                                   # still the scripted opening, no model involved
    assert "English" in session.messages[0]["content"]      # the model's instructions follow the new language


async def test_asking_for_bengali_without_the_voice_installed_is_declined_politely(config, store):
    session, llm, _ = build(config, store, "B001", ["বাংলায় কথা বলুন"], [], guided_opening=True)
    session.tts.has_voice = lambda lang: lang != "bn"
    await start(session)
    await session._handle_utterance(b"audio")
    assert session.borrower["language"] == "hinglish"       # unchanged: it could not be spoken
    assert "बांग्ला" in bot_lines(session)[-1]


async def test_switching_to_bengali_changes_the_scripted_lines_and_the_speech_to_text_language(config, store):
    session, llm, _ = build(config, store, "B001", ["বাংলায় কথা বলুন"], [], guided_opening=True)
    await start(session)
    await session._handle_utterance(b"audio")
    assert session._hint_lang() == "bn" and session._lang_key() == "bn"
    said = bot_lines(session)[-1]
    assert "বাংলায়" in said and "-এর সাথে কথা বলছি" in said


async def test_switching_language_later_in_the_call_steers_the_model(config, store):
    session, llm, _ = build(config, store, "B001", ["Hindi mein baat kijiye"], [("जी, ज़रूर।", [])])
    session.borrower = {**session.borrower, "language": "en"}
    session.executor.consent = True
    session.executor.verified = True
    await start(session)
    await session._handle_utterance(b"audio")
    assert session.borrower["language"] == "hi"
    last_user = [m for m in llm.seen[-1] if m["role"] == "user"][-1]["content"]
    assert "continue in Hindi" in last_user and "only Hindi" in last_user
    assert "Speak Hindi" in llm.seen[-1][0]["content"]
