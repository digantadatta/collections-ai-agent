from collector.hindi_speech import HI_UNITS, number_to_hindi, to_hindi_speech


def test_the_number_table_is_complete():
    assert len(HI_UNITS) == 100 and len(set(HI_UNITS)) == 100


def test_numbers_are_spoken_in_hindi():
    assert number_to_hindi(8950) == "आठ हज़ार नौ सौ पचास"
    assert number_to_hindi(142000) == "एक लाख बयालीस हज़ार"
    assert number_to_hindi(450) == "चार सौ पचास"
    assert number_to_hindi(15) == "पंद्रह"


def test_a_hinglish_sentence_becomes_one_script_so_one_voice_speaks_it():
    out = to_hindi_speech("मैं company की virtual assistant हूँ, और यह call record हो रही है।")
    assert out == "मैं कंपनी की वर्चुअल असिस्टेंट हूँ, और यह कॉल रिकॉर्ड हो रही है।"
    assert not any(c.isascii() and c.isalpha() for c in out)


def test_amounts_dates_and_digits_inside_hindi_are_spoken_in_hindi():
    out = to_hindi_speech("आपकी EMI eight thousand nine hundred fifty rupees है, due date fifteenth November है।")
    assert "आठ हज़ार नौ सौ पचास रुपये" in out and "पंद्रह नवंबर" in out and "ई एम आई" in out
    assert "₹" not in to_hindi_speech("आपकी ₹8,950 की EMI बाकी है।")
    assert "आठ हज़ार नौ सौ पचास" in to_hindi_speech("आपकी ₹8,950 की EMI बाकी है।")
    assert "इक्कीस" in to_hindi_speech("मैं twenty first को पे कर दूँगा।")


def test_names_use_their_hindi_spelling_and_unknown_words_are_left_alone():
    out = to_hindi_speech("नमस्ते, मैं Diganta Finance से Rohit बोल रहा हूँ। zorblax ठीक है।",
                          {"Diganta Finance": "दिगंत फ़ाइनेंस", "Rohit": "रोहित"})
    assert "दिगंत फ़ाइनेंस से रोहित" in out and "zorblax" in out


def test_pure_english_is_untouched():
    text = "Thank you, Rahul. Is this a good time to talk?"
    assert to_hindi_speech(text) == text


def test_iso_dates_are_spoken_as_dates_not_digits():
    from collector.tts import clean_for_speech

    assert "28 नवंबर" not in to_hindi_speech("वादा 2026-11-28 को है।")        # digits become Hindi words
    assert "अट्ठाईस नवंबर" in to_hindi_speech("वादा 2026-11-28 को है।")
    assert clean_for_speech("The date is 2026-11-28.") == "The date is twenty eighth November."
