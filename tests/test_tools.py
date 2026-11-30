from datetime import date, timedelta

from collector.tools import (ToolExecutor, describe_status, follow_up_date, number_to_words, say_amount,
                             say_date, short_date)

TODAY = date(2026, 11, 27)


def make(config, store, bid="B001"):
    return ToolExecutor(config, store, bid, "call1", events_path=str(store.state_path.parent / "ev.jsonl"),
                        today=TODAY)


def verified(config, store, bid="B001"):
    ex = make(config, store, bid)
    ex.tool_record_consent(True)
    birth = store.get(bid)["verification"]["birth_year"]
    assert ex.tool_verify_identity("birth_year", birth)["verified"]
    return ex


def test_numbers_are_spoken_the_indian_way():
    assert number_to_words(8950) == "eight thousand nine hundred fifty"
    assert number_to_words(142000) == "one lakh forty two thousand"
    assert say_amount(8950) == "eight thousand nine hundred fifty rupees"
    assert say_date(date(2026, 12, 2)) == "second December"


def test_short_dates_read_like_agent_notes():
    assert [short_date(date(2026, 12, d)) for d in (1, 2, 3, 4, 11, 12, 13, 22, 23)] == [
        "1st Dec", "2nd Dec", "3rd Dec", "4th Dec", "11th Dec", "12th Dec", "13th Dec", "22nd Dec", "23rd Dec"]


def test_identity_needs_consent_first(config, store):
    config.calling.require_security_check = True
    ex = make(config, store)
    result = ex.tool_verify_identity("birth_year", "1989")
    assert not result["success"] and "consent" in result["message"].lower()
    ex.tool_record_consent(True)
    assert ex.tool_verify_identity("birth_year", "1989")["verified"]


def test_loan_details_locked_until_verified(config, store):
    config.calling.require_security_check = True
    ex = make(config, store)
    ex.tool_record_consent(True)
    assert not ex.tool_get_loan_details()["success"]
    assert not ex.tool_get_payment_options()["success"]
    ex.tool_verify_identity("birth_year", "1989")
    details = ex.tool_get_loan_details()
    assert details["overdue_amount"] == 8950
    # B001 is a Hinglish customer: amounts come in Hindi words, so the model never has to translate numbers.
    assert details["overdue_amount_spoken"] == "आठ हज़ार नौ सौ पचास रुपये"
    assert details["late_fee_spoken"] == "चार सौ पचास रुपये"
    ex.language = "en"
    assert ex.tool_get_loan_details()["overdue_amount_spoken"] == "eight thousand nine hundred fifty rupees"


def test_loan_details_give_the_calendar_and_days_overdue_in_words(config, store):
    from datetime import date
    ex = make(config, store)
    ex._today = date(2026, 11, 28)
    ex.tool_record_consent(True)
    details = ex.tool_get_loan_details()
    assert details["today"] == "2026-11-28"
    assert details["latest_allowed_date"] > details["today"]
    assert details["days_past_due_spoken"].endswith("दिन")
    assert "already passed" in details["note"]


def test_three_wrong_answers_lock_identity(config, store):
    config.calling.require_security_check = True
    ex = make(config, store)
    ex.tool_record_consent(True)
    for _ in range(2):
        assert "attempt" in ex.tool_verify_identity("birth_year", "2000")["message"]
    locked = ex.tool_verify_identity("birth_year", "2001")
    assert "identity_failed" in locked["message"]
    assert not ex.tool_verify_identity("birth_year", "1989")["verified"]   # stays locked
    assert not ex.verified


def test_wrong_answer_never_reveals_the_right_one(config, store):
    config.calling.require_security_check = True
    ex = make(config, store)
    ex.tool_record_consent(True)
    assert "1989" not in ex.tool_verify_identity("birth_year", "1990")["message"]


def test_declined_consent_blocks_everything(config, store):
    ex = make(config, store)
    result = ex.tool_record_consent(False)
    assert "loan" in result["message"].lower() and ex.consent is False
    assert not ex.tool_verify_identity("birth_year", "1989")["success"]


def test_promise_must_be_confirmed(config, store):
    ex = verified(config, store)
    result = ex.tool_record_promise_to_pay(8950, TODAY.isoformat(), "upi", customer_confirmed=False)
    assert not result["success"] and "confirmed" in result["message"].lower()


def test_promise_for_today_is_accepted_and_status_saved(config, store):
    ex = verified(config, store)
    result = ex.tool_record_promise_to_pay(8950, TODAY.isoformat(), "upi", customer_confirmed=True)
    assert result["success"]
    saved = store.get("B001")
    assert saved["status"] == "promise_to_pay"
    assert saved["status_text"] == "PTP on 27th Nov · ₹8,950"
    assert saved["next_follow_up"] == "2026-11-28"


def test_promise_status_matches_the_example_wording(config, store):
    ex = verified(config, store)
    ex.tool_record_promise_to_pay(5000, (TODAY + timedelta(days=5)).isoformat(), customer_confirmed=True)
    assert store.get("B001")["status_text"].startswith("PTP on 2nd Dec")


def test_promise_limits_are_enforced(config, store):
    ex = verified(config, store)                       # 12 days overdue: 15 day window
    far = (TODAY + timedelta(days=16)).isoformat()
    assert not ex.tool_record_promise_to_pay(8950, far, customer_confirmed=True)["success"]
    assert not ex.tool_record_promise_to_pay(8950, "2026-11-01", customer_confirmed=True)["success"]
    assert not ex.tool_record_promise_to_pay(1000, TODAY.isoformat(), customer_confirmed=True)["success"]
    assert not ex.tool_record_promise_to_pay(900000, TODAY.isoformat(), customer_confirmed=True)["success"]
    assert ex.tool_record_promise_to_pay(4475, TODAY.isoformat(), customer_confirmed=True)["success"]


def test_severe_loans_get_a_shorter_window(config, store):
    ex = verified(config, store, "B004")               # 60 days overdue: 7 day window
    assert not ex.tool_record_promise_to_pay(
        3000, (TODAY + timedelta(days=8)).isoformat(), customer_confirmed=True)["success"]
    assert ex.tool_record_promise_to_pay(
        3000, (TODAY + timedelta(days=7)).isoformat(), customer_confirmed=True)["success"]


def test_callback_must_be_inside_calling_hours(config, store):
    ex = make(config, store)
    tomorrow = (config.calling.now().date() + timedelta(days=1)).isoformat()
    assert not ex.tool_schedule_callback(f"{tomorrow} 22:00")["success"]
    assert ex.tool_schedule_callback(f"{tomorrow} 11:30")["success"]
    assert store.get("B001")["status_text"].startswith("Callback on")


def test_dispute_dnc_and_escalations_save_status(config, store):
    ex = make(config, store)
    ex.tool_record_dispute("says paid on 3rd")
    assert store.get("B001")["status_text"] == "Dispute raised, under review"
    ex.tool_mark_do_not_call("asked")
    saved = store.get("B001")
    assert saved["do_not_call"] and saved["status_text"] == "Do not call" and ex.dnc_requested
    ex2 = make(config, store, "B004")
    ex2.tool_escalate_to_strategy_expert("keeps refusing")
    assert store.get("B004")["status_text"] == "Escalated to Customer Strategy expert"
    assert ex2.escalated_strategy


def test_a_promise_beats_a_vague_ending(config, store):
    ex = verified(config, store)
    ex.tool_record_promise_to_pay(8950, TODAY.isoformat(), customer_confirmed=True)
    outcome, text, _ = ex.final_status("no_resolution")
    assert outcome == "promise_to_pay" and text.startswith("PTP on")


def test_status_text_and_follow_up_for_other_outcomes():
    assert describe_status("refused") == "Refused to pay"
    assert describe_status("no_answer") == "No answer"
    assert follow_up_date("do_not_call", TODAY) is None
    assert follow_up_date("no_answer", TODAY) == "2026-11-28"


def test_by_default_there_is_no_security_question_consent_is_enough(config, store):
    assert config.calling.require_security_check is False
    ex = make(config, store)
    assert not ex.tool_get_loan_details()["success"]              # nothing before they agree to talk
    result = ex.tool_record_consent(True)
    assert ex.verified and "year of birth" in result["message"] and "Do NOT ask" in result["message"]
    assert ex.tool_get_loan_details()["overdue_amount"] == 8950


def test_declining_to_talk_never_unlocks_the_loan(config, store):
    ex = make(config, store)
    ex.tool_record_consent(False)
    assert not ex.verified and not ex.tool_get_loan_details()["success"]
