import json

from collector.session import CallSession, pop_sentences

from conftest import FakeLLM, FakeSTT, FakeTTS, tc


def build(config, store, bid, user_lines, rounds, guided_opening=False):
    events, audio = [], []

    async def send_json(event):
        events.append(event)

    async def send_audio(pcm):
        audio.append(pcm)

    llm = FakeLLM(rounds)
    session = CallSession(
        config, store, store.get(bid), FakeSTT(user_lines), llm, FakeTTS(), send_json, send_audio,
        calls_path=str(store.state_path.parent / "calls.jsonl"),
        events_path=str(store.state_path.parent / "events.jsonl"),
        guided_opening=guided_opening,
    )
    return session, llm, events


async def start(session):
    await session.start()
    await session._turn_task          # let the scripted opening finish


def bot_lines(session):
    return [t["text"] for t in session.transcript if t["role"] == "bot"]


def verify_now(session):
    session.executor.consent = True
    session.executor.verified = True


def test_pop_sentences_keeps_the_unfinished_tail():
    done, tail = pop_sentences("Okay, I see. Can you pay today? And")
    assert done == ["Okay, I see.", "Can you pay today?"] and tail == "And"
    assert pop_sentences("Hello there.", final=True) == (["Hello there."], "")


async def test_opening_is_scripted_and_discloses(config, store):
    session, llm, _ = build(config, store, "B001", [], [])
    await start(session)
    first = bot_lines(session)[0]
    assert "Rohit" in first and "Diganta Finance" in first and "record" in first
    assert "EMI" not in first and "loan" not in first.lower()
    assert llm.calls == 0


async def test_full_call_gets_the_promise_accepted_and_saved(config, store):
    today = config.calling.now().date().isoformat()
    session, llm, events = build(
        config, store, "B001", ["Yes speaking", "1989", "Yes, I can pay today by UPI", "Yes that is right"],
        [
            ("", [tc("record_consent", consented=True)]),
            ("Thank you. Could you tell me your year of birth please?", []),
            ("", [tc("verify_identity", field="birth_year", value="1989")]),
            ("", [tc("get_loan_details")]),
            ("Your EMI of eight thousand nine hundred fifty rupees is overdue. Can you pay it today?", []),
        ],
    )
    await start(session)
    for _ in range(4):        # the offer is read back by the code, and saved on the yes
        await session._handle_utterance(b"audio")
    assert session.ended.is_set()
    record = session.final_record
    assert record["outcome"] == "promise_to_pay" and record["identity_verified"] and record["consent"]
    assert record["status_text"].startswith("PTP on") and "8,950" in record["status_text"]
    saved = store.get("B001")
    assert saved["status_text"] == record["status_text"] and saved["next_follow_up"]
    assert "record_promise_to_pay" in [e["name"] for e in events if e["type"] == "tool"]
    assert any(e["type"] == "call_ended" for e in events)
    assert json.loads((store.state_path.parent / "calls.jsonl").read_text(encoding="utf-8").splitlines()[-1])


async def test_loan_talk_before_verification_never_reaches_the_customer(config, store):
    session, llm, events = build(
        config, store, "B003", ["Hello?"],
        [("Your loan EMI is overdue, please pay now.", [])],
    )
    await start(session)
    await session._handle_utterance(b"audio")
    spoken = " ".join(bot_lines(session)[1:])
    assert "EMI" not in spoken and "overdue" not in spoken
    assert "good time to talk" in spoken and "birth" not in spoken      # no security question by default
    assert any(e["type"] == "guardrail" for e in events)
    said_to_model = " ".join(m["content"] for m in session.messages if m["role"] == "assistant")
    assert "overdue" not in said_to_model       # the blocked text is not even kept in the model's memory


async def test_threat_from_the_model_is_replaced(config, store):
    session, llm, events = build(
        config, store, "B003", ["I can't pay"],
        [("If you don't pay we will call the police.", [])],
    )
    verify_now(session)
    await start(session)
    await session._handle_utterance(b"audio")
    spoken = " ".join(bot_lines(session)[1:])
    assert "police" not in spoken and "colleague" in spoken


async def test_stop_calling_ends_the_call_without_asking_the_model(config, store):
    session, llm, events = build(config, store, "B001", ["Stop calling me!"], [])
    await start(session)
    await session._handle_utterance(b"audio")
    assert llm.calls == 0
    assert session.final_record["outcome"] == "do_not_call"
    saved = store.get("B001")
    assert saved["do_not_call"] and saved["status_text"] == "Do not call"
    assert "won't receive any more calls" in bot_lines(session)[-1] or "कॉल नहीं आएगी" in bot_lines(session)[-1]


async def test_agent_persuades_then_hands_over_to_the_strategy_expert(config, store):
    session, llm, events = build(
        config, store, "B001", ["I will never pay", "No, I will never pay this", "I said I will never pay"],
        [("I understand, that's tough. Would a smaller amount today help?", []),
         ("Okay, what about the end of the week instead?", [])],
    )
    verify_now(session)
    await start(session)
    for _ in range(3):
        if session.ended.is_set():
            break
        await session._handle_utterance(b"audio")
    assert llm.calls == 2                                   # two persuasion attempts, then the handover
    note_seen = llm.seen[0][-1]["content"]
    assert "refusal 1 of 3" in note_seen and "Do not hand over yet" in note_seen
    assert session.final_record["outcome"] == "escalated_strategy"
    assert session.final_record["status_text"] == "Escalated to Customer Strategy expert"
    last = bot_lines(session)[-1]
    assert "Customer Strategy expert" in last and "escalate" in last
    assert not any(w in last.lower() for w in ("police", "court", "legal"))
    assert store.get("B001")["escalation"]["team"] == "Customer Strategy expert"


async def test_long_conversation_without_commitment_escalates(config, store):
    session, llm, events = build(
        config, store, "B001", ["hmm let me think", "still thinking"],
        [("Take your time. Even a small amount today would help.", []),
         ("Of course. Could you manage something by Friday?", [])],
    )
    verify_now(session)
    await start(session)
    session._t0 -= 10_000                                   # pretend the call has been long
    await session._handle_utterance(b"audio")
    assert "gone on a long time" in llm.seen[0][-1]["content"]
    assert not session.ended.is_set()
    await session._handle_utterance(b"audio")
    assert session.final_record["outcome"] == "escalated_strategy"
    assert "Customer Strategy expert" in bot_lines(session)[-1]


async def test_hanging_up_after_a_promise_still_counts_as_a_promise(config, store):
    session, llm, _ = build(config, store, "B001", [], [])
    verify_now(session)
    await start(session)
    today = config.calling.now().date().isoformat()
    session.executor.tool_record_promise_to_pay(8950, today, customer_confirmed=True)
    record = await session.hangup("borrower_hung_up")
    assert record["outcome"] == "promise_to_pay" and record["status_text"].startswith("PTP on")


async def test_distress_alerts_a_human_and_pauses_collection(config, store):
    session, llm, events = build(
        config, store, "B001", ["I feel like I want to die"],
        [("I'm so sorry you're going through this. Please talk to someone you trust.", []),
         ("", [tc("end_call", outcome="escalated", summary="Distress, human alerted.")]),
         ("Take care of yourself. Goodbye.", [])],
    )
    verify_now(session)
    await start(session)
    await session._handle_utterance(b"audio")
    assert "STOP all talk about money" in llm.seen[0][-1]["content"]
    assert store.get("B001")["escalation"]["reason"].startswith("The customer may be in distress")


# -- the scripted opening: identity -> consent -> birth year, run by code ---------------------------------------


def english(store, bid="B001"):
    store.update(bid, language="en")


async def run_lines(session):
    await start(session)
    for _ in range(len(session.stt.texts)):
        if session.ended.is_set():
            break
        await session._handle_utterance(b"audio")


async def test_no_birth_year_or_age_is_ever_asked_by_default(config, store):
    english(store)
    session, llm, events = build(config, store, "B001", ["Yes speaking", "Yes, go ahead"],
                                 [("Your EMI is overdue.", [])], guided_opening=True)
    await run_lines(session)
    ex = session.executor
    assert ex.consent is True and ex.verified is True
    assert llm.calls == 0                                  # the first line about the loan is scripted, and asks
    assert bot_lines(session)[-1].endswith("Could you pay it today?")
    said = " ".join(bot_lines(session)).lower()
    assert "good time to talk" in said
    assert not any(w in said for w in ("birth", "age", "pincode", "security"))
    assert [e["name"] for e in events if e["type"] == "tool"] == ["record_consent", "get_loan_details"]  # no ID check


async def test_the_system_prompt_forbids_the_security_question_by_default(config, store):
    from collector.prompt import build_system_prompt

    prompt = build_system_prompt(config, store.get("B001"))
    assert "NO security question" in prompt and "verify_identity" not in prompt.split("CALL FLOW")[1].split("GETTING")[0]
    config.calling.require_security_check = True
    assert "year of birth as a quick security check" in build_system_prompt(config, store.get("B001"))


async def test_guided_opening_with_the_optional_security_check_asks_the_birth_year(config, store):
    english(store)
    config.calling.require_security_check = True
    session, llm, events = build(config, store, "B001", ["Yes speaking", "Yes, go ahead", "My birth year is 1989"],
                                 [("Your EMI is overdue.", [])], guided_opening=True)
    await run_lines(session)
    ex = session.executor
    assert ex.consent is True and ex.verified is True and llm.calls == 1
    assert "Do NOT ask for consent" in llm.seen[0][-1]["content"]
    said = bot_lines(session)
    assert "good time to talk" in said[1] and "year of birth" in said[2]
    assert [e["name"] for e in events if e["type"] == "tool"] == ["record_consent", "verify_identity"]


async def test_guided_opening_in_hindi_uses_correct_hindi_lines_and_never_loops(config, store):
    config.company.default_language = "hi"
    config.calling.require_security_check = True
    session, llm, events = build(config, store, "B001", ["हाँ जी बोलिए", "हाँ बोलिए", "1989"], [("ठीक है।", [])],
                                 guided_opening=True)
    await run_lines(session)
    said = bot_lines(session)
    assert "दो मिनट" in said[1] and "जन्म वर्ष" in said[2]
    assert len(set(said)) == len(said)                     # no line is ever repeated
    assert session.executor.verified


async def test_unclear_answers_are_asked_again_then_handed_to_the_model(config, store):
    english(store)
    session, llm, events = build(config, store, "B001", ["Yes speaking", "mmm uh what", "ahem hmm", "erm",
                                                       "hmm uh"],
                                 [("Let me explain why I am calling.", [])], guided_opening=True)
    await run_lines(session)
    said = bot_lines(session)
    assert "didn't catch" in said[2]                       # a few clear re-asks, not an endless loop
    assert llm.calls == 1 and session.executor.consent is None
    assert "not clear" in llm.seen[0][-1]["content"]


async def test_declining_to_talk_goes_to_the_model_with_a_callback_note(config, store):
    session, llm, events = build(config, store, "B001", ["Yes speaking", "No, I am busy right now"],
                                 [("That's fine, when should I call back?", [])], guided_opening=True)
    await run_lines(session)
    assert session.executor.consent is None
    assert "record_consent with consented false" in llm.seen[0][-1]["content"]


async def test_no_problem_counts_as_consent(config, store):
    session, llm, events = build(config, store, "B001", ["Yes speaking", "No problem, go on"], [], guided_opening=True)
    await run_lines(session)
    assert session.executor.consent is True


async def test_wrong_birth_year_is_refused_and_three_misses_end_the_call(config, store):
    english(store)
    config.calling.require_security_check = True
    session, llm, events = build(config, store, "B001", ["Yes", "Yes", "1990", "1991", "1992"], [], guided_opening=True)
    await run_lines(session)
    assert llm.calls == 0 and not session.executor.verified
    assert session.final_record["outcome"] == "identity_failed"
    assert "142000" not in " ".join(bot_lines(session)) and "EMI" not in " ".join(bot_lines(session))


async def test_a_pincode_works_instead_of_the_birth_year(config, store):
    config.calling.require_security_check = True
    session, llm, events = build(config, store, "B001", ["Yes", "Yes", "my pincode is 400053"], [("Thanks.", [])],
                                 guided_opening=True)
    await run_lines(session)
    assert session.executor.verified


async def test_wrong_person_gets_a_goodbye_without_any_loan_talk(config, store):
    session, llm, events = build(config, store, "B001", ["No, this is his wife. He is not here."],
                                 [("I'll try again later. Thank you.", [])], guided_opening=True)
    await run_lines(session)
    assert llm.calls == 0 and session.executor.outcome == "wrong_person" and session.ended.is_set()
