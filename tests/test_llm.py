from collector.llm import LocalLLM, _TextFilter, parse_text_tool_calls
from collector.config import LLMConfig


def feed(f, parts):
    return "".join(f.push(p) for p in parts)


def test_tool_call_is_withheld_from_speech_and_parsed():
    f = _TextFilter(["record_consent"])
    spoken = feed(f, ["Thank you. ", "<tool_c", "all>\n{\"name\": \"record_consent\", \"arguments\": {\"consented\": true}}\n</tool_call>"])
    assert spoken.strip() == "Thank you."
    assert parse_text_tool_calls(f.raw) == [{"function": {"name": "record_consent", "arguments": {"consented": True}}}]


def test_tool_name_written_as_plain_text_is_never_spoken():
    f = _TextFilter(["record_consent", "end_call"])
    assert feed(f, ["rec", "ord_con", "sent\n<tool_call>{}</tool_call>"]).strip() == ""


def test_ordinary_words_that_start_like_a_tool_name_still_come_through():
    f = _TextFilter(["end_call"])
    assert feed(f, ["end of the ", "day. Fine."]) == "end of the day. Fine."


def test_stage_directions_in_brackets_are_dropped():
    f = _TextFilter()
    assert feed(f, ["Okay. (smiles) ", "Is this a good ", "time? (waits"]).replace("  ", " ").strip() == "Okay. Is this a good time?"


def test_think_blocks_are_dropped():
    assert feed(_TextFilter(), ["<think>hmm</think>Hello there."]) == "Hello there."


async def test_health_reports_a_missing_model_file(tmp_path):
    llm = LocalLLM(LLMConfig(gguf_path=str(tmp_path / "nope.gguf")))
    health = await llm.health()
    assert not health["ok"] and "not found" in health["error"]
