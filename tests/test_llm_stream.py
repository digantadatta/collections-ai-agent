import pytest

from collector.config import LLMConfig
from collector.llm import LocalLLM


class FakeLlama:
    def __init__(self, pieces, finish):
        self.pieces, self.finish = pieces, finish

    def create_completion(self, prompt, **kw):
        for i, piece in enumerate(self.pieces):
            last = i == len(self.pieces) - 1
            yield {"choices": [{"text": piece, "finish_reason": self.finish if last else None}]}


def make(pieces, finish="stop"):
    llm = LocalLLM(LLMConfig())
    llm.load = lambda: None
    llm._fit = lambda messages, tools: "prompt"
    llm._llama = FakeLlama(pieces, finish)
    return llm


async def collect(llm):
    return [item async for item in llm.stream_chat([{"role": "user", "content": "hi"}])]


async def test_a_reply_that_finishes_normally_is_spoken_in_full():
    out = await collect(make(["Hello there. ", "How are", " you"]))
    assert "".join(v for k, v in out if k == "text") == "Hello there. How are you"


async def test_a_reply_cut_off_mid_sentence_never_speaks_the_fragment():
    out = await collect(make(["Hello there. ", "We can arrange that. ", "And then the", " pay"], finish="length"))
    assert "".join(v for k, v in out if k == "text").strip() == "Hello there. We can arrange that."


async def test_a_rambling_reply_is_cut_after_two_whole_sentences():
    out = await collect(make(["One. Two. Three. Four. ", "Five."]))
    text = "".join(v for k, v in out if k == "text")
    assert text.strip() == "One. Two."           # people on the phone say one or two sentences


async def test_tool_calls_are_still_returned_and_never_spoken():
    out = await collect(make(['<tool_call>\n{"name": "get_loan_details", "arguments": {}}\n</tool_call>']))
    assert [k for k, _ in out] == ["tool_calls"]
    assert out[0][1][0]["function"]["name"] == "get_loan_details"
