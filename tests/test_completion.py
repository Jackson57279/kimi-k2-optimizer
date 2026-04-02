"""Tests for completion response normalization."""

import pytest

from src.utils.completion import completion_to_openai_shape


def test_llama_cpp_style_content() -> None:
    raw = {"content": "hello world", "timings": {"predicted_n": 3}}
    out = completion_to_openai_shape(raw)
    assert out["choices"][0]["text"] == "hello world"
    assert out["usage"]["completion_tokens"] == 3


def test_openai_chat_message_content() -> None:
    raw = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi there"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }
    out = completion_to_openai_shape(raw)
    assert out["choices"][0]["text"] == "hi there"
    assert out["usage"]["completion_tokens"] == 2


def test_openai_text_passthrough() -> None:
    raw = {
        "choices": [{"text": "x", "index": 0}],
        "usage": {"completion_tokens": 1},
    }
    out = completion_to_openai_shape(raw)
    assert out["choices"][0]["text"] == "x"
    assert out["usage"]["completion_tokens"] == 1


def test_non_dict_raises() -> None:
    with pytest.raises(TypeError):
        completion_to_openai_shape("bad")  # type: ignore[arg-type]
