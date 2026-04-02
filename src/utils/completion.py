"""Normalize inference responses to an OpenAI-like completion shape for benchmarks and stress tests."""

from typing import Any, Dict


def completion_to_openai_shape(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Map llama.cpp /completion, OpenAI chat/completions, or similar JSON to a stable dict.

    Output always has ``choices[0]["text"]`` and ``usage`` with ``completion_tokens`` when inferable.
    """
    if not isinstance(raw, dict):
        raise TypeError("raw must be a dict")

    choices = raw.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            if first.get("text") is not None:
                out = dict(raw)
                if "usage" not in out or not isinstance(out.get("usage"), dict):
                    out["usage"] = _usage_from_raw(raw, str(first.get("text", "")))
                return out
            msg = first.get("message")
            if isinstance(msg, dict) and msg.get("content") is not None:
                text = str(msg["content"])
                usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
                completion = usage.get("completion_tokens")
                if completion is None:
                    completion = len(text.split())
                return {
                    **{k: v for k, v in raw.items() if k not in ("choices", "usage")},
                    "choices": [
                        {
                            "text": text,
                            "index": first.get("index", 0),
                            "finish_reason": first.get("finish_reason", "stop"),
                        }
                    ],
                    "usage": {
                        "completion_tokens": int(completion),
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "total_tokens": int(usage.get("total_tokens", completion)),
                    },
                }

    content = raw.get("content")
    if isinstance(content, str):
        timings = raw.get("timings") if isinstance(raw.get("timings"), dict) else {}
        tokens = raw.get("tokens_predicted")
        if tokens is None:
            tokens = timings.get("predicted_n")
        if tokens is None:
            tokens = len(content.split())
        n = int(tokens)
        return {
            "choices": [{"text": content, "index": 0, "finish_reason": "stop"}],
            "usage": {
                "completion_tokens": n,
                "prompt_tokens": 0,
                "total_tokens": n,
            },
        }

    return {
        "choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0},
    }


def _usage_from_raw(raw: Dict[str, Any], text: str) -> Dict[str, int]:
    usage = raw.get("usage")
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        return {
            "completion_tokens": int(usage["completion_tokens"]),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", usage["completion_tokens"])),
        }
    return {
        "completion_tokens": len(text.split()),
        "prompt_tokens": 0,
        "total_tokens": len(text.split()),
    }
