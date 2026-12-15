"""OpenAI non-streaming response reconstruction, including tool-only completions."""


def completion_from_packets(packets):
    result = {"object": "chat.completion", "choices": []}
    choices = {}
    for packet in packets:
        for key in ("id", "model", "created", "usage"):
            if packet.get(key) is not None:
                result[key] = packet[key]
        for chunk in packet.get("choices", []):
            index = chunk.get("index", 0)
            choice = choices.setdefault(
                index,
                {
                    "index": index,
                    "message": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                },
            )
            delta = chunk.get("delta", {})
            for key in ("content", "reasoning_content", "reasoning"):
                if delta.get(key):
                    choice["message"][key] = choice["message"].get(key, "") + delta[key]
            for call in delta.get("tool_calls", []):
                calls = choice["message"].setdefault("tool_calls", [])
                i = call.get("index", 0)
                while len(calls) <= i:
                    calls.append(
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                if call.get("id"):
                    calls[i]["id"] = call["id"]
                for key in ("name", "arguments"):
                    calls[i]["function"][key] += call.get("function", {}).get(key, "")
            if chunk.get("finish_reason"):
                choice["finish_reason"] = chunk["finish_reason"]
    result["choices"] = [choices[k] for k in sorted(choices)]
    return result
