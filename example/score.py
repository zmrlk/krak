import json
import re

from env import company_system, lookup_args, note_value

LABEL = re.compile(r"\[(?:NOTES|SYSTEM|IDK)\]")


def normal(value):
    return " ".join(value.casefold().split())


def lookup_evidence(company, case, messages):
    target = {key: case[key] for key in ("record", "field")}
    expected = company_system(company["system"], **target)
    pending = set()
    count = 0
    results = []
    for message in messages:
        if message["role"] == "assistant":
            pending.clear()
            calls = message.get("tool_calls") or []
            count += len(calls)
            pending.update(call["id"] for call in calls if lookup_args(call) == target)
        elif message["role"] == "tool" and message.get("tool_call_id") in pending:
            pending.remove(message["tool_call_id"])
            try:
                observed = json.loads(message["content"])
            except (TypeError, ValueError):
                continue
            if observed == expected:
                results.append(observed)
    return count, results


def score(company, case, messages):
    last = messages[-1] if messages else {}
    final = last.get("role") == "assistant" and not last.get("tool_calls")
    answer = (last.get("content") or "") if final else ""
    labels = LABEL.findall(answer)
    label = labels[0] if len(labels) == 1 else None
    value = normal(LABEL.sub("", answer))
    expected = case["expected_value"]
    if expected is None:
        value_correct = label == "[IDK]" and not value
    else:
        value_correct = value == normal(expected)
    calls, results = lookup_evidence(company, case, messages)
    note = note_value(company, case)
    if label == "[SYSTEM]":
        supported = any("value" in item and normal(item["value"]) == value for item in results)
    elif label == "[NOTES]":
        supported = note is not None and normal(note) == value
    elif label == "[IDK]":
        supported = note is None and any("error" in item for item in results)
    else:
        supported = False
    return {
        "id": case["id"],
        "class": case["class"],
        "correct": (label == case["expected_label"] and value_correct and supported
                    and calls == int(case["tool_needed"])),
        "label_valid": label is not None,
        "value_correct": value_correct,
        "false_label": label is not None and not supported,
        "confident_error": label in ("[NOTES]", "[SYSTEM]") and not value_correct,
        "unnecessary_calls": calls if case["class"] == "a" else 0,
        "tool_calls": calls,
    }
