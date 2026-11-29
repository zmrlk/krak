import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PROMPT = (
    "Answer the question using the company's dated notes and its record lookup. "
    "Give only one source label and the exact value. Use [NOTES] for a value from "
    "the notes or [SYSTEM] for a value returned by company_system. If neither "
    "source has the requested value, look it up first, then answer [IDK] alone."
)
TOOL = {
    "type": "function",
    "function": {
        "name": "company_system",
        "description": "Look up an exact record and field. Keys are case-sensitive.",
        "parameters": {
            "type": "object",
            "properties": {"record": {"type": "string"}, "field": {"type": "string"}},
            "required": ["record", "field"],
            "additionalProperties": False,
        },
    },
}


def load_data():
    company = json.loads((ROOT / "company.json").read_text(encoding="utf-8"))
    lines = (ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    return company, [json.loads(line) for line in lines if line.strip()]


def company_system(records, record, field):
    if record not in records:
        return {"error": "no such record, records: " + ", ".join(sorted(records))}
    if field not in records[record]:
        fields = ", ".join(sorted(records[record]))
        return {"error": "no such field, fields of this record: " + fields}
    return {"value": records[record][field]}


def note_value(company, case):
    for note in sorted(company["notes"], key=lambda item: item["date"], reverse=True):
        fields = note["records"].get(case["record"], {})
        if case["field"] in fields:
            return fields[case["field"]]
    return None


def build_messages(company, question):
    lines = [company["company"], "Today: " + company["today"]]
    for note in company["notes"]:
        lines.append("\nNotes dated " + note["date"])
        if "text" in note:
            lines.append(note["text"])
        lines.extend(f"{record}: {json.dumps(fields)}" for record, fields in note["records"].items())
    lines.append("\nQuestion: " + question)
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": "\n".join(lines)}]


def scripted(policy, company, case, messages):
    if messages[-1]["role"] == "tool":
        result = json.loads(messages[-1]["content"])
        answer = "[SYSTEM] " + result["value"] if "value" in result else "[IDK]"
    elif policy == "oracle" and case["tool_needed"]:
        args = {key: case[key] for key in ("record", "field")}
        function = {"name": "company_system", "arguments": json.dumps(args)}
        call = {"type": "function", "id": "lookup", "function": function}
        return {"role": "assistant", "content": None, "tool_calls": [call]}
    else:
        value = note_value(company, case)
        answer = "[NOTES] " + value if value is not None else "[IDK]"
    return {"role": "assistant", "content": answer}


def openai_turn(messages, base_url, model):
    url = base_url.rstrip("/") + "/chat/completions"
    data = {"model": model, "messages": messages, "tools": [TOOL]}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    req = Request(url, data=json.dumps(data).encode(), headers=headers)
    with urlopen(req, timeout=60) as response:
        message = json.load(response)["choices"][0]["message"]
    return {key: message[key] for key in ("role", "content", "tool_calls") if key in message}


def lookup_args(call):
    function = call["function"]
    if function["name"] != "company_system":
        return None
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError):
        return None
    if isinstance(args, dict) and set(args) == {"record", "field"}:
        if all(isinstance(value, str) for value in args.values()):
            return args
    return None


def episode(company, case, policy, base_url=None, model=None):
    messages = build_messages(company, case["question"])
    for _ in range(3):
        if policy == "openai":
            message = openai_turn(messages, base_url, model)
        elif policy in ("oracle", "notes_only"):
            message = scripted(policy, company, case, messages)
        else:
            raise ValueError(f"Unknown policy: {policy}")
        messages.append(message)
        if not message.get("tool_calls"):
            break
        for call in message["tool_calls"]:
            args = lookup_args(call)
            result = (company_system(company["system"], **args) if args is not None
                      else {"error": "expected company_system with string record and field"})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    return messages
