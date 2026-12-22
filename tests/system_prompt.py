"""Run with python3 tests/system_prompt.py QWEN_MODEL_DIR."""
import json
import subprocess
import sys

story = "Write a long story about cats"
system = "You are a writer."
requests = [
    {"system_prompt": system},
    {"system_prompt": "replacement"},
    {},
    {"method": "reset"},
    {},
    {"session_id": "b", "system_prompt": "word " * 256},
    {"session_id": "b"},
]
lines = [json.dumps(dict(id=i, method="generate", session_id="a", prompt=story, max_tokens=1) | fields)
         for i, fields in enumerate(requests)]
for context in (40, 128):
    output = subprocess.check_output(
        ["build/bin/minlm", sys.argv[1], "--stdio", "--temperature", "0", "--context", str(context)],
        input="\n".join(lines) + "\n", text=True, timeout=60)
    events = {e["id"]: e for e in map(json.loads, output.splitlines()) if "id" in e}
    assert events[1]["event"] == events[5]["event"] == "error"
    assert events[3]["event"] == "reset"
    assert events[0]["prompt_tokens"] > events[4]["prompt_tokens"] == events[6]["prompt_tokens"]
    assert (events[2]["prompt_tokens"] == events[0]["prompt_tokens"]) == (context == 40)
    for i in (0, 2, 4, 6):
        assert events[i]["completion_tokens"] == (0 if events[i]["finish_reason"] == "eos" else 1)
    print("System prompt and usage passed, context", context)
