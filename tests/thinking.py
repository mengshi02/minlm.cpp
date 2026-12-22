"""Run with python3 tests/thinking.py QWEN_OR_MINICPM_MODEL_DIR."""
import json
import subprocess
import sys


def run(*flags):
    jobs = [{"id": i, "method": "generate", "prompt": "What is 7 times 8?", "max_tokens": 4,
             **({} if mode is None else {"enable_thinking": mode})}
            for i, mode in enumerate((None, True, False, "true", None))]
    output = subprocess.check_output(
        ["build/bin/minlm", sys.argv[1], "--stdio", "--batch-size", "2", "--temperature", "0", *flags],
        input="".join(json.dumps(j) + "\n" for j in jobs), text=True, timeout=180)
    events = [json.loads(line) for line in output.splitlines()]
    done = {e["id"]: e for e in events if e["event"] in ("done", "error")}
    assert done[3]["event"] == "error" and "enable_thinking" in done[3]["message"]
    def result(i):
        return done[i]["prompt_tokens"], "".join(e["text"] for e in events if e.get("id") == i and e["event"] == "delta")
    assert result(1)[0] < result(2)[0]
    assert result(0) == result(4) == result(1 if "--thinking" in flags else 2)
    return result(1), result(2)


default = run()
assert run("--thinking") == default
assert run("--no-thinking") == default
print("Thinking overrides passed. Prompt tokens on/off:", default[0][0], default[1][0])
