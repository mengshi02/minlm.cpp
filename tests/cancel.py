"""Run with python3 tests/cancel.py MODEL_DIR using a text model that streams a story."""
import json
import subprocess
import sys


def verify(batch):
    with subprocess.Popen(["build/bin/minlm", sys.argv[1], "--stdio", "--batch-size", str(batch),
                           "--context", "256", "--temperature", "0"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def send(id, method="generate", **fields):
            print(json.dumps(dict(id=id, method=method, **fields)), file=proc.stdin, flush=True)

        def read():
            return json.loads(proc.stdout.readline())

        assert read()["event"] == "ready"
        story = "Write a long story about cats"
        send(1, session_id="a", prompt=story, max_tokens=128, system_prompt="You are a writer.")
        assert read()["event"] == "delta"
        send("queued", session_id="a", prompt="unused")
        send("other", session_id="b", prompt=story, max_tokens=12)
        send("q", "cancel", target_id="queued")
        events = []
        waiting = {"q", "other"} if batch > 1 else {"q"}
        while waiting:
            event = read()
            events.append(event)
            assert event["id"] != 1 or event["event"] == "delta"
            waiting.discard(event["id"])
        send("stop", "cancel", target_id=1)
        send("again", "cancel", target_id=1)
        send("next", session_id="a", prompt=story, max_tokens=12)
        proc.stdin.close()
        events.extend(map(json.loads, proc.stdout))
        assert proc.wait() == 0
        for id in ("queued", 1):
            stream = [e for e in events if e["id"] == id]
            assert stream[-1]["event"] == "done" and stream[-1]["finish_reason"] == "cancelled"
            assert stream[-1]["completion_tokens"] >= (id == 1)
            assert all(e["event"] == "delta" for e in stream[:-1])
            if id == "queued":
                assert len(stream) == 1 and stream[-1]["prompt_tokens"] == stream[-1]["completion_tokens"] == 0
        done = {e["id"]: e for e in events if e["event"] == "done"}
        assert done["q"]["cancelled"]
        assert done["stop"]["cancelled"] and not done["again"]["cancelled"]
        assert done["other"]["finish_reason"] == done["next"]["finish_reason"] == "max_tokens"
        assert done["other"]["completion_tokens"] == done["next"]["completion_tokens"] == 12
        assert done["other"]["prompt_tokens"] == done["next"]["prompt_tokens"] < done[1]["prompt_tokens"]

        def answer(id):
            return "".join(e.get("text", "") for e in events if e["id"] == id)
        assert answer("other") == answer("next")
        print("Cancellation passed, batch size", batch)


for size in (1, 2):
    verify(size)
