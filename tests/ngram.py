"""Compare greedy output and decode speed with python3 tests/ngram.py MODEL_DIR."""
import json
import subprocess
import sys

command = ["build/bin/minlm", sys.argv[1], "--stdio", "--stats", "--temperature", "0", "--threads", "6"]
prompt = "Copy this line exactly, changing only 42 to 43:\n" + " ".join(map(str, range(60)))


def run(flags):
    with subprocess.Popen(command + flags, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        assert json.loads(proc.stdout.readline())["event"] == "ready"
        output = []
        for limit in (1, 2, 31, 64):
            request = dict(id=limit, method="generate", prompt=prompt, max_tokens=limit)
            print(json.dumps(request), file=proc.stdin, flush=True)
            for line in proc.stdout:
                event = json.loads(line)
                assert event["event"] != "error", event
                if event["event"] == "done":
                    output.append((event["completion_tokens"], event["finish_reason"]))
                    print(flags, limit, event["decode_tokens_per_second"])
                    break
                output.append(event)
            else:
                raise RuntimeError("Unexpected end of stream")
        proc.stdin.close()
        assert proc.wait() == 0
        return output


assert run([]) == run(["--ngram"]), "N-gram changed greedy output"
