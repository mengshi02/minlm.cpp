"""Run with python3 tests/memory.py MODEL_DIR."""
import json
import re
import subprocess
import sys

cmd = ["build/bin/minlm", sys.argv[1], "--stdio", "--stats", "--temperature", "0",
       "--batch-size", "4", "--context", "256", "--batch-tokens", "64"]
request = '{"id":1,"method":"generate","prompt":"Write a long story about cats","max_tokens":4}\n'


def run(*options):
    result = subprocess.run(cmd + list(options), input=request, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    stats = dict((k, int(v)) for k, v in re.findall(r'(\w+)=(\d+)', result.stderr))
    assert stats["requests"] == 1 and json.loads(result.stdout.splitlines()[-1])["event"] == "done"
    print(options, result.stderr.strip(), flush=True)
    return result.stdout, stats


flag = "--memory-utilization"
for args in [("0",), ("-1",), ("nan",), ("1.1",), ("x",), (".8", "--kv-mib", "128"),
             (".8", "--no-warmup"), ("0.000001",)]:
    result = subprocess.run(cmd + [flag, *args], input="", capture_output=True, text=True, timeout=180)
    assert result.returncode and flag in result.stderr and "ready" not in result.stdout, result

baseline, normal = run()
assert normal["kv_pages"] == 16
for ratio in (0.15, 0.8):
    output, s = run(flag, str(ratio))
    assert "memory_available" not in s
    room = int(s["memory_total"] * ratio) - s["peak_rss"]
    assert s["kv_pages"] == (room - room // 20) // s["kv_page_bytes"]
    assert output == baseline
output, fixed = run("--kv-mib", "128")
assert fixed["kv_pages"] == (128 << 20) // s["kv_page_bytes"] and output == baseline
