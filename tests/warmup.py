"""Compare fresh-process latency with python3 tests/warmup.py MODEL_DIR."""
import json
import statistics
import subprocess
import sys
import time

request = b'{"id":1,"method":"generate","prompt":"Write a long story about cats","max_tokens":4}\n'
command = ["build/bin/minlm", sys.argv[1], "--stdio", "--threads", "4", "--temperature", "0", "--stats"]
samples = {False: [], True: []}
reference = None
for pair in range(8):
    for warm in (bool(pair % 2), not bool(pair % 2)):
        start = time.perf_counter()
        with subprocess.Popen(command + ([] if warm else ["--no-warmup"]), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            ready = proc.stdout.readline()
            loaded = time.perf_counter()
            assert ready and json.loads(ready)["event"] == "ready", proc.stderr.read()
            sent = time.perf_counter()
            proc.stdin.write(request)
            proc.stdin.flush()
            first = proc.stdout.readline()
            received = time.perf_counter()
            rest, stats = proc.communicate(timeout=60)
            assert proc.returncode == 0 and b"requests=1 " in stats, stats
            assert json.loads(first)["event"] == "delta", first
            if reference is None:
                reference = first + rest
            assert first + rest == reference, "Generation changed"
        times = [round(1000 * t, 2) for t in (loaded - start, received - sent, received - start)]
        samples[warm].append(times)
        print(pair, "warm" if warm else "cold", *times, flush=True)
print("Median ms: startup, first delta, total")
for warm, rows in samples.items():
    print("warm" if warm else "cold", *map(statistics.median, zip(*rows)))
