"""Runs one 🧩 add-on job inside the add-on's own Python (started by addons.run, under macOS's sandbox).
Reads {"src", "entry", "inputs", "out_dir"} on stdin; writes JSON lines: progress, then result (or error)."""
import importlib.util
import json
import sys
import traceback


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


class Ctx:
    def __init__(self, out_dir):
        self.out_dir = out_dir

    def progress(self, value, msg=""):
        send({"type": "progress", "value": max(0.0, min(1.0, float(value))), "msg": str(msg)[:200]})

    def log(self, *a):
        print(*a, file=sys.stderr, flush=True)


def main():
    job = json.loads(sys.stdin.read())
    sys.path.insert(0, job["src"])
    try:
        spec = importlib.util.spec_from_file_location("protoart_addon", f"{job['src']}/{job['entry']}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        result = mod.run(job["inputs"], Ctx(job["out_dir"]))
        send({"type": "result", "result": result if isinstance(result, dict) else {}})
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        send({"type": "error", "msg": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
