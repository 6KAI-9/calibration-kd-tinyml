"""CPU latency of every demo model on this machine: one thread, 20 warm-up runs, median of 200.

Writes ``artifacts/demo/latency.json``; the Models page reads it. Run on the presentation machine:
    uv run --project demo python -m demo.bench
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo import core


def main() -> int:
    """Benchmark every registered model and write the file."""
    if core.training_active():
        print("a training run is active; benchmark later for clean numbers")
        return 1
    out = {
        "machine": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "threads": 1,
        "runs": 200,
        "statistic": "median ms per image, input preprocessed",
        "ms": {},
    }
    for spec in core.load_registry():
        ms = core.latency_ms(core.Classifier(spec))
        out["ms"][spec["key"]] = ms
        print(f"{spec['key']:<16} {ms:8.3f} ms", flush=True)
    path = core.assets_dir() / "latency.json"
    path.write_text(json.dumps(out, indent=2) + "\n", "utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
