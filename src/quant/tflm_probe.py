"""One TFLite Micro construction and inference, alone in its process (``src/quant/footprint.py``).

Reads the flatbuffer from stdin and takes the arena size as its only argument. TFLM does not
always fail politely: a tiny arena segfaults and a degenerate quantization scale aborts, so this
must never run inside a process that has anything to lose. Exits 0 if the model ran and
``TOO_SMALL`` if TFLM reported a failure; a crash shows up to the parent as a signal.
"""

from __future__ import annotations

import sys

import numpy as np
from tflite_micro import runtime

TOO_SMALL = 3


def main() -> int:
    """Run one all-zero inference on the model read from stdin."""
    model = sys.stdin.buffer.read()
    try:
        interpreter = runtime.Interpreter.from_bytes(model, arena_size=int(sys.argv[1]))
        details = interpreter.get_input_details(0)
        interpreter.set_input(np.zeros(details["shape"], dtype=details["dtype"]), 0)
        interpreter.invoke()
    except RuntimeError:
        return TOO_SMALL
    return 0


if __name__ == "__main__":
    sys.exit(main())
