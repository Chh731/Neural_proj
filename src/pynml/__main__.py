"""Allow running the unified pipeline CLI via ``python -m pynml``."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
