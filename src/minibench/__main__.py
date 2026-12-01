"""Allow running MiniBench via ``python -m minibench``."""

from __future__ import annotations

from minibench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
