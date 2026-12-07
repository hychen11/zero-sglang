"""``python -m zsgl`` entry point. The HTTP server arrives in Stage 3."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    del argv
    print("zsgl: the server is not implemented yet (see ROADMAP.md, Stage 3).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
