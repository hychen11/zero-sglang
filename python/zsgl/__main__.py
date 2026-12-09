"""``python -m zsgl [--model-path ...] [--engine naive|scheduler] ...``: start the HTTP server."""

from __future__ import annotations

import logging


def main(argv: list[str] | None = None) -> int:
    from zsgl.entrypoints.http_server import launch_server
    from zsgl.server_args import prepare_server_args

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    launch_server(prepare_server_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
