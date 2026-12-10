"""CLI entry point: python -m quant_backtester.web"""

from __future__ import annotations

import argparse
import os

from .app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantBacktester Pro Web UI Server")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"), help="Bind host (default: 0.0.0.0 for LAN/Cloud/Mobile)")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "5000")), help="Bind port (default: 5000)")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    app = create_app()
    print(f"QuantBacktester Pro Web UI running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
