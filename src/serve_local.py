"""Local CORS-enabled preview server to test the addon on Nuvio/Stremio over LAN."""

from __future__ import annotations

import argparse
import functools
import http.server
import socket
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


class CORSRequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self.end_headers()


def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve docs/ locally with CORS for Nuvio TV testing")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    handler = functools.partial(CORSRequestHandler, directory=str(DOCS_DIR))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), handler)
    ip = _lan_ip()
    print(f"Amma's Cinema preview server running!")
    print(f"  Dashboard:     http://localhost:{args.port}/")
    print(f"  Local Nuvio:   http://{ip}:{args.port}/manifest.json")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
