#!/usr/bin/env python3
"""Static dev server for web/ with the cross-origin isolation headers WASM threads need.

    python3 tools/serve.py              # http://localhost:8765/pixel-scene/simple.html
    python3 tools/serve.py --port 9000 --bind 0.0.0.0

Phones on the LAN: plain http on a LAN IP is not a secure context (no threads, no model cache);
use an https tunnel or deploy (GitHub Pages / surge) to test on a phone.
"""
import argparse
import functools
import http.server
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="127.0.0.1")
    a = ap.parse_args()
    handler = functools.partial(Handler, directory=os.path.normpath(ROOT))
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    with http.server.ThreadingHTTPServer((a.bind, a.port), handler) as srv:
        print(f"serving {os.path.normpath(ROOT)} at http://{a.bind}:{a.port}/pixel-scene/simple.html")
        srv.serve_forever()


if __name__ == "__main__":
    main()
