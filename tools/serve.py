#!/usr/bin/env python3
"""Static dev server for web/ with the cross-origin isolation headers WASM threads need.

    python3 tools/serve.py              # http://localhost:8765/pixel-scene/simple.html
    python3 tools/serve.py --port 9000 --bind 0.0.0.0
    python3 tools/serve.py --parser ~/experiments/animal-rigs/motion     # + POST /api/parse (story text -> story IR)

Phones on the LAN: plain http on a LAN IP is not a secure context (no threads, no model cache);
use --cert/--key (e.g. a local CA cert), an https tunnel, or deploy to test on a phone.

--parser DIR (off by default, so the site still works from any static host) enables the story parser of an animal-rigs checkout:
one long-lived `node tools/parse_worker.mjs --motion DIR` process (spaCy under Pyodide, the same pinned stack animal-rigs' page and
scorer run, plus its verb classifier) started with the server and reused for every request. The endpoint is served by this same
server, so it listens on exactly the address and port given by --bind / --port.
    POST /api/parse  {"text": "..."}  (application/json, <= 4 KB)  -> 200 {"ir": {...}, "ms": n} | 4xx/5xx {"error": "..."}
    GET  /api/parse                                                   -> {"enabled", "ready", "error", "boot_ms", "versions"}
"""
import argparse
import functools
import http.server
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parse_worker.mjs")
MAX_BODY = 4096          # bytes of request body
MAX_TEXT = 4000          # characters of story text


class Parser:
    """One long-lived parse_worker.mjs; requests are serialised. A request that times out kills the worker (Pyodide cannot be
    interrupted mid-parse) and a fresh one boots in the background, so the next request works again."""

    def __init__(self, motion, node, classifier=True, boot_timeout=120.0, parse_timeout=15.0):
        self.cmd = [node, WORKER, "--motion", motion] + ([] if classifier else ["--classifier", "0"])
        self.boot_timeout, self.parse_timeout = boot_timeout, parse_timeout
        self.lock = threading.Lock()          # one request at a time
        self.cv = threading.Condition()
        self.proc, self.ready, self.error, self.info, self.seq = None, False, None, {}, 0
        self.replies = {}
        self.start()

    def start(self):
        with self.cv:
            self.ready, self.error, self.replies = False, None, {}
            t0 = time.time()
            try:
                self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                             text=True, bufsize=1, cwd=os.path.dirname(WORKER))
            except OSError as e:
                self.error = f"cannot start the parser worker: {e}"
                return
            proc = self.proc
        threading.Thread(target=self._read, args=(proc, t0), daemon=True).start()
        threading.Thread(target=self._stderr, args=(proc,), daemon=True).start()

    def _stderr(self, proc):
        for line in proc.stderr:
            sys.stderr.write("[parser] " + line)

    def _read(self, proc, t0):
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            with self.cv:
                if proc is not self.proc:
                    return
                if msg.get("ready"):
                    self.ready, self.info = True, {"boot_ms": msg.get("ms"), "versions": msg.get("versions"), "classifier": msg.get("classifier")}
                    print(f"parser ready in {msg.get('ms')} ms: {msg.get('versions')}", flush=True)
                elif "fatal" in msg:
                    self.error = msg["fatal"]
                else:
                    self.replies[msg.get("id")] = msg
                self.cv.notify_all()
        with self.cv:   # stdout closed: the worker exited
            if proc is self.proc:
                self.ready = False
                if not self.error:
                    self.error = f"parser worker exited (code {proc.wait()})"
                self.cv.notify_all()

    def status(self):
        with self.cv:
            return {"enabled": True, "ready": self.ready, "error": self.error, **self.info}

    def _restart(self, why):
        sys.stderr.write(f"[parser] restarting: {why}\n")
        with self.cv:
            proc = self.proc
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
        self.start()

    def parse(self, text):
        """-> (http status, reply dict)"""
        if not self.lock.acquire(timeout=self.parse_timeout):
            return 503, {"error": "the parser is busy with another story; try again in a moment"}
        try:
            with self.cv:
                if self.error and not self.ready:
                    err = self.error
                else:
                    err = None
            if err:   # a dead worker gets one restart per request
                self._restart(err)
            deadline = time.time() + self.boot_timeout
            with self.cv:
                while not self.ready and not self.error and time.time() < deadline:
                    self.cv.wait(deadline - time.time())
                if not self.ready:
                    return 503, {"error": f"the parser is not ready: {self.error or 'still loading (spaCy boots in a few seconds)'}"}
                self.seq += 1
                rid = self.seq
                try:
                    self.proc.stdin.write(json.dumps({"id": rid, "text": text}) + "\n")
                    self.proc.stdin.flush()
                except (OSError, ValueError) as e:
                    self.error = f"parser worker pipe failed: {e}"
                    return 502, {"error": self.error}
                deadline = time.time() + self.parse_timeout
                while rid not in self.replies and self.ready and time.time() < deadline:
                    self.cv.wait(max(0.01, deadline - time.time()))
                msg = self.replies.pop(rid, None)
            if msg is None:
                self._restart(f"no reply within {self.parse_timeout:g} s")
                return 504, {"error": f"the parser did not answer within {self.parse_timeout:g} s (restarted it); try a shorter story"}
            if "error" in msg:
                return 422, {"error": "parser error: " + str(msg["error"])}
            return 200, {"ir": msg.get("ir"), "ms": msg.get("ms")}
        finally:
            self.lock.release()

    def close(self):
        with self.cv:
            proc = self.proc
            self.proc = None
        if proc and proc.poll() is None:
            proc.kill()


class Handler(http.server.SimpleHTTPRequestHandler):
    parser = None   # set by main() when --parser is given

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _is_api(self):
        return self.path.split("?", 1)[0].rstrip("/") == "/api/parse"

    def do_GET(self):
        if self._is_api():
            return self._json(200, self.parser.status()) if self.parser else self._json(404, {"enabled": False, "error": "story parser not enabled (start tools/serve.py with --parser <animal-rigs>/motion)"})
        return super().do_GET()

    def do_POST(self):
        if not self._is_api():
            return self._json(404, {"error": "not found"})
        if not self.parser:
            return self._json(404, {"enabled": False, "error": "story parser not enabled (start tools/serve.py with --parser <animal-rigs>/motion)"})
        # application/json only: a cross-site page cannot send that without a CORS preflight, which this server never grants
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self._json(415, {"error": "send application/json: {\"text\": \"...\"}"})
        try:
            n = int(self.headers.get("Content-Length") or -1)
        except ValueError:
            n = -1
        if n < 0:
            return self._json(411, {"error": "Content-Length required"})
        if n > MAX_BODY:
            self.close_connection = True
            return self._json(413, {"error": f"story too long: {n} bytes (limit {MAX_BODY} bytes, about {MAX_TEXT} characters)"})
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            text = req.get("text") if isinstance(req, dict) else None
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"error": "body is not valid JSON"})
        if not isinstance(text, str) or not text.strip():
            return self._json(400, {"error": "empty story: send {\"text\": \"A fox chases a rabbit.\"}"})
        if len(text) > MAX_TEXT:
            return self._json(413, {"error": f"story too long: {len(text)} characters (limit {MAX_TEXT})"})
        code, reply = self.parser.parse(text)
        self._json(code, reply)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--cert", help="PEM certificate: serve https (secure context on LAN IPs)")
    ap.add_argument("--key", help="PEM private key for --cert")
    ap.add_argument("--parser", metavar="MOTION_DIR", help="enable POST /api/parse with the story parser of an animal-rigs checkout (its motion/ directory)")
    ap.add_argument("--parser-node", default=shutil.which("node") or "node", help="node binary for the parser worker (default: node on PATH)")
    ap.add_argument("--parser-timeout", type=float, default=15.0, help="seconds per parse before the worker is restarted (default 15)")
    ap.add_argument("--no-verb-classifier", action="store_true", help="lexicon only: skip animal-rigs' verb classifier for unknown verbs")
    a = ap.parse_args()
    if a.parser:
        motion = os.path.abspath(os.path.expanduser(a.parser))
        if not os.path.isfile(os.path.join(motion, "py", "parse_story.py")):
            ap.error(f"--parser {a.parser}: no py/parse_story.py there (give the animal-rigs motion/ directory)")
        Handler.parser = Parser(motion, a.parser_node, classifier=not a.no_verb_classifier, parse_timeout=a.parser_timeout)
    handler = functools.partial(Handler, directory=os.path.normpath(ROOT))
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    try:
        with http.server.ThreadingHTTPServer((a.bind, a.port), handler) as srv:
            scheme = "http"
            if a.cert:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(a.cert, a.key)
                srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
                scheme = "https"
            print(f"serving {os.path.normpath(ROOT)} at {scheme}://{a.bind}:{a.port}/pixel-scene/simple.html" + (f"  (+ POST /api/parse, parser {a.parser})" if a.parser else ""), flush=True)
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if Handler.parser:
            Handler.parser.close()


if __name__ == "__main__":
    main()
