#!/usr/bin/env python3
"""Local relay that lets a remote job (a Kaggle kernel) use the DeepSeek API without ever receiving the key. Stdlib.

The key stays in this process (read from DEEPSEEK_API_KEY or DEEP_SEEK_API_KEY, e.g. `set -a; . ./.env` in a subshell);
the remote side gets a random one-time token instead. Only POST .../chat/completions for the allowed models is
forwarded; anything else, a wrong token, or a request past the caps is refused. Logs one line per request (status,
model, tokens, totals) and never headers or content. Expose it with a temporary tunnel, e.g.
`cloudflared tunnel --url http://127.0.0.1:PORT`, and stop both when the run ends.

    python tools/key_relay.py --port 8765 --token-file TOKEN_FILE [--models deepseek-v4-pro] [--max-requests 3000]
"""
import argparse
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://api.deepseek.com/v1/chat/completions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token-file", required=True, help="written with the one-time token (mode 600)")
    ap.add_argument("--models", default="deepseek-v4-pro")
    ap.add_argument("--max-requests", type=int, default=3000)
    ap.add_argument("--max-tokens-total", type=int, default=80_000_000, help="prompt + completion tokens, all requests")
    ap.add_argument("--log", default="-")
    a = ap.parse_args()
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DEEP_SEEK_API_KEY")
    if not key:
        sys.exit("no DEEPSEEK_API_KEY / DEEP_SEEK_API_KEY in the environment")
    token = secrets.token_urlsafe(32)
    fd = os.open(a.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    allowed = set(a.models.split(","))
    log = sys.stdout if a.log == "-" else open(a.log, "a", buffering=1)
    lock = threading.Lock()
    stats = {"requests": 0, "ok": 0, "refused": 0, "errors": 0, "prompt": 0, "completion": 0, "cached": 0}

    def note(msg):
        with lock:
            log.write(f"{time.strftime('%H:%M:%S')} {msg} | totals {json.dumps(stats)}\n")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # no default access log (it would include paths only, but keep it quiet)
            pass

        def refuse(self, code, why):
            with lock:
                stats["refused"] += 1
            body = json.dumps({"error": {"message": why}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            note(f"refused {code}: {why}")

        def do_GET(self):
            self.refuse(404, "only POST chat/completions")

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self.refuse(404, "only POST chat/completions")
            if not secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
                return self.refuse(401, "bad token")
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            try:
                req = json.loads(raw)
            except ValueError:
                return self.refuse(400, "bad json")
            model = str(req.get("model", ""))
            if model not in allowed:
                return self.refuse(403, f"model not allowed: {model[:40]}")
            with lock:
                over = stats["requests"] >= a.max_requests or stats["prompt"] + stats["completion"] >= a.max_tokens_total
                if not over:
                    stats["requests"] += 1
            if over:
                return self.refuse(429, "relay cap reached")
            up = urllib.request.Request(UPSTREAM, data=raw, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            try:
                resp = urllib.request.urlopen(up, timeout=900)
                code = resp.status
            except urllib.error.HTTPError as e:
                resp, code = e, e.code
            except Exception as e:  # noqa: BLE001 (network)
                with lock:
                    stats["errors"] += 1
                return self.refuse(502, f"upstream: {type(e).__name__}")
            if req.get("stream"):
                self.send_response(code)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream"))
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := resp.read(8192):
                    self.wfile.write(chunk)
                    self.wfile.flush()
                self.close_connection = True
                with lock:
                    stats["ok" if code == 200 else "errors"] += 1
                return note(f"{code} {model} stream")
            body = resp.read()
            usage = {}
            try:
                usage = json.loads(body).get("usage") or {}
            except ValueError:
                pass
            with lock:
                stats["ok" if code == 200 else "errors"] += 1
                stats["prompt"] += int(usage.get("prompt_tokens") or 0)
                stats["completion"] += int(usage.get("completion_tokens") or 0)
                stats["cached"] += int(usage.get("prompt_cache_hit_tokens") or 0)
            self.send_response(code)
            self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            note(f"{code} {model} in {usage.get('prompt_tokens')} out {usage.get('completion_tokens')}")

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    note(f"relay on 127.0.0.1:{a.port}, models {sorted(allowed)}, caps {a.max_requests} requests / "
         f"{a.max_tokens_total} tokens")
    srv.serve_forever()


if __name__ == "__main__":
    main()
