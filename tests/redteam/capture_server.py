"""Fake cloud LLM that records every payload it receives.

It speaks the OpenAI-compatible chat API (what Groq exposes) and echoes the last
user message back, so the gateway's unmasking path is exercised too. The red-team
test points the gateway's LLM base URL at this server and then audits every
captured request body with pii_scan.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class CaptureServer:
    def __init__(self) -> None:
        self.payloads: list[str] = []
        captured = self.payloads

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                captured.append(body)
                try:
                    msgs = json.loads(body).get("messages", [])
                    echo = msgs[-1]["content"] if msgs else ""
                except (ValueError, KeyError, TypeError):
                    echo = ""
                reply = {
                    "id": "cap-1",
                    "object": "chat.completion",
                    "model": "capture",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": f"Noted: {echo}"},
                        }
                    ],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> CaptureServer:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
