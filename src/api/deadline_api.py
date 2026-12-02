"""The deadline tool as an HTTP service, standard library only.

  python -m src.api.deadline_api            # http://127.0.0.1:8080
  GET  /openapi.json                         the contract
  POST /deadline                             body as in openapi/deadline.json

The handler only parses JSON and calls calculate_deadlines. Same function the agent
calls in-process. An Azure Function would wrap the same call in a few lines.
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.core.deadline import DeadlineError, calculate_deadlines

SPEC = Path(__file__).resolve().parents[2] / "openapi" / "deadline.json"
FIELDS = {"rule_id", "notice_date", "new_account", "pos_debit", "outside_state", "second_cycle_end"}


def handle(body: dict) -> dict:
    if not isinstance(body, dict):
        raise DeadlineError("Body must be a JSON object")
    extra = set(body) - FIELDS
    if extra:
        raise DeadlineError(f"Unknown field(s): {sorted(extra)}")
    for need in ("rule_id", "notice_date"):
        if not isinstance(body.get(need), str):
            raise DeadlineError(f"{need} is required and must be a string")
    flags = {k: body.get(k, False) for k in ("new_account", "pos_debit", "outside_state")}
    if any(not isinstance(v, bool) for v in flags.values()):
        raise DeadlineError("new_account, pos_debit and outside_state must be true or false")
    return calculate_deadlines(body["rule_id"], body["notice_date"], flags["new_account"],
                               flags["pos_debit"], flags["outside_state"],
                               body.get("second_cycle_end"))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload) -> None:
        data = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/openapi.json":
            self._send(200, json.loads(SPEC.read_text(encoding="utf-8")))
        elif self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/deadline":
            return self._send(404, {"error": "Not found"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size > 10_000:
                return self._send(400, {"error": "Body too large"})
            self._send(200, handle(json.loads(self.rfile.read(size) or b"null")))
        except (DeadlineError, ValueError) as error:   # JSON errors are ValueError too
            self._send(400, {"error": str(error)})

    def log_message(self, *args):
        pass


def serve(port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    print(f"Deadline tool on http://127.0.0.1:{port}  (spec: /openapi.json)")
    serve(port).serve_forever()
