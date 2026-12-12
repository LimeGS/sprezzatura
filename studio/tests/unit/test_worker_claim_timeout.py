"""Slow source-integrity checks must not orphan an accepted assignment."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from studio_worker import main as worker


def test_slow_claim_is_received_and_executed_once(monkeypatch):
    shutdown = threading.Event()
    monkeypatch.setattr(worker, "SHUTDOWN", shutdown)
    monkeypatch.setattr(worker, "register", lambda *args: "worker-token")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    executions = []
    claims = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path == "/v1/workers/claim":
                claims.append(self.path)
                time.sleep(0.15)  # Longer than the worker's ordinary HTTP timeout.
                if len(claims) >= 3:
                    shutdown.set()  # Bound the failing regression without hanging the test.
                result = {"assignment": {"attempt_id": "one-assignment"}}
            else:
                result = {"status": "COMPLETED"}
            raw = json.dumps(result).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def execute(client, config, assignment):
        executions.append(assignment["attempt_id"])
        shutdown.set()
        return {"exit_code": 0}

    monkeypatch.setattr(worker, "execute", execute)
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = worker.WorkerConfig(
        api_url=f"http://127.0.0.1:{server.server_port}",
        name="slow-claim",
        bootstrap_token="test",
        interval=0.001,
        heartbeat=1,
        claim_timeout=0.03,
    )
    agent = threading.Thread(target=worker.run_agent, args=(config,), daemon=True)
    try:
        agent.start()
        agent.join(4)
        assert not agent.is_alive()
        assert executions == ["one-assignment"]
        assert len(claims) == 1
    finally:
        shutdown.set()
        agent.join(1)
        server.shutdown()
        server.server_close()
        thread.join()
