"""The worker keeps its authenticated connection and waits for slow claims."""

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


def test_worker_honours_tls_trust_roots_without_environment_proxies(monkeypatch, tmp_path):
    import ssl

    import pytest

    shutdown = threading.Event()
    shutdown.set()
    monkeypatch.setattr(worker, "SHUTDOWN", shutdown)
    monkeypatch.setattr(worker, "register", lambda *args: "worker-token")
    monkeypatch.setattr(worker, "reap_orphans", lambda: 0)
    monkeypatch.setenv("STUDIO_API_URL", "https://127.0.0.1:8043")
    monkeypatch.setenv("STUDIO_WORKER_NAME", "tls-test")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8044")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    trusted_roots = []
    client = worker.httpx.Client

    def direct_client(**kwargs):
        assert kwargs["trust_env"] is False
        context = kwargs["verify"]
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname
        trusted_roots.append(set(context.get_ca_certs(binary_form=True)))
        return client(**kwargs)

    monkeypatch.setattr(worker.httpx, "Client", direct_client)
    worker.run_agent()
    defaults = trusted_roots.pop()

    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    worker.run_agent()
    directory = trusted_roots.pop()
    assert directory == set(ssl.create_default_context(capath=tmp_path).get_ca_certs(binary_form=True))
    assert defaults - directory

    bundle = tmp_path / "private-ca.pem"
    bundle.write_text(ssl.DER_cert_to_PEM_cert(min(defaults - directory)))
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    worker.run_agent()
    assert trusted_roots.pop() == set(ssl.create_default_context(cafile=bundle).get_ca_certs(binary_form=True))

    bundle.write_text("invalid CA bundle")
    with pytest.raises(ssl.SSLError):
        worker.run_agent()
