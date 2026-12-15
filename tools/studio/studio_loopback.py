"""Run the built Studio UI against an isolated local OIDC API and worker.

Use the installed Studio environment. Never use a deployment session here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import ipaddress
import json
import os
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from base64 import b64encode
from contextlib import ExitStack, contextmanager
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import httpx
import jwt
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.x509.oid import NameOID

STUDIO = Path(__file__).resolve().parents[2] / "studio"
WEB = STUDIO / "apps/web"
HOST = "127.0.0.1"


def certificate(root: Path):
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST)])
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(public)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=1))
        .not_valid_after(now + dt.timedelta(minutes=15))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(HOST))]),
            critical=False,
        )
        .sign(key, SHA256())
    )
    pem, private = root / "cert.pem", root / "private.pem"
    pem.write_bytes(cert.public_bytes(ser.Encoding.PEM))
    private.write_bytes(
        key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption())
    )
    spki = public.public_bytes(ser.Encoding.DER, ser.PublicFormat.SubjectPublicKeyInfo)
    return pem, private, b64encode(hashlib.sha256(spki).digest()).decode()


@contextmanager
def issuer():
    key = ec.generate_private_key(ec.SECP256R1())
    public = jwt.algorithms.ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwks = json.dumps(
        {"keys": [public | {"kid": "ci", "use": "sig", "alg": "ES256"}]}
    ).encode()

    class Keys(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/keys":
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(jwks)))
            self.end_headers()
            self.wfile.write(jwks)

    with HTTPServer((HOST, 0), Keys) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            origin = f"https://{HOST}:{server.server_port}"
            os.environ.update(
                STUDIO_OIDC_ISSUER=origin,
                STUDIO_OIDC_JWKS_URL=f"http://{HOST}:{server.server_port}/keys",
            )
            now = int(time.time())
            claims = {
                "iss": origin,
                "aud": "studio",
                "iat": now,
                "exp": now + 600,
                "sub": "local-check",
            }
            yield jwt.encode(claims, key, algorithm="ES256", headers={"kid": "ci"})
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def serve(app, listener, pem, private):
    config = uvicorn.Config(
        app,
        ssl_certfile=str(pem),
        ssl_keyfile=str(private),
        proxy_headers=False,
        log_level="warning",
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        for _ in range(300):
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("Studio failed to start")
            time.sleep(0.05)
        else:
            raise TimeoutError("Studio did not become ready")
        yield
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        if thread.is_alive():
            raise TimeoutError("Studio did not stop")


def worker_check(origin, pem, bearer, expected):
    from studio_worker.main import WorkerConfig, register

    deadline = time.monotonic() + 30

    def limit_retries(request):
        if request.url.path == "/v1/workers/register" and time.monotonic() > deadline:
            raise TimeoutError("Studio worker did not register")

    def require_registration(response):
        if (
            response.request.url.path == "/v1/workers/register"
            and response.status_code != 201
        ):
            raise RuntimeError(f"Worker registration returned {response.status_code}")

    with httpx.Client(
        base_url=origin,
        verify=ssl.create_default_context(cafile=str(pem)),
        trust_env=False,
        event_hooks={"request": [limit_retries], "response": [require_registration]},
    ) as client:
        client.get("/readyz").raise_for_status()
        client.post(
            "/v1/projects",
            headers={"Authorization": f"Bearer {bearer}"},
            json={"name": "Browser check", "slug": "browser-check"},
        ).raise_for_status()
        payload = (
            client.get("/v1/operations", headers={"Authorization": f"Bearer {bearer}"})
            .raise_for_status()
            .json()
        )
        ids = sorted(op["operation_id"] for op in payload["operations"])
        if (
            ids != sorted(op["operation_id"] for op in expected["operations"])
            or payload["contract_digest"] != expected["contract_digest"]
        ):
            raise RuntimeError(
                "Operation list or digest differs from the selected contract"
            )
        print(f"API operation identities passed ({len(ids)})", flush=True)
        claim = "/v1/workers/claim"
        if client.post(claim).status_code not in (401, 403):
            raise RuntimeError("Worker claim requires a worker token")
        token = register(client, WorkerConfig.from_env())
        result = client.post(claim, headers={"X-Worker-Token": token})
        result.raise_for_status()
        if result.json() != {"assignment": None}:
            raise RuntimeError("Expected an empty disposable queue")
        print("Worker registration, claim and anonymous rejection passed", flush=True)


def browser_check(root, pem, pin, origin, session):
    state = root / "state.json"
    cookie = {
        "name": "__Host-studio-ci",
        "value": session,
        "domain": HOST,
        "path": "/",
        "httpOnly": True,
        "secure": True,
        "sameSite": "Strict",
        "expires": -1,
    }
    state.write_text(json.dumps({"cookies": [cookie], "origins": []}))
    # Reuse the deployment tests. Only this local Chromium process trusts the ephemeral test key.
    config = root / "playwright.config.ts"
    config.write_text(
        f"import base from {json.dumps(str(WEB / 'playwright.oidc.config.ts'))};\n"
        f"export default {{ ...base, testDir: {json.dumps(str(WEB / 'oidc'))},"
        " use: { ...base.use, launchOptions: { args: ["
        f'"--ignore-certificate-errors-spki-list={pin}"'
        "] } } };\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("STUDIO_")}
    env.update(
        STUDIO_WEB_BASE_URL=origin,
        STUDIO_OIDC_STORAGE_STATE=str(state),
        NODE_EXTRA_CA_CERTS=str(pem),
    )
    # Playwright also exits successfully for a skipped test. Check every result.
    report = root / "browser.json"
    env["PLAYWRIGHT_JSON_OUTPUT_FILE"] = str(report)
    subprocess.run(
        [
            WEB / "node_modules/.bin/playwright",
            "test",
            "--reporter=line,json",
            "--config",
            config,
            "--output",
            root / "results",
        ],
        env=env,
        cwd=WEB,
        check=True,
        timeout=300,
    )
    results = json.loads(report.read_bytes())
    stats = results["stats"]
    if stats["expected"] < 4 or any(
        stats[key] for key in ("skipped", "unexpected", "flaky")
    ):
        raise RuntimeError("Incomplete browser session checks")
    projects = {project["name"] for project in results["config"]["projects"]}
    if projects != {"desktop", "mobile"}:
        raise RuntimeError("Both desktop and mobile sessions are required")


def run(root, contract, cli, postgres=None, worker_image=None):
    os.umask(0o077)
    os.chdir(root)
    for var in list(os.environ):
        if var.startswith("STUDIO_"):
            del os.environ[var]
    snapshot = contract or STUDIO / "cli-contract.snapshot.json"
    if cli:
        sys.path.insert(0, str(STUDIO.parent))
        from tools.qualification.operation_replay import capture

        capture(cli, root)
        snapshot = root / "contract.json"
    expected = json.loads(snapshot.read_bytes())
    pem, private, pin = certificate(root)
    with socket.socket() as listener, issuer() as bearer, ExitStack() as stack:
        listener.bind((HOST, 0))
        origin = f"https://{HOST}:{listener.getsockname()[1]}"
        os.environ.update(
            STUDIO_ENV="production" if contract else "local-check",
            STUDIO_REQUIRE_HTTPS="1",
            STUDIO_AUTH_MODE="oidc",
            STUDIO_OIDC_AUDIENCE="studio",
            STUDIO_WORKER_TOKEN=secrets.token_hex(32),
            STUDIO_PREVIEW_TOKEN=secrets.token_hex(32),
            STUDIO_CONTRACT_PATH=str(snapshot),
            STUDIO_WEB_ROOT=str(WEB / "dist"),
            STUDIO_DATA_ROOT=str(root / "data"),
            STUDIO_DATABASE_URL=f"sqlite:///{root / 'test.db'}",
            STUDIO_API_URL=origin,
            STUDIO_PREVIEW_URL=origin,
            STUDIO_MCP_ALLOWED_ORIGINS=origin,
            STUDIO_CORS_ORIGINS=origin,
            no_proxy=HOST,
            NO_PROXY=HOST,
        )
        if postgres:
            if str(STUDIO.parent) not in sys.path:
                sys.path.insert(0, str(STUDIO.parent))
            from tools.studio.studio_postgres import check_demo, services

            stack.enter_context(services(root, cli, postgres))
        from studio_api.main import app

        session = secrets.token_hex(32)

        async def gateway(scope, receive, send):
            if scope["type"] == "http":
                cookies = SimpleCookie(
                    dict(scope["headers"]).get(b"cookie", b"").decode("latin1")
                )
                value = cookies.get("__Host-studio-ci")
                if value and value.value == session:
                    scope["headers"].append(
                        (b"authorization", f"Bearer {bearer}".encode())
                    )
            await app(scope, receive, send)

        with serve(gateway, listener, pem, private):
            worker_check(origin, pem, bearer, expected)
            browser_check(root, pem, pin, origin, session)
            if postgres:
                check_demo(root, origin, pem, bearer, cli, worker_image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--cli-python",
        type=Path,
        help="Capture the host operation list from an installed CLI",
    )
    source.add_argument(
        "--contract",
        type=Path,
        help="Candidate snapshot with an adjacent runtime.lock.json",
    )
    parser.add_argument(
        "--postgres",
        choices=["local", "docker"],
        help="Use disposable PostgreSQL and run the installed CPU demo",
    )
    parser.add_argument(
        "--worker-image",
        help="Run the actual worker with this local CLI image ID on rootless Docker",
    )
    args = parser.parse_args()
    if args.postgres and not args.cli_python:
        parser.error("--postgres requires --cli-python")
    if args.worker_image is not None and (not args.worker_image or not args.postgres):
        parser.error("Supply a nonempty --worker-image with --postgres")
    with tempfile.TemporaryDirectory(prefix="studio-ci-") as scratch:
        run(
            Path(scratch),
            args.contract.resolve(strict=True) if args.contract else None,
            args.cli_python.absolute() if args.cli_python else None,
            args.postgres,
            args.worker_image,
        )
