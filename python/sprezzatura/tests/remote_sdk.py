"""Run explicitly with WF_CURL=ON, SPREZZATURA_LIBRARY and SPREZZATURA_CLI."""

import base64
import json
import os
import signal
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from sprezzatura import commands, workflow


class RemoteSdk(unittest.TestCase):
    def test_studio(self):
        requests = []
        replies = []
        connections = []
        waiting = threading.Event()

        class Server(HTTPServer):
            def verify_request(self, request, client_address):
                connections.append(client_address)
                return True

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers, body))
                if body["params"].get("name") == "slow-operation":
                    waiting.set()
                    self.connection.settimeout(5)
                    try:
                        self.connection.recv(1)
                    except (TimeoutError, ConnectionResetError):
                        pass
                    return
                code, reply = replies.pop(0)
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Location", "/unexpected")
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

        server = Server(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "SPREZZATURA_STUDIO_URL": origin,
                    "SPREZZATURA_STUDIO_TOKEN": "sample",
                    "SPREZZATURA_STUDIO_USER": "",
                },
            )
        )

        def respond(result):
            replies.append((200, {"jsonrpc": "2.0", "id": 1, "result": result}))

        tools = {"tools": [{"name": "append_chunk", "inputSchema": {}}]}
        respond(tools)
        refusal = commands.remote_list(check=False)
        self.assertEqual(refusal.code, 1)
        self.assertIn("HTTPS", refusal.error)
        self.assertNotIn("sample", refusal.error)
        self.assertEqual(connections, [])
        os.environ.update(SPREZZATURA_STUDIO_USER="reader", SPREZZATURA_STUDIO_TOKEN="")
        self.assertEqual(commands.remote_list().data, tools)
        path, headers, body = requests.pop()
        self.assertEqual(path, "/mcp")
        self.assertEqual(body["method"], "tools/list")
        self.assertEqual(headers["X-Studio-User"], "reader")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(headers["MCP-Protocol-Version"], "2025-11-25")

        args = {
            "path": {"project_id": "p", "upload_id": "u"},
            "headers": {"X-Upload-Offset": 0},
            "body_base64": "AAAA" * 50000,
        }
        result = {"status": 409, "headers": {}, "body": {"error": "offset"}}
        respond({"isError": True, "structuredContent": result})
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "arguments.json"
            file.write_text(json.dumps(args))
            cli = subprocess.run(
                [
                    os.environ["SPREZZATURA_CLI"],
                    "remote",
                    "call",
                    "--tool",
                    "append_chunk",
                    "--file",
                    str(file),
                    "--correlation",
                    "cid",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(cli.returncode, 1, cli.stderr)
        self.assertEqual(json.loads(cli.stdout), result)
        self.assertNotIn("sample", cli.stderr)
        _, headers, body = requests.pop()
        self.assertEqual(headers["X-Correlation-ID"], "cid")
        self.assertEqual(body["method"], "tools/call")
        self.assertEqual(body["params"], {"name": "append_chunk", "arguments": args})

        result = {
            "status": 206,
            "headers": {"content-range": "bytes 0-0/2"},
            "body_base64": "AA==",
        }
        respond({"isError": False, "structuredContent": result})
        args = {"headers": {"Range": "bytes=0-0", "If-Range": "etag"}}
        self.assertEqual(
            commands.remote_call(tool="run_output_file", arguments=args).data, result
        )
        _, headers, body = requests.pop()
        self.assertEqual(headers["X-Studio-User"], "reader")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(body["params"]["arguments"], args)
        missing = {"status": 206, "headers": result["headers"], "body": None}
        respond({"isError": False, "structuredContent": missing})
        rejected = commands.remote_call(
            tool="run_output_file", arguments=args, check=False
        )
        self.assertEqual(rejected.code, 1)
        self.assertIn("body_base64", rejected.error)
        self.assertEqual(rejected.output, "")
        requests.pop()
        for encoded in ("", "AAA="):
            content = {**result, "body_base64": encoded}
            respond({"isError": False, "structuredContent": content})
            rejected = commands.remote_call(
                tool="run_output_file", arguments=args, check=False
            )
            self.assertEqual(rejected.code, 1)
            self.assertIn("content-range", rejected.error)
            self.assertEqual(rejected.output, "")
            requests.pop()
        parts = b"--abc\r\nContent-Range: bytes 0-0/3\r\n\r\na\r\n--abc\r\nContent-Range: bytes 2-2/3\r\n\r\nc\r\n--abc--\r\n"
        for data in (parts, parts[:-1]):
            multi = {
                "status": 206,
                "headers": {
                    "content-type": "multipart/byteranges; boundary=abc",
                    "content-length": str(len(parts)),
                },
                "body_base64": base64.b64encode(data).decode(),
            }
            respond({"isError": False, "structuredContent": multi})
            reply = commands.remote_call(
                tool="run_output_file",
                arguments={"headers": {"Range": "bytes=0-0,2-2"}},
                check=False,
            )
            self.assertEqual(reply.code, int(data != parts))
            if data == parts:
                self.assertEqual(reply.data, multi)
            else:
                self.assertIn("content-range", reply.error)
            requests.pop()
        for status in (200, 206):
            for invalid in (
                None,
                1,
                [],
                {},
                "AA",
                "AA=A",
                "AAAA====",
                "AA\n=",
                "AB==",
                "AAB=",
                "_w==",
            ):
                with self.subTest(status=status, invalid=invalid):
                    content = {**result, "status": status, "body_base64": invalid}
                    respond({"isError": False, "structuredContent": content})
                    rejected = commands.remote_call(
                        tool="run_output_file", arguments=args, check=False
                    )
                    self.assertEqual(rejected.code, 1)
                    self.assertIn("body_base64", rejected.error)
                    self.assertEqual(rejected.output, "")
                    requests.pop()
        for code in (302, 401):
            replies.append((code, {"error": "denied"}))
            with self.assertRaises(workflow.WorkflowError) as error:
                commands.remote_list()
            self.assertEqual(error.exception.result.data["status"], code)
        self.assertEqual(len(requests), 2)
        for invalid in (
            "http://127.0.0.1.example",
            "http://127.0.0.1@other",
            "file:///tmp/x",
        ):
            with patch.dict(os.environ, SPREZZATURA_STUDIO_URL=invalid):
                self.assertFalse(commands.remote_list(check=False).ok)
        for header in ("Authorization", "x-STUDIO-user", "X-Correlation-Id"):
            with self.assertRaises(workflow.WorkflowError):
                commands.remote_call(
                    tool="get_project", arguments={"headers": {header: "x"}}
                )
        self.assertEqual(len(requests), 2)

        # Hold the response until the transfer closes. Cancel only after the POST arrives.
        before = len(connections)
        results = []
        worker = threading.Thread(
            target=lambda: results.append(
                commands.remote_call(tool="slow-operation", check=False)
            )
        )
        worker.start()
        self.assertTrue(waiting.wait(5))
        workflow.cancel()
        worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertEqual([(r.code, r.output) for r in results], [(130, "")])
        self.assertEqual(len(connections), before + 1)
        waiting.clear()
        with subprocess.Popen(
            [
                os.environ["SPREZZATURA_CLI"],
                "remote",
                "call",
                "--tool",
                "slow-operation",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as cli:
            try:
                self.assertTrue(waiting.wait(5))
                cli.send_signal(signal.SIGINT)
                output, _ = cli.communicate(timeout=4)
                self.assertEqual(cli.returncode, 130)
                self.assertEqual(output, b"")
            finally:
                if cli.poll() is None:
                    cli.kill()
        self.assertEqual(len(connections), before + 2)
        respond(tools)
        self.assertEqual(commands.remote_list().data, tools)


if __name__ == "__main__":
    unittest.main()
