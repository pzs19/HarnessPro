from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit


PORT = 8788
MESSAGE_PATHS = {"/v1/messages", "/v1/messages/count_tokens"}
REQUEST_HEADERS = ("anthropic-version", "anthropic-beta", "content-type", "content-encoding", "user-agent")
RESPONSE_HEADERS = ("content-type", "request-id", "retry-after")


def send_record(stream, record):
    stream.write(json.dumps(record).encode() + b"\n")
    stream.flush()


class MessagesHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if urlsplit(self.path).path not in MESSAGE_PATHS:
            self.send_error(404)
            return
        request_stream = sys.stdout.buffer
        response_stream = sys.stdin.buffer
        size = int(self.headers.get("Content-Length", "0"))
        headers = {name: self.headers[name] for name in REQUEST_HEADERS if name in self.headers}
        send_record(request_stream, {"path": self.path, "size": size, "headers": headers})
        request_stream.write(self.rfile.read(size))
        request_stream.flush()

        response = json.loads(response_stream.readline())
        self.send_response(response["status"])
        for name, value in response["headers"].items():
            self.send_header(name, value)
        self.send_header("Connection", "close")
        self.end_headers()
        connected = True
        while size_line := response_stream.readline():
            size = int(size_line)
            if size == 0:
                break
            chunk = response_stream.read(size)
            if connected:
                try:
                    self.wfile.write(chunk)
                except OSError:
                    connected = False

    def log_message(self, *_):
        pass


def relay_messages(process, endpoint, api_key, ready):
    import httpx

    incoming, outgoing = process.stdout, process.stdin
    if incoming.readline().strip() != b"ready":
        return
    ready.set()
    with httpx.Client(timeout=httpx.Timeout(1800, connect=20)) as client:
        while line := incoming.readline():
            request = json.loads(line)
            body = incoming.read(request["size"])
            headers = {**request["headers"], "x-api-key": api_key}
            started = False
            try:
                with client.stream("POST", endpoint + request["path"], content=body, headers=headers) as response:
                    send_record(outgoing, {
                        "status": response.status_code,
                        "headers": {name: response.headers[name] for name in RESPONSE_HEADERS if name in response.headers},
                    })
                    started = True
                    for chunk in response.iter_bytes():
                        outgoing.write(f"{len(chunk)}\n".encode() + chunk)
                        outgoing.flush()
            except httpx.HTTPError:
                if not started:
                    send_record(outgoing, {"status": 502, "headers": {}})
            except BrokenPipeError:
                return
            try:
                outgoing.write(b"0\n")
                outgoing.flush()
            except BrokenPipeError:
                return


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", PORT), MessagesHandler) as server:
        print("ready", flush=True)
        server.serve_forever()
