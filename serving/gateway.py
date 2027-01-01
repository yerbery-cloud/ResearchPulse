"""A bounded FIFO gateway for an OpenAI-compatible streaming backend."""

import argparse
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Condition
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class QueueFull(Exception):
    pass


class AdmissionQueue:
    def __init__(self, slots, capacity, timeout):
        if slots < 1 or capacity < 0 or timeout <= 0:
            raise ValueError("invalid admission limits")
        self.slots = slots
        self.capacity = capacity
        self.timeout = timeout
        self.active = 0
        self.waiting = deque()
        self.changed = Condition()

    @contextmanager
    def acquire(self):
        joined = time.perf_counter()
        ticket = object()
        with self.changed:
            if not self.waiting and self.active < self.slots:
                self.active += 1
            else:
                if len(self.waiting) >= self.capacity:
                    raise QueueFull
                self.waiting.append(ticket)
                available = self.changed.wait_for(
                    lambda: self.waiting[0] is ticket and self.active < self.slots,
                    timeout=self.timeout,
                )
                if not available:
                    self.waiting.remove(ticket)
                    self.changed.notify_all()
                    raise TimeoutError
                self.waiting.popleft()
                self.active += 1
                self.changed.notify_all()
        try:
            yield (time.perf_counter() - joined) * 1000
        finally:
            with self.changed:
                self.active -= 1
                self.changed.notify_all()


class Gateway(ThreadingHTTPServer):
    def __init__(self, address, backend, admission, upstream_timeout):
        super().__init__(address, Handler)
        self.backend = backend.rstrip("/")
        self.admission = admission
        self.upstream_timeout = upstream_timeout


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path not in {"/health", "/v1/models"}:
            self.reply(404, {"error": "unknown route"})
            return
        try:
            with urlopen(self.server.backend + self.path, timeout=5) as upstream:
                self.reply(upstream.status, json.load(upstream))
        except (OSError, ValueError):
            self.reply(503, {"error": "backend unavailable"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.reply(404, {"error": "unknown route"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024 * 1024:
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                raise ValueError
        except (ValueError, TimeoutError):
            self.reply(400, {"error": "expected a JSON chat request of at most 1 MiB"})
            return
        self.traffic_class = self.headers.get("X-Traffic-Class", "interactive")
        if self.traffic_class not in {"interactive", "background"}:
            self.reply(400, {"error": "unknown traffic class"})
            return
        try:
            with self.server.admission.acquire() as queue_ms:
                self.proxy(payload, queue_ms)
        except QueueFull:
            self.reply(429, {"error": "admission queue full"})
        except TimeoutError:
            self.reply(503, {"error": "admission queue timeout"})

    def proxy(self, payload, queue_ms):
        request = Request(
            self.server.backend + self.path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urlopen(request, timeout=self.server.upstream_timeout)
        except HTTPError as error:
            with error:
                self.reply(error.code, {"error": "backend rejected request"})
            return
        except OSError:
            self.reply(502, {"error": "backend unavailable"})
            return
        with upstream:
            self.send_response(upstream.status)
            self.send_header("Content-Type", upstream.headers.get("Content-Type", "application/json"))
            self.send_header("X-Queue-Ms", f"{queue_ms:.3f}")
            self.end_headers()
            try:
                for line in upstream:
                    self.wfile.write(line)
                    self.wfile.flush()
            except OSError:
                # Closing an interrupted SSE response lets the client detect a missing [DONE].
                self.close_connection = True

    def log_message(self, fmt, *args):
        super().log_message("[%s] " + fmt, getattr(self, "traffic_class", "-"), *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="http://127.0.0.1:8081")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--queue-capacity", type=int, default=64)
    parser.add_argument("--queue-timeout", type=float, default=120)
    parser.add_argument("--upstream-timeout", type=float, default=120)
    args = parser.parse_args()
    try:
        admission = AdmissionQueue(args.slots, args.queue_capacity, args.queue_timeout)
    except ValueError as error:
        parser.error(str(error))
    with Gateway(("127.0.0.1", args.port), args.backend, admission, args.upstream_timeout) as gateway:
        print(f"Gateway listening on {gateway.server_address}", flush=True)
        try:
            gateway.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
