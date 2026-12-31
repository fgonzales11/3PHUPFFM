"""HTTP service around the model: GET /health and GET /scenario/<feeder>/<load>/<solar>.

It runs in a container that only the Worker can reach. The feeder must be one of the
fixed list, so no request can name a file."""
from __future__ import annotations

import json
import re
import signal
import sys
import threading
import traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from threephupffm.model import ThreePhaseUPFFM

from .branches import load_network
from .registry import CHECKPOINT, FEEDERS, MAX_LOAD, MAX_SOLAR
from .scenario import run

_NUMBER = re.compile(r"\d{1,2}\.\d\d")
_KEPT = 40           # networks held in memory


def make_server(port, host="127.0.0.1"):
    """The model is loaded before the port opens, so an answer from /health means ready."""
    model, lock = ThreePhaseUPFFM.load(CHECKPOINT)[0], threading.Lock()
    network = lru_cache(_KEPT)(lambda name: load_network(FEEDERS[name].path))

    def scenario(name, load, solar):
        with lock:
            return run(model, network(name), load, solar)

    def answer(path):
        parts = path.split("?")[0].split("/")[1:]
        if parts == ["health"]:
            return 200, {"status": "ok"}
        if len(parts) != 4 or parts[0] != "scenario" or parts[1] not in FEEDERS:
            return 404, {"error": "Not found"}
        if not all(map(_NUMBER.fullmatch, parts[2:])):
            return 400, {"error": "Load and solar must be numbers with two decimals"}
        load, solar = map(float, parts[2:])
        if load > MAX_LOAD or solar > MAX_SOLAR:
            return 400, {"error": "Load or solar is out of range"}
        try:
            return 200, scenario(parts[1], load, solar)
        except Exception:
            traceback.print_exc()
            return 500, {"error": "The model failed"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            status, content = answer(self.path)
            body = json.dumps(content, allow_nan=False, separators=(",", ":")).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:         # the visitor has moved on
                self.close_connection = True

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    make_server(8080, "0.0.0.0").serve_forever()
