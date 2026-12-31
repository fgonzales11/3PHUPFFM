"""HTTP service around the model:

    GET  /health
    GET  /scenario/<feeder>/<load>/<solar>
    POST /import                              the files of a network (importer.unpack)

It runs in a container that only the Worker can reach; `space` serves the page as well. A
feeder is one of the fixed list or an imported network, so no request can name a file."""
from __future__ import annotations

import json
import re
import secrets
import signal
import sys
import threading
import traceback
from collections import OrderedDict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from threephupffm.model import ThreePhaseUPFFM

from .branches import build_network, load_network
from .importer import MAX_BYTES, MAX_TERMINALS, ImportProblem, load
from .registry import CHECKPOINT, FEEDERS, MAX_LOAD, MAX_SOLAR, Entry
from .scenario import run
from .topology import build_topology

_NUMBER = re.compile(r"\d{1,2}\.\d\d")
_KEPT = 40           # networks held in memory
_PIECE = 1 << 18
_KEPT_IMPORTS = 8    # of visitors; the page sends its files again when a network is gone


class Service:
    """The model and the networks. One calculation at a time: they share the CPU."""

    def __init__(self):
        self.model, self.lock = ThreePhaseUPFFM.load(CHECKPOINT)[0], threading.Lock()
        self.listed = lru_cache(_KEPT)(lambda name: load_network(FEEDERS[name].path))
        self.imported, self.reading = OrderedDict(), threading.Lock()

    def get(self, path):
        parts = path.split("?")[0].split("/")[1:]
        if parts == ["health"]:
            return 200, {"status": "ok"}
        if len(parts) != 4 or parts[0] != "scenario":
            return 404, {"error": "Not found"}
        if not all(map(_NUMBER.fullmatch, parts[2:])):
            return 400, {"error": "Load and solar must be numbers with two decimals"}
        load_, solar = map(float, parts[2:])
        if load_ > MAX_LOAD or solar > MAX_SOLAR:
            return 400, {"error": "Load or solar is out of range"}
        return self.scenario(parts[1], load_, solar)

    def scenario(self, name, load_, solar):
        with self.lock:
            network = self.listed(name) if name in FEEDERS else self.imported.get(name)
            if network is None:
                return 404, {"error": "Unknown feeder"}
            if name in self.imported:
                self.imported.move_to_end(name)
            try:
                return 200, run(self.model, network, load_, solar)
            except Exception:
                traceback.print_exc()
                return 500, {"error": "The model failed"}

    def add(self, body):
        """Imports a network. Its name is a secret of the visitor who sent it."""
        try:
            with self.reading:
                tables, about = load(body)
            with self.lock:
                name = f"import-{secrets.token_urlsafe(16)}"
                network = build_network(tables, name)
                if network.feeder.n > MAX_TERMINALS:
                    raise ImportProblem(f"The network has {network.feeder.n:,} terminals; this page takes {MAX_TERMINALS:,}")
                entry = Entry(name, about["label"], "Imported", about["subset"], None, "Longitude" in tables["bus_geo"])
                topology = build_topology(entry, network)
                self.imported[name] = network
                while len(self.imported) > _KEPT_IMPORTS:
                    self.imported.popitem(last=False)
        except ImportProblem as problem:
            return 422, {"error": str(problem)}
        except Exception as error:
            traceback.print_exc()
            return 422, {"error": f"3PHUPFFM cannot load the network ({type(error).__name__})"}
        return 200, {"topology": topology, "subset": about["subset"], "notes": about["notes"]}


class Handler(BaseHTTPRequestHandler):
    """Answers in JSON. `server.service` is the Service."""
    protocol_version = "HTTP/1.1"
    timeout = 60                            # of a visitor who sends nothing

    def do_GET(self):
        self.send_json(*self.server.service.get(self.path))

    def do_POST(self):
        if self.path != "/import":
            return self.refuse(404, "Not found")
        body = self.read_body()
        if body is not None:
            self.send_json(*self.server.service.add(body))

    def read_body(self):
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal():
            return self.refuse(411, "The length of the files is missing")
        if int(length) > MAX_BYTES:
            return self.refuse(413, f"The files are too large; the limit is {MAX_BYTES // 10**6} MB")
        try:
            body = self.rfile.read(int(length))
        except OSError:
            body = b""
        if len(body) < int(length):
            self.close_connection = True
            return None
        return body

    def refuse(self, status, error):
        """Without reading the body, after which the connection cannot go on."""
        self.close_connection = True
        self.send_json(status, {"error": error})

    def send_json(self, status, content):
        self.send_body(status, "application/json", json.dumps(content, allow_nan=False, separators=(",", ":")).encode())

    def send_body(self, status, kind, body, headers=()):
        try:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers:
                self.send_header(name, value)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                for start in range(0, len(body), _PIECE):       # `timeout` holds for each piece, not for a whole film
                    self.wfile.write(body[start:start + _PIECE])
        except (ConnectionError, TimeoutError):         # the visitor has moved on
            self.close_connection = True

    def log_message(self, *_):
        pass


def make_server(port, host="127.0.0.1", handler=Handler):
    """The model is loaded before the port opens, so an answer from /health means ready."""
    service = Service()
    server = ThreadingHTTPServer((host, port), handler)
    server.service = service
    return server


def serve(server):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    server.serve_forever()


if __name__ == "__main__":
    serve(make_server(8080, "0.0.0.0"))
