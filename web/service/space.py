"""The whole site in one process, for a Hugging Face Space: the page and its files from an
archive, and the live model under /api, as the Worker offers it on Cloudflare.

    python -m service.space site.tar 7860

The archive is that of `npm run space`: every text file in it is compressed."""
from __future__ import annotations

import gzip
import hashlib
import json
import mimetypes
import re
import sys
import tarfile
import threading
from collections import OrderedDict
from typing import NamedTuple
from urllib.parse import parse_qs, urlsplit

from .registry import FEEDERS, MAX_LOAD, MAX_SOLAR
from .server import Handler, make_server, serve

STEP = 0.05
_WAITING = 4
_KEPT = 300          # answers held in memory, compressed
_RANGE = re.compile(r"bytes=([0-9]{0,15})-([0-9]{0,15})")
_EMBEDDERS = "https://huggingface.co https://*.hf.space"


class File(NamedTuple):
    kind: str
    body: bytes
    packed: bool
    tag: str


def read_site(path):
    """The files by address, and the rules of `_headers`."""
    files, rules = {}, []
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile():
                continue
            name, body = member.name.removeprefix("./"), archive.extractfile(member).read()
            packed = name.endswith(".gz")
            name = name.removesuffix(".gz")
            if name == "_headers":
                lines = (gzip.decompress(body) if packed else body).decode().splitlines()
                rules = _read_rules(lines)
                continue
            kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
            files[f"/{name}"] = File(kind, body, packed, f'"{hashlib.sha256(body).hexdigest()[:20]}"')
    files["/"] = files.pop("/index.html")
    return files, rules


def _read_rules(lines):
    """Pairs of the start of an address and its headers; None for a header that is taken away."""
    rules = []
    for line in lines:
        if line.startswith("/"):
            rules.append((line.strip().removesuffix("*"), []))
        elif line.startswith("  ! "):
            rules[-1][1].append((line[4:].strip(), None))
        elif line.startswith("  "):
            key, value = line.strip().split(": ", 1)
            # Hugging Face shows a Space inside its own page.
            value = value.replace("frame-ancestors 'none'", f"frame-ancestors {_EMBEDDERS}")
            rules[-1][1].append((key, value.replace("frame-ancestors 'self'", f"frame-ancestors 'self' {_EMBEDDERS}")))
    return rules


def _headers_of(rules, address):
    found = {}
    for start, headers in rules:
        for key, value in headers if address.startswith(start) else ():
            found.pop(key, None) if value is None else found.__setitem__(key, value)
    return list(found.items())


class Busy(Exception):
    pass


class Queue:
    """One job at a time, the latest first; beyond four waiting ones the oldest is turned
    away. A reader who moves a slider leaves old requests behind (src/worker/queue.ts)."""

    def __init__(self, limit=_WAITING):
        self.limit, self.waiting, self.running, self.change = limit, [], False, threading.Condition()

    def run(self, job):
        turn = object()
        with self.change:
            self.waiting.append(turn)
            if len(self.waiting) - (not self.running) > self.limit:
                self.waiting.pop(0)
                self.change.notify_all()
            self.change.wait_for(lambda: turn not in self.waiting or (not self.running and self.waiting[-1] is turn))
            if turn not in self.waiting:
                raise Busy
            self.waiting.remove(turn)
            self.running = True
        try:
            return job()
        finally:
            with self.change:
                self.running = False
                self.change.notify_all()


def _multiple(text, limit):
    """A whole number of steps from 0 to `limit`, or None."""
    try:
        value = float(text) if len(text) < 25 and set(text) <= set("0123456789.") else -1.0
    except ValueError:
        return None
    whole = round(value / STEP) * STEP
    return round(whole, 2) if 0 <= value <= limit and abs(value - whole) < 1e-9 else None


def _part(wanted, size):
    """The first and the last byte that a Range header asks for, or None for the whole file.
    The first comes after the last if the file has none of them."""
    match = _RANGE.fullmatch(wanted)
    first, last = match.groups() if match else ("", "")
    if not first:
        return (max(size - int(last), 0), size - 1) if last else None
    if last and int(last) < int(first):
        return None
    return int(first), min(int(last or size), size - 1)


class SpaceHandler(Handler):
    def do_GET(self):
        address = urlsplit(self.path)
        if address.path == "/api/scenario":
            return self.scenario({key: values[0] for key, values in parse_qs(address.query).items()})
        file = self.server.files.get(address.path)
        if file is None:
            return self.send_json(404, {"error": "Not found"})
        headers = [*_headers_of(self.server.headers, address.path), ("ETag", file.tag), ("Vary", "Accept-Encoding"), (
            "Cache-Control", "public, max-age=31536000, immutable" if address.path.startswith(("/assets/", "/living/assets/")) else "no-cache")]
        if self.headers.get("If-None-Match", "").removeprefix("W/") == file.tag:
            return self.send_body(304, file.kind, b"", headers)
        if not file.packed:                 # of a film, without which Safari plays nothing, and of the 3D map's tiles
            headers.append(("Accept-Ranges", "bytes"))
            current = self.command == "GET" and self.headers.get("If-Range", file.tag) == file.tag
            if current and (part := _part(self.headers.get("Range", ""), size := len(file.body))):
                first, last = part
                if first > last:
                    return self.send_body(416, file.kind, b"", [*headers, ("Content-Range", f"bytes */{size}")])
                return self.send_body(206, file.kind, memoryview(file.body)[first:last + 1],
                                      [*headers, ("Content-Range", f"bytes {first}-{last}/{size}")])
        self.send_packed(200, file.kind, file.body, headers, file.packed)

    do_HEAD = do_GET

    def do_POST(self):
        if self.path != "/api/import":
            return self.refuse(404, "Not found")
        body = self.read_body()
        if body is not None:
            self.send_json(*self.server.service.add(body))

    def scenario(self, query):
        name, load, solar = query.get("feeder", ""), _multiple(query.get("load", ""), MAX_LOAD), _multiple(query.get("solar", ""), MAX_SOLAR)
        if load is None or solar is None:
            return self.send_json(400, {"error": "Load or solar is out of range"})
        body = self.server.answers.get(key := (name, load, solar)) if name in FEEDERS else None
        if body is None:
            try:
                status, content = self.server.queue.run(lambda: self.server.service.scenario(name, load, solar))
            except Busy:
                status, content = 503, {"error": "The model is busy"}
            if status != 200:
                return self.send_json(status, content)
            body = gzip.compress(json.dumps(content, allow_nan=False, separators=(",", ":")).encode(), 5)
            if name in FEEDERS:
                self.server.answers[key] = body
                while len(self.server.answers) > _KEPT:
                    self.server.answers.popitem(last=False)
        self.send_packed(200, "application/json", body, [("Cache-Control", "no-cache")], True)

    def send_packed(self, status, kind, body, headers, packed):
        if packed and "gzip" in self.headers.get("Accept-Encoding", ""):
            headers = [*headers, ("Content-Encoding", "gzip")]
        elif packed:
            body = gzip.decompress(body)
        self.send_body(status, kind, body, headers)


def make_space(site, port, host="127.0.0.1"):
    files, headers = read_site(site)
    server = make_server(port, host, SpaceHandler)
    server.files, server.headers, server.queue, server.answers = files, headers, Queue(), OrderedDict()
    return server


if __name__ == "__main__":
    serve(make_space(sys.argv[1], int(sys.argv[2]), "0.0.0.0"))
