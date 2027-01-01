import gzip
import io
import json
import tarfile
import threading
import time
from http.client import HTTPConnection

import pytest
from test_importer import SCRIPT, request
from viewer_helpers import MODEL, network, same

from service.scenario import run
from service.space import Busy, Queue, make_space

SMALL = "p3rhs1_1247--p3rdt1205"
FILES = {"index.html.gz": b"<h1>page</h1>", "assets/app-1.js.gz": b"let a", "assets/font.woff2": b"\0font",
         "assets/film.mp4": b"0123456789", "feeders/index.json.gz": b"{}",
         "living/index.html.gz": b"<p>city</p>", "living/tiles/sf.pmtiles": b"0123456789",
         "_headers.gz": b"/*\n  Content-Security-Policy: default-src 'self'; frame-ancestors 'none'\n  X-Content-Type-Options: nosniff\n\n"
                        b"/living/*\n  ! Content-Security-Policy\n  Content-Security-Policy: img-src *; frame-ancestors 'self'\n"}


@pytest.fixture(scope="module")
def space(tmp_path_factory):
    path = tmp_path_factory.mktemp("site") / "site.tar"
    with tarfile.open(path, "w") as archive:
        for name, body in FILES.items():
            body = gzip.compress(body) if name.endswith(".gz") else body
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    server = make_space(path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def send(space, method, path, body=None, **headers):
    connection = HTTPConnection("127.0.0.1", space.server_port, timeout=60)
    connection.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
    answer = connection.getresponse()
    return answer, answer.read()


def test_the_page_and_its_files(space):
    answer, body = send(space, "GET", "/?x=1")
    assert answer.status == 200 and body == b"<h1>page</h1>" and answer.headers["Content-Type"] == "text/html"
    assert "frame-ancestors https://huggingface.co" in answer.headers["Content-Security-Policy"]
    assert answer.headers["X-Content-Type-Options"] == "nosniff" and answer.headers["Cache-Control"] == "no-cache"
    answer, body = send(space, "GET", "/assets/app-1.js", Accept_Encoding="gzip, br")
    assert answer.headers["Content-Encoding"] == "gzip" and gzip.decompress(body) == b"let a"
    assert "immutable" in answer.headers["Cache-Control"] and "javascript" in answer.headers["Content-Type"]
    answer, body = send(space, "GET", "/assets/font.woff2", Accept_Encoding="gzip")
    assert body == b"\0font" and answer.headers["Content-Encoding"] is None
    tag = send(space, "GET", "/feeders/index.json")[0].headers["ETag"]
    assert send(space, "GET", "/feeders/index.json", If_None_Match=tag)[0].status == 304
    answer, body = send(space, "HEAD", "/")
    assert answer.status == 200 and body == b""


@pytest.mark.parametrize("wanted, sent, part", [
    ("bytes=0-", "0-9", b"0123456789"), ("bytes=2-4", "2-4", b"234"), ("bytes=7-99", "7-9", b"789"), ("bytes=-3", "7-9", b"789"),
    ("bytes=-99", "0-9", b"0123456789")])
def test_part_of_a_film(space, wanted, sent, part):
    answer, body = send(space, "GET", "/assets/film.mp4", Range=wanted)
    assert answer.status == 206 and body == part and answer.headers["Content-Range"] == f"bytes {sent}/10"
    assert answer.headers["Content-Type"] == "video/mp4" and answer.headers["Content-Length"] == str(len(part))


def test_when_a_film_is_sent_whole(space):
    answer, body = send(space, "GET", "/assets/film.mp4")
    assert answer.status == 200 and body == b"0123456789" and answer.headers["Accept-Ranges"] == "bytes"
    for wanted in ("bytes=4-2", "bytes=-", "bytes=1-2,4-5", "bytes=a-b", "lines=1-2"):
        assert send(space, "GET", "/assets/film.mp4", Range=wanted)[0].status == 200
    assert send(space, "GET", "/assets/film.mp4", Range="bytes=2-4", If_Range='"older"')[0].status == 200
    assert send(space, "GET", "/assets/film.mp4", Range="bytes=2-4", If_Range=answer.headers["ETag"])[0].status == 206
    for wanted in ("bytes=10-", "bytes=-0"):
        answer, body = send(space, "GET", "/assets/film.mp4", Range=wanted)
        assert answer.status == 416 and body == b"" and answer.headers["Content-Range"] == "bytes */10"
    answer, body = send(space, "GET", "/assets/app-1.js", Range="bytes=0-1", Accept_Encoding="gzip")
    assert answer.status == 200 and gzip.decompress(body) == b"let a" and answer.headers["Accept-Ranges"] is None


def test_the_3d_map_has_its_own_policy(space):
    answer, body = send(space, "GET", "/living/index.html?at=1,2")
    assert body == b"<p>city</p>" and answer.headers["X-Content-Type-Options"] == "nosniff"
    assert answer.headers.get_all("Content-Security-Policy") == [
        "img-src *; frame-ancestors 'self' https://huggingface.co https://*.hf.space"]


@pytest.mark.parametrize("asked, status, body, place", [
    ("bytes=2-4", 206, b"234", "bytes 2-4/10"), ("bytes=7-", 206, b"789", "bytes 7-9/10"), ("bytes=-2", 206, b"89", "bytes 8-9/10"),
    ("bytes=8-99", 206, b"89", "bytes 8-9/10"), ("bytes=10-", 416, b"", "bytes */10"), ("bytes=-0", 416, b"", "bytes */10"),
    ("bytes=4-2", 200, b"0123456789", None), ("bytes=-", 200, b"0123456789", None), ("lines=1-2", 200, b"0123456789", None)])
def test_parts_of_a_map_file(space, asked, status, body, place):
    answer, got = send(space, "GET", "/living/tiles/sf.pmtiles", Range=asked)
    assert (answer.status, got, answer.headers["Content-Range"]) == (status, body, place)
    assert answer.headers["Accept-Ranges"] == "bytes"


@pytest.mark.parametrize("path", ["/_headers", "/../server.py", "/%2e%2e/etc/passwd", "/feeders", "/health", f"/scenario/{SMALL}/1.00/1.00"])
def test_nothing_else_is_served(space, path):
    assert send(space, "GET", path)[0].status == 404


def test_scenario(space):
    for query in ("load=1.3&solar=0.2", "load=1.30&solar=0.20000000000000001"):
        answer, body = send(space, "GET", f"/api/scenario?feeder={SMALL}&{query}")
        assert answer.status == 200 and same(json.loads(body), run(MODEL, network(SMALL), 1.3, 0.2))
    assert len(space.answers) == 1


@pytest.mark.parametrize("query, status", [
    ("feeder=unknown&load=1&solar=1", 404), (f"feeder={SMALL}&load=11&solar=1", 400), (f"feeder={SMALL}&load=1", 400),
    (f"feeder={SMALL}&load=1.01&solar=1", 400), (f"feeder={SMALL}&load=nan&solar=1", 400), (f"feeder={SMALL}&load=1.2.3&solar=1", 400)])
def test_bad_scenarios(space, query, status):
    assert send(space, "GET", f"/api/scenario?{query}")[0].status == status


def test_import(space):
    answer, body = send(space, "POST", "/api/import", request({"small.dss": SCRIPT.encode()}))
    name = json.loads(body)["topology"]["name"]
    assert answer.status == 200
    assert send(space, "GET", f"/api/scenario?feeder={name}&load=1&solar=1")[0].status == 200
    assert not any(name in key for key in space.answers)


def test_the_latest_goes_first_and_the_oldest_gives_up():
    queue, order, release = Queue(limit=2), [], threading.Event()

    def job(name):
        try:
            queue.run(lambda: (order.append(name), name == "first" and release.wait(5)))
        except Busy:
            order.append(f"{name} refused")
    threads = []
    for name in ("first", "a", "b", "c"):
        threads.append(threading.Thread(target=job, args=(name,)))
        threads[-1].start()
        time.sleep(0.05)
    assert order == ["first", "a refused"]
    release.set()
    for thread in threads:
        thread.join(5)
    assert order == ["first", "a refused", "c", "b"]
