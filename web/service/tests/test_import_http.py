import json
import threading
from http.client import HTTPConnection

import pytest
from test_importer import SCRIPT, request

from service import server as service
from service.server import make_server


@pytest.fixture(scope="module")
def server():
    server = make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def send(server, method, path, body=None, headers=None):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    connection.request(method, path, body, headers or {})
    answer = connection.getresponse()
    return answer.status, json.loads(answer.read())


def test_import_and_solve(server):
    status, answer = send(server, "POST", "/import", request({"small.dss": SCRIPT.encode()}))
    assert status == 200 and answer["subset"] == "OpenDSS" and answer["notes"] == []
    t = answer["topology"]
    assert t["label"] == "small" and t["totals"]["loadKw"] == 1000 and not t["geographic"]
    status, result = send(server, "GET", f"/scenario/{t['name']}/1.30/1.00")
    assert status == 200 and result["converged"] and result["feeder"] == t["name"] and len(result["exactVm"]) == 6


def test_the_oldest_import_makes_room(server, monkeypatch):
    monkeypatch.setattr(service, "_KEPT_IMPORTS", 2)
    names = [send(server, "POST", "/import", request({"a.dss": SCRIPT.encode()}))[1]["topology"]["name"] for _ in range(2)]
    assert send(server, "GET", f"/scenario/{names[0]}/1.00/1.00")[0] == 200         # used again: now the younger one
    names += [send(server, "POST", "/import", request({"a.dss": SCRIPT.encode()}))[1]["topology"]["name"]]
    assert [send(server, "GET", f"/scenario/{n}/1.00/1.00")[0] for n in names] == [200, 404, 200]


def test_what_cannot_be_imported_says_why(server, monkeypatch):
    status, answer = send(server, "POST", "/import", request({"a.csv": b"1,2"}))
    assert status == 422 and "No network among the files" in answer["error"]
    status, answer = send(server, "POST", "/import", request({"a.pkl": b"1,2"}))
    assert status == 422 and answer["error"].startswith("a.pkl is a pickle file, which cannot be imported")
    monkeypatch.setattr(service, "MAX_BYTES", 10)
    assert send(server, "POST", "/import", b"x" * 11)[0] == 413
    assert send(server, "POST", "/elsewhere", b"x")[0] == 404
