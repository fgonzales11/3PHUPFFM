import json
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from viewer_helpers import MODEL, network, same

from service.scenario import run
from service.server import make_server

SMALL = "p3rhs1_1247--p3rdt1205"


@pytest.fixture(scope="module")
def base_url():
    server = make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def get(url):
    with urlopen(url, timeout=60) as response:
        assert response.headers["Content-Type"] == "application/json"
        return json.load(response)


def test_health(base_url):
    assert get(f"{base_url}/health") == {"status": "ok"}


def test_scenario_over_http(base_url):
    assert same(get(f"{base_url}/scenario/{SMALL}/1.30/0.20"), run(MODEL, network(SMALL), 1.3, 0.2))


@pytest.mark.parametrize("path, status", [
    ("/scenario/unknown/1.00/1.00", 404),
    ("/scenario/..%2F..%2F.env/1.00/1.00", 404),
    (f"/scenario/{SMALL}/nan/1.00", 400),
    (f"/scenario/{SMALL}/10.05/1.00", 400),
    (f"/scenario/{SMALL}/-0.05/1.00", 400),
    (f"/scenario/{SMALL}/1.00/2.05", 400),
    (f"/scenario/{SMALL}/1.00", 404),
    ("/other", 404),
])
def test_bad_requests(base_url, path, status):
    with pytest.raises(HTTPError) as error:
        urlopen(base_url + path, timeout=60)
    assert error.value.code == status
    assert "error" in json.load(error.value)


def test_concurrent_requests_agree(base_url):
    loads = [0.5, 1.0, 1.5, 2.0]
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda x: get(f"{base_url}/scenario/{SMALL}/{x:.2f}/1.00"), loads))
    assert [a["load"] for a in answers] == loads
    assert same(answers, [run(MODEL, network(SMALL), x, 1.0) for x in loads])


def test_failure_is_a_plain_500(base_url, monkeypatch):
    def fail(*_):
        raise RuntimeError("secret detail")

    monkeypatch.setattr("service.server.run", fail)
    with pytest.raises(HTTPError) as error:
        urlopen(f"{base_url}/scenario/{SMALL}/1.00/1.00", timeout=60)
    assert error.value.code == 500 and "secret" not in error.value.read().decode()
