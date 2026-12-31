"""Imported networks: `dss_reader` against the OpenDSS engine, and the way of the files to a result."""
import io
import json
import os
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat
from viewer_helpers import MODEL

from networks.converter import ConversionError
from networks.converter.tests.test_cim import cgmes
from networks.converter.tests.test_powerfactory import network as dgs_network
from service import dss_reader, importer
from service.branches import build_network
from service.importer import ImportProblem
from service.registry import FEEDERS, ROOT, Entry
from service.scenario import run
from service.topology import build_topology
from threephupffm.physics import cci_solve, settle

pytestmark = pytest.mark.filterwarnings("ignore")
HERE = Path(__file__).parent
FIXTURES = ROOT / "networks" / "converter" / "tests" / "fixtures"
REFERENCE = json.loads((HERE / "opendss_reference.json").read_text())
SCRIPT = """New Circuit.small basekv=12.47 bus1=s
New Line.a bus1=s bus2=a length=1 units=km
New Load.a bus1=a kv=12.47 kw=1000 kvar=300
"""


def request(files):
    head = json.dumps([{"name": name, "size": len(content)} for name, content in files.items()])
    return head.encode() + b"\n" + b"".join(files.values())


def zipped(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return stream.getvalue()


@pytest.mark.parametrize("name", REFERENCE)
def test_voltages_are_those_of_opendss(name):
    net = dss_reader.from_dss(HERE / "circuits" / f"{name}.dss")
    f = build_network(importer.complete(net), name).feeder
    v = settle(f, f.baseline_powers, f.baseline_source).voltage
    ours = {f"{bus}.{phase}".lower(): v[t] * net["bus"].vn_kv.loc[(index, phase)] * 1000 / 3**0.5 for bus, index, phase, t in zip(
        f.buses["bus_name"], f.buses["bus_index"], f.buses["bus_phase"], f.buses["bus_terminal"]) if t >= 0 and phase > 0}
    theirs = {node: complex(*volts) for node, volts in REFERENCE[name].items()}
    assert not [node for node in ours.keys() - theirs.keys() if ":" not in node]
    largest = {}
    for node, volts in theirs.items():
        bus = node.rsplit(".", 1)[0]
        largest[bus] = max(largest.get(bus, 0), abs(volts))
    for node in theirs.keys() - ours.keys():
        assert abs(theirs[node]) < 1, node
    for node in theirs.keys() & ours.keys():
        assert abs(ours[node] - theirs[node]) < 2e-4 * largest[node.rsplit(".", 1)[0]], node


def sources():
    case = {"version": "2", "baseMVA": 100.0,
            "bus": np.array([[1, 3, 0, 0, 0, 0, 1, 1, 0, 110, 1, 1.1, .9], [2, 1, 20, 5, 0, 0, 1, 1, 0, 110, 1, 1.1, .9]]),
            "gen": np.array([[1, 20, 0, 50, -50, 1, 100, 1, 100, 0]]),
            "branch": np.array([[1, 2, .01, .05, .01, 0, 0, 0, 0, 0, 1, -360, 360]])}
    mat = io.BytesIO()
    savemat(mat, {"mpc": case})
    cim = (FIXTURES / "cim" / "ieee13_2021.xml").read_bytes()
    return {".xml": cim, ".rdf": cim, ".m": (FIXTURES / "matpower" / "powercad_v1.m").read_bytes(), ".mat": mat.getvalue(),
            ".raw": (FIXTURES / "psse" / "case30.raw").read_bytes(), ".dgs": dgs_network().encode(),
            ".dss": SCRIPT.encode(), ".pkl": (ROOT / "networks" / "getting_started_controls.pkl").read_bytes(),
            ".pickle": FEEDERS["p3rhs1_1247--p3rdt1205"].path.read_bytes()}


@pytest.mark.parametrize("suffix", importer.SUFFIXES)
def test_every_type_becomes_a_result(suffix):
    tables, about = importer.load(request({f"my net{suffix}": sources()[suffix]}))
    assert about["label"] == "my net" and about["subset"] == importer.FORMATS[suffix]
    network = build_network(tables, "import-x")
    entry = Entry("import-x", about["label"], "Imported", about["subset"], None, "Longitude" in tables["bus_geo"])
    assert entry.geographic == (suffix == ".pickle")
    t, r = build_topology(entry, network), run(MODEL, network, 1.0, 1.0)
    json.dumps([t, r], allow_nan=False)
    assert r["converged"] and t["totals"]["loads"] > 0 and len(r["flows"]["exact"]["amps"]) > 0
    assert len({(b["x"], b["y"]) for b in t["buses"]}) > 1


def cim_files(tmp_path):
    (tmp_path / "source").mkdir()
    cgmes(tmp_path / "source")
    return {path.name: path.read_bytes() for path in (tmp_path / "source").iterdir()}


@pytest.mark.parametrize("way", ["files", "archive", "archives"])
def test_the_files_of_a_cim_model_are_read_together(tmp_path, way):
    files = cim_files(tmp_path)
    if way == "archive":
        files = {"town.zip": zipped({f"inner/{name}": content for name, content in files.items()})}
    elif way == "archives":                                    # one for each file, as they are exchanged
        files = {name.replace(".xml", ".zip"): zipped({name: content}) for name, content in files.items()}
    tables, about = importer.load(request(files))
    assert about["subset"] == "CIM" and about["label"] == {"archive": "inner"}.get(way, "model")
    assert tables["asymmetric_load"].p_mw.sum() == pytest.approx(6)


def test_an_incomplete_cim_model_says_so(tmp_path):
    with pytest.raises(ImportProblem, match="^[^/]*several files"):
        importer.load(request({"model_EQ.xml": cim_files(tmp_path)["model_EQ.xml"]}))


def test_other_xml_files_do_not_hide_a_network(tmp_path):
    assert choose(tmp_path, {"net.dss": SCRIPT, "settings.xml": "<a/>"}) == "net.dss"


def test_a_bundled_network_survives_the_import():
    name = "p3rhs1_1247--p3rdt1205"
    tables, _ = importer.load(request({"a.pkl": FEEDERS[name].path.read_bytes()}))
    from viewer_helpers import feeder, topology
    f, g = build_network(tables, name).feeder, feeder(name)
    a, b = (cci_solve(x, x.base_voltage(x.baseline_source), x.baseline_powers)[0] for x in (f, g))
    assert np.allclose(a, b, atol=1e-9)
    ours = build_topology(FEEDERS[name]._replace(path=None), build_network(tables, name))
    assert [(x["x"], x["y"]) for x in ours["buses"]] == [(x["x"], x["y"]) for x in topology(name)["buses"]]
    assert [x["path"] for x in ours["lines"]] == [x["path"] for x in topology(name)["lines"]]


# ---- choosing the file ------------------------------------------------------------


def choose(folder, files):
    importer.unpack(request({name: content if isinstance(content, bytes) else content.encode() for name, content in files.items()}), folder)
    return importer.main_file(importer.collect(folder), folder).relative_to(folder).as_posix()


def test_main_script(tmp_path):
    assert choose(tmp_path, {"Run.dss": "Compile (Feeder.dss)\nSolve\n", "Feeder.dss": SCRIPT + "redirect loads.dss",
                             "loads.dss": "! nothing", "xy.csv": "a, 1, 2"}) == "Run.dss"


def test_master_goes_first_and_archives_stay_inside(tmp_path):
    archive = zipped({"a/Master.dss": SCRIPT, "a/Run.dss": "Redirect Master.dss", "b/other.dss": SCRIPT, "../../outside.dss": "!"})
    (tmp_path / "work").mkdir()
    assert choose(tmp_path / "work", {"model.zip": archive}) == "model (zip)/a/Master.dss"
    assert not (tmp_path / "outside.dss").exists() and not (tmp_path.parent / "outside.dss").exists()


@pytest.mark.parametrize("files, message", [
    ({"a.csv": ""}, "No network"),
    ({"b.m": "", "c.raw": ""}, "one network at a time"),
    ({"model.zip": zipped({"one.dss": SCRIPT, "two.dss": SCRIPT})}, "one.dss, two.dss"),
    ({"bad.zip": b"no archive"}, "cannot be unpacked"),
])
def test_what_cannot_be_chosen(tmp_path, files, message):
    with pytest.raises(ImportProblem, match=message):
        choose(tmp_path, files)


@pytest.mark.parametrize("body", [b"", b"[]\n", b"{}\n", b'[{"name": "a"}]\n', b'[{"name": "a.dss", "size": 5}]\nabc',
                                  b'[{"name": "a.dss", "size": -1}, {"name": "b.dss", "size": 4}]\nabc'])
def test_a_broken_request_is_refused(tmp_path, body):
    with pytest.raises(ImportProblem):
        importer.unpack(body, tmp_path)


def test_names_cannot_leave_the_folder(tmp_path):
    (tmp_path / "work").mkdir()
    importer.unpack(request({"../up.dss": b"1", "C:\\x\\side.dss": b"2", "..": b"3", "/etc/top.dss": b"4"}), tmp_path / "work")
    assert sorted(p.name for p in (tmp_path / "work").iterdir()) == ["side.dss", "top.dss", "up.dss"]
    assert [p.name for p in tmp_path.iterdir()] == ["work"]


# ---- scripts and pickles of strangers ----------------------------------------------


@pytest.mark.parametrize("line", ["Redirect ../secret.txt", "Redirect ..\\..\\*\\secret.txt", "Compile {path}", "Buscoords ../secret.txt"])
def test_a_script_reads_only_what_was_sent(tmp_path, line):
    (tmp_path / "secret.txt").write_text("New password=hunter2")
    (tmp_path / "work").mkdir()
    script = tmp_path / "work" / "main.dss"
    script.write_text(f"{SCRIPT}{line.format(path=tmp_path / 'secret.txt')}\n")
    if line.startswith("Buscoords"):
        with pytest.warns(match="not among the files"):
            dss_reader.from_dss(script)
        return
    with pytest.raises(ConversionError, match="secret.txt, which is not among the files") as error:
        dss_reader.from_dss(script)
    assert "hunter2" not in str(error.value)


def test_a_script_may_read_a_folder_next_to_its_own(tmp_path):
    tables, about = importer.load(request({"m.zip": zipped({
        "net/Master.dss": "Redirect ../common/all.dss\n", "common/all.dss": SCRIPT})}))
    assert about["label"] == "net" and len(tables["line"])


def test_unusable_scripts_say_why():
    for text, message in ((SCRIPT + "New Isource.x bus1=a amps=5\n", "Isource"), ("New Line.a bus1=s bus2=a\n", "circuit"),
                          (SCRIPT + "Redirect codes.dss\n", "^main.dss also reads codes.dss")):
        with pytest.raises(ImportProblem, match=message):
            importer.load(request({"main.dss": text.encode()}))


class Hostile:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return os.system, (f"touch {self.marker}",)


def test_pickles_cannot_run_code(tmp_path):
    marker = tmp_path / "ran"
    body = pickle.dumps({key: Hostile(marker) for key in ("bus", "line", "trafo1ph", "ext_grid_sequence")})
    with pytest.raises(ImportProblem):
        importer.load(request({"net.pkl": body}))
    assert not marker.exists()


@pytest.mark.parametrize("module, name", [("os", "system"), ("builtins", "eval"), ("builtins", "getattr"),
                                          ("pandas", "read_pickle"), ("numpy", "load"), ("subprocess", "Popen")])
def test_names_outside_the_tables_are_not_looked_up(module, name):
    assert importer.SafeUnpickler(io.BytesIO()).find_class(module, name) is importer._Ignored


def test_reading_ends_in_time(monkeypatch):
    monkeypatch.setattr(importer, "SECONDS", 0.01)
    with pytest.raises(ImportProblem, match="took more than"):
        importer.load(request({"a.dss": SCRIPT.encode()}))


# ---- positions ----------------------------------------------------------------------


def test_positions(tmp_path):
    (tmp_path / "net.dss").write_text(SCRIPT + "New Line.b bus1=a bus2=b length=1 units=km\n")
    net = importer.complete(dss_reader.from_dss(tmp_path / "net.dss"))
    assert list(net["bus_geo"]) == ["x", "y"] and len(net["bus_geo"].drop_duplicates()) == 3      # a tree

    def placed(places):
        table = {k: v for k, v in net.items() if k != "bus_geo"}
        table["bus_geodata"] = pd.DataFrame(places, index=range(len(places)), columns=["x", "y"])
        importer.place(table)
        return table["bus_geo"]
    feet = placed([(1000, 5000), (3000, 6000)])
    assert np.ptp(feet.to_numpy(), axis=0) == pytest.approx([5, 2.5]) and len(feet) == 3
    earth = placed([(-122.4, 37.7), (-122.3, 37.8)])
    assert list(earth) == ["Longitude", "Latitude"] and earth.loc[0].tolist() == [-122.4, 37.7]


def test_no_generation_is_plain_zero():
    tables, about = importer.load(request({"a.dss": SCRIPT.encode()}))
    t = build_topology(Entry("import-x", "a", "Imported", "OpenDSS", None, False), build_network(tables, "import-x"))
    assert json.dumps(t["totals"]["pvKw"]) == "0.0"


def test_too_little_memory_is_said_plainly(tmp_path, monkeypatch):
    (tmp_path / "a.dss").write_text(SCRIPT)
    monkeypatch.setattr(importer, "read", lambda *_: (_ for _ in ()).throw(MemoryError()))
    assert importer.main(tmp_path, tmp_path / "out.pkl")["error"] == "The network needs more memory than this page can give it"
