"""OpenDSS import: a small feeder with every connection the reader knows, against voltages from OpenDSS."""
import zipfile

import numpy as np
import pytest

from threephupffm.opendss import convert, import_feeder, list_feeders, read_circuit
from threephupffm.physics import cci_solve
from threephupffm.smartds import _network_arrays, load_smartds

SPLIT = "phases=1 windings=3 %loadloss=0.8 %Noloadloss=0.47 wdg=1 conn={} bus={} Kv={} kva=50.0 %r=0.27 " \
        "wdg=2 conn=wye bus={}.1.0 Kv=0.120089 kva=50.0 %r=0.53 wdg=3 conn=wye bus={}.0.2 Kv=0.120089 kva=50.0 %r=0.53 " \
        "XHL=2.4 XLT=2.4 XHT=1.6"
THREE = "phases=3 windings=2 %loadloss=1.7 %Noloadloss=0.6 wdg=1 conn={} Kv=12.47 kva=300.0 %R=0.87 bus={} " \
        "wdg=2 conn={} Kv=0.48 kva=300.0 %R=0.87 bus={} XHL=3.24"
FILES = {
    "Master.dss": """Clear
New Circuit.feeder_src bus1=src pu=1.03 basekV=12.47 R1=1e-05 X1=1e-05 R0=1e-05 X0=1e-05
Redirect Transformers.dss
Redirect Loads.dss
Redirect LineCodes.dss
Redirect Lines.dss
Redirect Capacitors.dss
Redirect Regulators.dss
Set Voltagebases=[0.2080002494301389, 0.48, 12.47]
Calcvoltagebases
Buscoords Buscoords.dss
Solve""",
    "Transformers.dss": "\n\n".join([
        "New Transformer.service_wye " + SPLIT.format("wye", "b.2", "7.199560000000001", "s1", "s1"),
        "New Transformer.service_delta " + SPLIT.format("delta", "b.1.3", "12.47", "s2", "s2"),
        "New Transformer.dy " + THREE.format("delta", "c", "wye", "t1"), "New Transformer.yy " + THREE.format("wye", "c", "wye", "t2"),
        "New Transformer.dd " + THREE.format("delta", "c", "delta", "t3"),
        "New Transformer.trans_reg phases=3 windings=2 buses=(b.1.2.3,c0.1.2.3) kvs=(12.47, 12.47) kvas=(10000.0, 10000.0) "
        "conns=(wye,wye) XHL=1.0 %r=0.1 wdg=1 %r=0.1"]),
    "Loads.dss": "\n\n".join([
        "New Load.a conn=wye bus1=s1.1.2 kV=0.2080002494301389 Vminpu=0.8 Vmaxpu=1.2 model=1 kW=30 kvar=8 Phases=2",
        "New Load.b conn=delta bus1=s2x.1.2 kV=0.2080002494301389 Vminpu=0.8 Vmaxpu=1.2 model=1 kW=25 kvar=6 Phases=2",
        *(f"New Load.{t} conn={c} bus1={t}.1.2.3 kV=0.48 Vminpu=0.8 Vmaxpu=1.2 model=1 kW={kw} kvar={kw / 4} Phases=3"
          for t, c, kw in (("t1", "wye", 200), ("t2", "wye", 150), ("t3", "delta", 180))),
        "New Load.mv conn=wye bus1=c.1.2.3 kV=12.47 Vminpu=0.8 Vmaxpu=1.2 model=1 kW=2500 kvar=700 Phases=3"]),
    "LineCodes.dss": """New Linecode.three units=km nphases=3 Rmatrix=(0.45 0.09 0.09 | 0.09 0.46 0.09 | 0.09 0.09 0.45 ) Xmatrix=(0.80 0.36 0.32 | 0.36 0.79 0.35 | 0.32 0.35 0.80 ) Cmatrix=(9.0 -2.0 -1.0 | -2.0 9.5 -2.0 | -1.0 -2.0 9.0 ) normamps=300.0
New Linecode.service units=km nphases=2 Rmatrix=(0.47 0.2 | 0.2 0.47 ) Xmatrix=(0.21 0.12 | 0.12 0.21 ) Cmatrix=(41.0 -20.0 | -20.0 41.0 ) normamps=115.0
New Linecode.padswitch_3_3 units=km nphases=3 Rmatrix=(1e-05 0 0 | 0 1e-05 0 | 0 0 1e-05 ) Xmatrix=(1e-05 0 0 | 0 1e-05 0 | 0 0 1e-05 ) normamps=600.0""",
    "Lines.dss": """New Line.l1 Units=km Length=3.0 bus1=src.1.2.3 bus2=a.1.2.3 switch=n enabled=y phases=3 Linecode=three
New Line.pad Units=km Length=0.001 bus1=a.1.2.3 bus2=b.1.2.3 switch=y enabled=y phases=3 Linecode=padswitch_3_3
New Line.tie Units=km Length=0.001 bus1=a.1.2.3 bus2=dead.1.2.3 switch=y enabled=n phases=3 Linecode=padswitch_3_3
New Line.l2 Units=km Length=4.0 bus1=c0.1.2.3 bus2=c.1.2.3 switch=n enabled=y phases=3 Linecode=three
New Line.drop Units=km Length=0.03 bus1=s2.1.2 bus2=s2x.1.2 switch=n enabled=y phases=2 Linecode=service""",
    "Capacitors.dss": """New Capacitor.c1 Bus1=c phases=3 Kv=12.47 conn=Wye Kvar=300.0
New CapControl.c1 Capacitor=c1 Element=Line.l2 Terminal=1 delay=100.0 Type=voltage Vmin=120.5 Vmax=125.0 Ptratio=59.99631547328862 Ctratio=100.0""",
    "Regulators.dss": "New RegControl.r transformer=trans_reg winding=2 ptratio=59.99631547328862 band=2.4 vreg = 123.60000000000001",
    "Buscoords.dss": "src 1.0 2.0",
}
# |V| (pu of the bus) from OpenDSS 0.14.5 with controls off, taps in neutral, the switch on its line code and the
# two-wire delta load between the legs. See model/tests/opendss_reference.py.
REFERENCE = {
    ('src', 1): (1.030000, -0.0000), ('src', 2): (1.030000, -120.0000), ('src', 3): (1.030000, 120.0000),
    ('b', 1): (0.998490, -1.2397), ('b', 2): (1.001177, -121.2668), ('b', 3): (1.003873, 118.6747),
    ('s1', 1): (0.995310, -121.7761), ('s1', 2): (0.995988, 58.3667),
    ('s2', 1): (0.996041, -31.8042), ('s2', 2): (0.996553, 148.3164),
    ('c', 1): (0.957171, -3.2374), ('c', 2): (0.963834, -123.1563), ('c', 3): (0.968038, 116.6574),
    ('t1', 1): (0.943780, -34.6681), ('t1', 2): (0.941752, -154.2779), ('t1', 3): (0.948617, 85.6431),
    ('t2', 1): (0.943440, -4.1383), ('t2', 2): (0.950200, -124.0447), ('t2', 3): (0.954466, 115.7767),
    ('t3', 1): (0.942779, -4.3883), ('t3', 2): (0.947441, -124.0784), ('t3', 3): (0.949543, 115.5234),
    ('c0', 1): (0.997161, -1.4128), ('c0', 2): (0.999866, -121.4385), ('c0', 3): (1.002563, 118.5042),
    ('s2x', 1): (0.988372, -31.8428), ('s2x', 2): (0.988882, 148.2787),
    ('a', 1): (0.998490, -1.2397), ('a', 2): (1.001177, -121.2668), ('a', 3): (1.003873, 118.6747),
}


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "SFO" / "P9U" / "sub" / "sub--one"
    path.mkdir(parents=True)
    for name, text in FILES.items():
        (path / name).write_text(text)
    return path


def test_voltages_match_opendss(folder):
    net = import_feeder(folder)
    feeder, (arrays, _) = load_smartds(net), _network_arrays(net)
    voltage, _, converged, _ = cci_solve(feeder, feeder.base_voltage(feeder.baseline_source), feeder.baseline_powers)
    assert converged
    ours = {(str(b), int(p)): voltage[t] for b, p, t in zip(*(arrays[k] for k in ("bus_name", "bus_phase", "bus_terminal"))) if t >= 0 and p}
    assert ours.keys() == REFERENCE.keys()
    for key, (magnitude, angle) in REFERENCE.items():
        assert abs(ours[key] - magnitude * np.exp(1j * np.deg2rad(angle))) < 2e-4, key


def test_equipment_and_controls(folder):
    net = import_feeder(folder)
    feeder = load_smartds(net)
    assert len(feeder.reg_tap0) == 3 and feeder.reg_gang.tolist() == [True] and len(feeder.cap_state0) == 1
    assert np.allclose(feeder.reg_lower, 122.4 / 120, atol=1e-5) and np.allclose(feeder.reg_upper, 124.8 / 120, atol=1e-5)
    assert net["asymmetric_load"].p_mw.sum() == pytest.approx(3.085)
    assert not net["switch"].closed.astype(bool).all()


def test_archive_reads_like_the_folder(folder, tmp_path):
    root, archive = tmp_path / "SFO", tmp_path / "SFO.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for path in folder.iterdir():
            z.write(path, path.relative_to(root).as_posix())
    assert list_feeders(root) == list_feeders(archive) == ["P9U/sub/sub--one"]
    record = convert(str(archive), "P9U/sub/sub--one", tmp_path)
    assert record["status"] == "ok" and record["region"] == "P9U" and (tmp_path / "sub--one.pkl").exists()


@pytest.mark.parametrize("name, old, new", [
    ("Loads.dss", "model=1", "model=2"), ("Lines.dss", "Units=km Length=4.0", "Units=mi Length=4.0"),
    ("Capacitors.dss", "conn=Wye", "conn=Delta"), ("Transformers.dss", "XHL=3.24", "XHL=3.24 tap=1.05"),
    ("Regulators.dss", "winding=2", "winding=1"), ("Lines.dss", "New Line.l2", "New Reactor.l2")])
def test_unknown_equipment_is_an_error(folder, name, old, new):
    (folder / name).write_text(FILES[name].replace(old, new, 1))
    with pytest.raises((ValueError, KeyError)):
        read_circuit(folder)
        import_feeder(folder)
