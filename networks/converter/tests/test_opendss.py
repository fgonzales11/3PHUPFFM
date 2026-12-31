"""OpenDSS scripts: every phasor against a separate OpenDSS solution of the same script."""

import sys

import numpy as np
import pandas as pd
import pytest

from networks.converter import ConversionError, ConversionWarning, check, convert, load_smartds
from networks.converter.__main__ import main
from threephupffm.physics import settle

HEAD = """Clear
New Circuit.t bus1=src basekv=12.47 pu=1.02 angle=10 R1=.1 X1=.5 R0=.2 X0=.9
New Linecode.a nphases=3 units=km rmatrix=[.3|.1 .32|.1 .12 .3] xmatrix=[1|.4 1.1|.4 .45 1] cmatrix=[10|-2 10|-2 -2 10]
New Line.first bus1=src bus2=b linecode=a length=3 units=km
"""
TAIL = """
Set VoltageBases=[12.47 4.16 .48 .24 .208]
CalcVoltageBases
BatchEdit Load..* vminpu=.5 vmaxpu=2
Solve
"""
CIRCUITS = {
    "shunts": """
New Load.a phases=1 bus1=b.1 kv=7.2 kw=900 kvar=300
New Load.d phases=1 bus1=b.2.3 kv=12.47 kw=500 kvar=100 conn=delta
New Capacitor.w bus1=b kv=12.47 kvar=300
New Capacitor.d bus1=b kv=12.47 kvar=450 conn=delta
New Capacitor.ll phases=1 bus1=b.1.0 bus2=b.2.0 kv=12.47 kvar=200
New Capacitor.float bus1=b.1.2.3 bus2=b.4.4.4 kv=12.47 kvar=300
New Capacitor.off bus1=b kv=12.47 kvar=900 states=[0]
New Reactor.sh phases=3 bus1=b kv=12.47 kvar=200
New Reactor.shd phases=3 bus1=b kv=12.47 kvar=100 conn=delta
New Reactor.ser phases=3 bus1=b bus2=c r=.2 x=1
New Capacitor.serc phases=3 bus1=c bus2=d cuf=2000 kv=12.47
New Load.e phases=3 bus1=d kv=12.47 kw=1500 kvar=600""",
    "vector groups": """
New Transformer.dy phases=3 windings=2 buses=(b e) kvs=(12.47 .48) kvas=(500 500) conns=(delta wye) %rs=(1 1) xhl=5
New Transformer.yd phases=3 windings=2 buses=(b f) kvs=(12.47 .48) kvas=(500 500) conns=(wye delta) %rs=(1 1) xhl=5
New Transformer.lead phases=3 windings=2 buses=(b g) kvs=(12.47 .48) kvas=(500 500) conns=(delta wye) xhl=5 LeadLag=Lead
New Transformer.dd phases=3 windings=2 buses=(b h) kvs=(12.47 .48) kvas=(500 400) conns=(delta delta) taps=(1.025 .975)
New Transformer.dyy phases=3 windings=3 buses=(b i j) kvs=(12.47 4.16 .48) kvas=(1000 1000 500) conns=(delta wye wye)
~ %rs=(.5 .5 .5) xhl=6 xht=9 xlt=5 %noloadloss=.2 %imag=.3
New Transformer.up phases=3 windings=2 buses=(e k) kvs=(.48 4.16) kvas=(300 300) conns=(wye delta) xhl=4
New Load.e phases=1 bus1=e.1 kv=.277 kw=60 kvar=20
New Load.f phases=1 bus1=f.1.2 kv=.48 kw=60 kvar=20 conn=delta
New Load.g phases=1 bus1=g.2 kv=.277 kw=60 kvar=20
New Load.h phases=3 bus1=h kv=.48 kw=200 kvar=80 conn=delta
New Load.h2 phases=1 bus1=h.2.3 kv=.48 kw=30 kvar=8 conn=delta
New Load.i phases=1 bus1=i.3 kv=2.4 kw=150 kvar=50
New Load.j phases=2 bus1=j.1.2 kv=.48 kw=90 kvar=30
New Load.k phases=3 bus1=k kv=4.16 kw=90 kvar=30 conn=delta""",
    "single-phase units": """
New Transformer.split phases=1 windings=3 buses=(b.2 s.1.0 s.0.2) kvs=(7.2 .12 .12) kvas=(25 25 25) %rs=(.6 1.2 1.2)
~ xhl=2.04 xht=2.04 xlt=1.36 %noloadloss=.2 %imag=.5
New Transformer.ll phases=1 windings=2 buses=(b.1.3 t.1) kvs=(12.47 .24) kvas=(25 25) conns=(delta wye) xhl=2.04
New Transformer.od1 phases=1 windings=2 buses=(b.1 u.1.2) kvs=(7.2 .24) kvas=(50 50) conns=(wye delta) xhl=2
New Transformer.od2 phases=1 windings=2 buses=(b.2 u.2.3) kvs=(7.2 .24) kvas=(50 50) conns=(wye delta) xhl=2
New Transformer.line_rated phases=1 windings=2 buses=(b.3 v.3) kvs=(12.47 12.47) kvas=(500 500) xhl=2
New Reactor.corner phases=1 bus1=u.2 bus2=u.0 r=.01 x=0
New Load.a phases=1 bus1=s.1 kv=.12 kw=8 kvar=2
New Load.b phases=1 bus1=s.1.2 kv=.24 kw=6 kvar=2
New Load.c phases=2 bus1=s.1.2 kv=.208 kw=4 kvar=1
New Load.t phases=1 bus1=t.1 kv=.24 kw=9 kvar=3
New Load.u phases=3 bus1=u kv=.24 kw=30 kvar=10 conn=delta
New Load.v phases=1 bus1=v.3 kv=7.2 kw=60 kvar=10""",
    "swapped and open phases": """
New Line.swap bus1=b.1.2.3 bus2=c.2.3.1 linecode=a length=2
New Line.sw bus1=c bus2=d switch=y
New Line.off bus1=b bus2=d linecode=a length=1 enabled=n
New Line.one phases=1 bus1=d.3 bus2=e.1 r1=.5 x1=.6 c1=9 length=5 units=mi
New Line.ends bus1=d bus2=g linecode=a length=9000 units=ft
New Load.a phases=1 bus1=e.1 kv=7.2 kw=300 kvar=100
New Load.g phases=1 bus1=g.1 kv=7.2 kw=300 kvar=100
New Load.g3 phases=1 bus1=g.3 kv=7.2 kw=200 kvar=100
Open Line.sw 1 2
Open Line.ends 2 2""",
    "separate neutral": """
New Transformer.dy phases=3 windings=2 buses=(b e.1.2.3.4) kvs=(12.47 .48) kvas=(500 500) conns=(delta wye) xhl=5
~ rneut=2 xneut=.5
New Linecode.q nphases=4 units=km rmatrix=[.3|.1 .3|.1 .1 .3|.1 .1 .1 .5] xmatrix=[.6|.2 .6|.2 .2 .6|.2 .2 .2 .7]
New Line.q phases=4 bus1=e.1.2.3.4 bus2=f.1.2.3.4 linecode=q length=80 units=m
New Reactor.gf phases=1 bus1=f.4 bus2=f.0 r=5 x=0
New Line.guard phases=4 bus1=b.1.2.3.0 bus2=h.1.2.3.0 linecode=q length=2
New Load.a phases=1 bus1=f.1.4 kv=.277 kw=40 kvar=12
New Load.b phases=3 bus1=f.1.2.3.4 kv=.48 kw=60 kvar=20
New Load.c phases=1 bus1=f.2 kv=.277 kw=10 kvar=2
New Load.d phases=1 bus1=f.2.3 kv=.48 kw=20 kvar=2 conn=delta
New Load.h phases=1 bus1=h.2 kv=7.2 kw=400 kvar=100""",
    "generation": """
New Transformer.dy phases=3 windings=2 buses=(b e) kvs=(12.47 .48) kvas=(500 500) conns=(delta wye) xhl=5
New Generator.g phases=3 bus1=b kv=12.47 kw=200 pf=.9
New Generator.d phases=3 bus1=e kv=.48 kw=60 pf=.95 conn=delta
New PVSystem.one phases=1 bus1=e.3 kv=.277 kva=100 pmpp=80 irradiance=1 pf=.95
New PVSystem.delta phases=3 bus1=e kv=.48 kva=100 pmpp=80 irradiance=.5 conn=delta
New Storage.charging phases=1 bus1=e.1 kv=.277 kwrated=30 kva=30 kwhrated=200 state=charging
New Load.a phases=3 bus1=e kv=.48 kw=200 kvar=60""",
}
VOLT_VAR = """
New Transformer.dy phases=3 windings=2 buses=(b e) kvs=(12.47 .48) kvas=(500 500) conns=(delta wye) %rs=(1 1) xhl=5
New Transformer.split phases=1 windings=3 buses=(b.2 s.1.0 s.0.2) kvs=(7.2 .12 .12) kvas=(25 25 25) xhl=2 xht=2 xlt=1
New XYCurve.v npts=4 xarray=[.92 .98 1.02 1.08] yarray=[1 0 0 -1]
New Load.a phases=1 bus1=e.1 kv=.277 kw=50 kvar=30
New PVSystem.p phases=3 bus1=e kv=.48 kva=300 pmpp=250 irradiance=1 kvarmax=132
New PVSystem.s1 phases=1 bus1=s.1 kv=.12 kva=10 pmpp=5 irradiance=1 kvarmax=4.4
New PVSystem.s2 phases=1 bus1=s.2 kv=.12 kva=10 pmpp=2 irradiance=1 kvarmax=4.4
New InvControl.three derlist=[pvsystem.p] mode=voltvar vvc_curve1=v voltage_curvex_ref=rated refreactivepower=varmax
New InvControl.each derlist=[pvsystem.s1 pvsystem.s2] mode=voltvar vvc_curve1=v voltage_curvex_ref=rated
~ refreactivepower=varmax"""
CONTROLS = """
New Transformer.r phases=3 windings=2 buses=(b e) kvs=(12.47 12.47) kvas=(5000 5000) %rs=(.01 .01) xhl=.1
New RegControl.gang transformer=r winding=2 vreg=122 band=3 ptratio=60
New Line.m bus1=e bus2=f linecode=a length=6 units=km
New Transformer.r1 phases=1 windings=2 buses=(f.1 g.1) kvs=(7.2 7.2) kvas=(1000 1000) %rs=(.01 .01) xhl=.1
New Transformer.r2 like=r1 buses=(f.2 g.2)
New Transformer.r3 like=r1 buses=(f.3 g.3)
New RegControl.first transformer=r1 winding=2 vreg=121 band=2 ptratio=60
New RegControl.compensated transformer=r2 winding=2 vreg=121 band=2 ptratio=60 r=2 x=3 ctprim=300
New Capacitor.volts bus1=f kv=12.47 kvar=600
New CapControl.volts capacitor=volts element=line.m terminal=2 type=voltage ptratio=60 on=117 off=125 ptphase=avg
New Capacitor.smart bus1=e kv=12.47 kvar=300
New CapControl.smart capacitor=smart element=line.m terminal=1 type=voltage ptratio=60 vmin=115 vmax=126
New Capacitor.vars bus1=g kv=12.47 kvar=300
New CapControl.vars capacitor=vars element=line.m terminal=1 type=kvar ptratio=60 ctratio=60 on=900 off=-900
New Load.a phases=1 bus1=g.1 kv=7.2 kw=600 kvar=200
New Load.b phases=1 bus1=g.2 kv=7.2 kw=500 kvar=200
New Load.c phases=1 bus1=g.3 kv=7.2 kw=700 kvar=300"""


@pytest.fixture
def script(tmp_path):
    pytest.importorskip("opendssdirect")

    def write(body, head=HEAD, tail=TAIL):
        path = tmp_path / "feeder.dss"
        path.write_text(head + body + tail)
        return path
    return write


def solved_by_opendss(path):
    """Phasors in volts by (bus, node), from the script as it stands."""
    import opendssdirect
    dss = opendssdirect.dss.NewContext()
    dss.Text.Command(f'Redirect "{path}"')
    dss.Solution.Convergence(1e-9)
    dss.Solution.MaxIterations(200)
    dss.Solution.Solve()
    assert dss.Solution.Converged()
    volts = np.reshape(dss.Circuit.AllBusVolts(), (-1, 2)) @ [1, 1j]
    names = [name.split(".") for name in dss.Circuit.AllNodeNames()]
    return pd.Series(volts, index=pd.MultiIndex.from_tuples([(bus, int(node)) for bus, node in names]))


def in_volts(net, phasors):
    bus = net["bus"]
    base = pd.Series(bus.vn_kv.to_numpy() * 1000 / np.sqrt(3), index=pd.MultiIndex.from_arrays(
        [bus.name, bus.index.get_level_values(1)]))
    voltage = phasors(net)
    return voltage * base[voltage.index].to_numpy()


@pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")
@pytest.mark.parametrize("name", CIRCUITS)
def test_every_phasor_is_that_of_opendss(name, script, phasors):
    path = script(CIRCUITS[name])
    expected = solved_by_opendss(path)
    expected = expected[expected.index.get_level_values(1) < 4]
    actual = in_volts(convert(path), phasors).reindex(expected.index)
    base = expected.abs().groupby(level=0).transform("max")
    assert ((actual - expected).abs() / base).max() < 2e-4


@pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")
@pytest.mark.parametrize("pu", [.93, .96, 1.04, 1.09])
def test_volt_var_control(pu, script):
    net = convert(script(VOLT_VAR, HEAD.replace("pu=1.02", f"pu={pu}")))
    controls = [control for control in net["controller"].object if hasattr(control, "q_model")]
    assert [len(control.element_index) for control in controls] == [3, 1, 1]
    curve = controls[0].q_model.qv_curve
    np.testing.assert_allclose(curve.vm_points_pu, [.92, .98, 1.02, 1.08])
    np.testing.assert_allclose(curve.q_points_pu, [.44, 0, 0, -.44])
    assert check(net)["solved"]                            # compares every phase with OpenDSS


def test_other_inverter_controls_hold_the_power(script):
    with pytest.warns(ConversionWarning, match="keep their present power: three"):
        net = convert(script("New XYCurve.w npts=2 xarray=[1 1.1] yarray=[1 0]" + VOLT_VAR.replace(
            "mode=voltvar", "mode=voltwatt voltwatt_curve=w", 1)))
    assert len(net["controller"]) == 2


def test_regulators_and_capacitor_banks(script):
    with pytest.warns(ConversionWarning) as caught:
        net = convert(script(CONTROLS))
    messages = " ".join(str(item.message) for item in caught)
    assert "line-drop compensation stay at the tap that OpenDSS found: compensated." in messages
    assert "the banks keep their state: vars." in messages
    assert "the highest phase in the band: gang." in messages
    regulators = [c for c in net["controller"].object if hasattr(c, "trafo_top_level_index")]
    assert [(c.mode, c.tap_phases) for c in regulators] == [("gang", [1, 2, 3]), ("phase", [1])]
    np.testing.assert_allclose([regulators[1].vm_lower_pu, regulators[1].vm_upper_pu],
                               np.array([120, 122]) * 60 / (12470 / np.sqrt(3)))
    banks = net["asymmetric_shunt"].groupby("name")[["control_mode", "v_threshold_on", "v_threshold_off"]].first()
    volts = 12470 / np.sqrt(3) / 60
    assert banks.control_mode.to_dict() == {"volts": "switched", "smart": "switched", "vars": "fixed"}
    np.testing.assert_allclose(banks.loc[["volts", "smart"]].iloc[:, 1:].astype(float) * volts,
                               [[117, 125], [115, 126]])
    measured = [c.bus_indices for c in net["controller"].object if hasattr(c, "shunt_indices")]
    assert [len(phases) for phases in measured] == [3, 1]  # the average, and OpenDSS's default of phase 1
    assert net["trafo1ph"].tap_pos.abs().max() > 0
    assert check(net)["solved"]
    feeder = load_smartds(net)                             # OpenDSS settled these controls already
    assert settle(feeder, feeder.baseline_powers, feeder.baseline_source).passes <= 1


def test_controls_that_never_settle(script):
    body = CONTROLS.replace("on=900 off=-900", "on=100 off=-100")
    with pytest.warns(ConversionWarning, match="keep switching"):
        assert check(convert(script(body, tail="")))["solved"]
    with pytest.raises(ConversionError, match="Take that Solve out"):
        convert(script(body))


def test_split_phase_units_have_the_layout_of_the_training_data(script):
    net = convert(script(CIRCUITS["single-phase units"]))
    unit = net["trafo1ph"][net["trafo1ph"].name == "split"]
    assert list(zip(unit.from_phase, unit.to_phase, unit.vn_kv)) == [(2, 0, 7.2), (1, 0, .12), (0, 2, .12)]
    assert unit.index.get_level_values("circuit").tolist() == [0, 0, 0]


def test_voltage_dependent_loads_are_held_at_nominal_power(script):
    with pytest.warns(ConversionWarning, match="0.9 MW of voltage-dependent load"):
        net = convert(script("""New Load.z phases=3 bus1=b kv=12.47 kw=600 kvar=200 model=2
New Load.i phases=1 bus1=b.1 kv=7.2 kw=300 model=5
New Load.p phases=1 bus1=b.2 kv=7.2 kw=300 kvar=30
Set LoadMult=1.0"""))
    assert net["asymmetric_load"].groupby("name").p_mw.sum().to_dict() == pytest.approx({"z": .6, "i": .3, "p": .3})


def test_scripts_without_a_solution_or_voltage_bases(script):
    body = CIRCUITS["generation"]
    complete, bare = convert(script(body)), convert(script(body, tail=""))
    pd.testing.assert_series_equal(complete["bus"].vn_kv, bare["bus"].vn_kv)
    pd.testing.assert_series_equal(complete["case_vm_pu"], bare["case_vm_pu"], atol=1e-6)
    with pytest.warns(ConversionWarning, match="voltage bases in the script do not fit"):
        wrong = convert(script(body, tail=TAIL.replace("[12.47 ", "[7.2 ")))
    assert wrong["bus"].vn_kv.max() == pytest.approx(12.47, rel=1e-3)


@pytest.mark.filterwarnings("error::networks.converter.ConversionWarning")
def test_protection_does_not_trip(script):
    net = convert(script("New Load.a phases=3 bus1=b kv=12.47 kw=900\nNew Fuse.f monitoredobj=line.first", tail=""))
    assert check(net)["load_mw"] == pytest.approx(.9)


@pytest.mark.parametrize("tail", ["", TAIL], ids=["unsolved", "solved"])
@pytest.mark.parametrize("statements, closed", [
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=c", True),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=o", False),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=c\nEdit SwtControl.c action=o", False),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=2 action=o\nEdit SwtControl.c action=c", True),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 normal=open state=closed", True),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 normal=closed state=open", False),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=o lock=y", True),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=c\nOpen Line.tie 1", False),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=o\nSet ControlMode=OFF", True),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=o\nSet ControlMode=TIME", True),
    ("New SwtControl.c switchedobj=Line.tie switchedterm=1 action=o\nSet ControlMode=MULTIRATE", True),
])
@pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")
def test_switch_controls_end_where_the_script_leaves_them(script, statements, closed, tail):
    net = convert(script(f"""New Line.tie bus1=b bus2=c switch=y
New Line.spare bus1=src bus2=c linecode=a length=9 units=km
New Load.a phases=3 bus1=c kv=12.47 kw=900
{statements}""", tail=tail))
    assert net["switch"].closed.tolist() == [closed] * 3
    assert check(net)["solved"]


def test_redirected_files_are_read_and_nothing_is_written(script, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "loads.dss").write_text("New Load.a phases=3 bus1=b kv=12.47 kw=900\n")
    path = script("Redirect parts/loads.dss", tail=TAIL + "Show Voltages\nExport Voltages\n")
    before = sorted(tmp_path.rglob("*"))
    assert check(convert(path))["load_mw"] == pytest.approx(.9)
    assert sorted(tmp_path.rglob("*")) == before
    assert main([str(path), str(tmp_path / "out.pkl")]) == 0
    assert "load 0.900 MW" in capsys.readouterr().out


@pytest.mark.parametrize("body, message", [
    ("New Vsource.two bus1=b basekv=12.47", "one source; the circuit has 2"),
    ("New Isource.i bus1=b amps=5", "without an equivalent in 3PHUPFFM: Isource.i"),
    ("New Load.a phases=1 bus1=b.7 kv=7.2 kw=1", "Bus b has nodes"),
    ("New Load.a phases=1 bus1=b.1 kv=7.2 kilowatts=1", "OpenDSS reports"),
    ("New Transformer.t phases=1 windings=3 buses=(b.1 c.1 d.1) kvs=(7.2 7.2 7.2) xhl=2 xht=9 xlt=2",
     "negative reactance"),
])
def test_what_cannot_be_converted_is_named(body, message, script):
    with pytest.raises(ConversionError, match=message):
        convert(script(body))


def test_a_script_without_a_circuit(script):
    with pytest.raises(ConversionError, match="no circuit|OpenDSS reports"):
        convert(script("", head="Clear\n", tail=""))


def test_missing_package_is_explained(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "opendssdirect", None)
    (tmp_path / "feeder.dss").write_text("Clear\n")
    with pytest.raises(ConversionError, match="pip install OpenDSSDirect.py"):
        convert(tmp_path / "feeder.dss")
