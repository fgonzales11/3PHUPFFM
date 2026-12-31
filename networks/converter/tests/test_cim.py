"""CIM files: small ones written here, checked by hand, and the IEEE 13-bus feeder of PNNL's CIM-Loader."""

from pathlib import Path
import re
import zipfile

import numpy as np
import pytest

from networks.converter import ConversionError, ConversionWarning, check, convert
from networks.converter import __main__ as cli
from networks.converter.builder import Builder, sequence_matrix
from networks.converter.cim import from_cim

pytestmark = pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")

IEEE13 = Path(__file__).parent / "fixtures" / "cim" / "ieee13_2021.xml"
SQRT3 = np.sqrt(3)
BALANCED = np.exp(-2j * np.pi / 3 * np.arange(3))
CIM100, CIM16 = "http://iec.ch/TC57/CIM100#", "http://iec.ch/TC57/2013/CIM-schema-cim16#"
MILE = 1.609344


class Grid:
    """Writes CIM objects. In ``values``, ``@x`` refers to object x and ``#X.y`` is an enumeration."""

    def __init__(self, namespace=CIM100, style="ID"):
        self.namespace, self.style, self.objects = namespace, style, []

    def add(self, kind, key, values=None, about=False, **names):
        prefix = {"ID": ("rdf:ID=\"_", "#_"), "uuid": ("rdf:about=\"urn:uuid:", "urn:uuid:")}[self.style]
        rows = [f"<cim:IdentifiedObject.name>{names.get('name', key)}</cim:IdentifiedObject.name>"] if not about else []
        for name, value in (values or {}).items():
            for item in value if isinstance(value, list) else [value]:
                if str(item).startswith("@"):
                    rows.append(f'<cim:{name} rdf:resource="{prefix[1]}{item[1:]}"/>')
                elif str(item).startswith("#"):
                    rows.append(f'<cim:{name} rdf:resource="{self.namespace}{item[1:]}"/>')
                else:
                    rows.append(f"<cim:{name}>{str(item).lower() if isinstance(item, bool) else item}</cim:{name}>")
        head = f'rdf:about="#_{key}"' if about else f'{prefix[0]}{key}"'
        self.objects.append(f"<cim:{kind} {head}>{''.join(rows)}</cim:{kind}>")
        return key

    def equipment(self, kind, key, nodes, values=None, node="ConnectivityNode"):
        self.add(kind, key, values)
        for number, at in enumerate(nodes, 1):
            self.add("Terminal", f"{key}.{number}", {"Terminal.ConductingEquipment": f"@{key}", f"Terminal.{node}": f"@{at}",
                                                     "ACDCTerminal.sequenceNumber": number})

    def text(self, header=False, extra=""):
        model = ('<md:FullModel rdf:about="urn:uuid:m"><md:Model.profile>x</md:Model.profile></md:FullModel>'
                 if header else "")
        return (f'<?xml version="1.0" encoding="utf-8"?>\n{extra}<rdf:RDF xmlns:cim="{self.namespace}" '
                'xmlns:md="http://iec.ch/TC57/61970-552/ModelDescription/1#" '
                f'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">{model}{"".join(self.objects)}</rdf:RDF>')


def feeder(style="ID", source=True):
    """12.47 kV: node a with the source, 2 km of line, node b. In V, W and m."""
    grid = Grid(style=style)
    grid.add("BaseVoltage", "mv", {"BaseVoltage.nominalVoltage": 12470})
    for node in "ab":
        grid.add("ConnectivityNode", node)
    if source:
        grid.equipment("EnergySource", "grid", "a", {
            "ConductingEquipment.BaseVoltage": "@mv", "EnergySource.nominalVoltage": 12470,
            "EnergySource.voltageMagnitude": 12470 * 1.02, "EnergySource.voltageAngle": 0,
            "EnergySource.r": 0, "EnergySource.x": 1e-4, "EnergySource.r0": 0, "EnergySource.x0": 1e-4})
    return grid


def line(grid, key="line", nodes="ab", phases="ABC", z=((.4 + .9j,), (.1 + .4j, .4 + .9j), (.1 + .3j, .1 + .4j, .4 + .9j)),
         length=2000, base="mv"):
    """A line whose lower triangle ``z`` is in ohm/km."""
    grid.add("PerLengthPhaseImpedance", f"{key}.z", {"PerLengthPhaseImpedance.conductorCount": len(z)})
    for i, row in enumerate(z, 1):
        for j, value in enumerate(row, 1):
            grid.add("PhaseImpedanceData", f"{key}.z{i}{j}", {
                "PhaseImpedanceData.PhaseImpedance": f"@{key}.z", "PhaseImpedanceData.row": i,
                "PhaseImpedanceData.column": j, "PhaseImpedanceData.r": value.real / 1000,
                "PhaseImpedanceData.x": value.imag / 1000, "PhaseImpedanceData.b": 0})
    grid.equipment("ACLineSegment", key, nodes, {
        "ConductingEquipment.BaseVoltage": f"@{base}", "Conductor.length": length,
        "ACLineSegment.PerLengthImpedance": f"@{key}.z"})
    names = phases if isinstance(phases, (list, tuple)) else list(phases)
    for number, phase in enumerate(names, 1):
        grid.add("ACLineSegmentPhase", f"{key}.{phase}", {
            "ACLineSegmentPhase.ACLineSegment": f"@{key}", "ACLineSegmentPhase.phase": f"#SinglePhaseKind.{phase}",
            "ACLineSegmentPhase.sequenceNumber": number})


def load(grid, key, node, power, connection="Y", base="mv", **values):
    """``power``: {phase: VA}, or one number for a load without phases."""
    total = sum(power.values()) if isinstance(power, dict) else power
    grid.equipment("EnergyConsumer", key, [node], {
        "ConductingEquipment.BaseVoltage": f"@{base}", "EnergyConsumer.p": complex(total).real,
        "EnergyConsumer.q": complex(total).imag,
        "EnergyConsumer.phaseConnection": f"#PhaseShuntConnectionKind.{connection}", **values})
    for phase, value in power.items() if isinstance(power, dict) else ():
        grid.add("EnergyConsumerPhase", f"{key}.{phase}", {
            "EnergyConsumerPhase.EnergyConsumer": f"@{key}", "EnergyConsumerPhase.phase": f"#SinglePhaseKind.{phase}",
            "EnergyConsumerPhase.p": complex(value).real, "EnergyConsumerPhase.q": complex(value).imag})


@pytest.fixture
def read(tmp_path):
    def run(grid, name="grid.xml", header=False, extra="", **options):
        path = tmp_path / name
        path.write_text(grid if isinstance(grid, str) else grid.text(header, extra), encoding="utf-8")
        return convert(path, **options)
    return run


# ---- phases ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["ID", "uuid"])
def test_every_phase_keeps_its_load_and_impedance(read, phasors, style):
    grid = feeder(style)
    line(grid)
    power = {"A": 3e5 + 1e5j, "B": 1e5 + 5e4j, "C": 6e5 + 2e5j}
    load(grid, "house", "b", power)
    v = phasors(read(grid))["b"]

    z = 2 * np.array([[.4 + .9j, .1 + .4j, .1 + .3j], [.1 + .4j, .4 + .9j, .1 + .4j], [.1 + .3j, .1 + .4j, .4 + .9j]])
    source = 1.02 * 12.47 / SQRT3 * BALANCED
    at = source
    for _ in range(100):
        at = source - z @ np.conj(np.array(list(power.values())) / 1e6 / at)
    np.testing.assert_allclose(v, at / (12.47 / SQRT3), atol=5e-6)            # the source has 1e-4 ohm


def test_matrix_rows_follow_the_sequence_numbers(read):
    grid = feeder()
    line(grid, phases="CA", z=((.5 + .8j,), (.1 + .2j, .3 + .6j)))
    net = read(grid)
    assert list(net["line"].from_phase) == [3, 1] and net["line"].length_km.eq(2).all()
    kind = net["std_types"]["matrix"][net["line"].std_type.iloc[0]]
    np.testing.assert_allclose(kind["r_1_ohm_per_km"], [.5, .1])
    np.testing.assert_allclose(kind["x_2_ohm_per_km"], [.2, .6])


def test_neutral_conductor_is_eliminated_as_grounded(read):
    grid = feeder()
    line(grid, phases="AN", z=((.5 + .8j,), (.1 + .4j, .9 + 1.1j)))
    with pytest.warns(ConversionWarning, match="grounded at every bus: line"):
        net = read(grid)
    kind = net["std_types"]["matrix"][net["line"].std_type.iloc[0]]
    expected = .5 + .8j - (.1 + .4j) ** 2 / (.9 + 1.1j)
    assert complex(kind["r_1_ohm_per_km"][0], kind["x_1_ohm_per_km"][0]) == pytest.approx(expected)
    assert list(net["line"].from_phase) == [1]


@pytest.mark.parametrize("power, pairs", [
    ({"B": 9e4}, {(2, 3)}), (9e4, {(1, 2), (2, 3), (3, 1)}), ({"A": 3e4, "C": 6e4}, {(1, 2), (3, 1)})])
def test_delta_loads_run_to_the_next_phase(read, power, pairs):
    grid = feeder()
    line(grid)
    load(grid, "motor", "b", power, "D")
    rows = read(grid)["asymmetric_load"]
    assert set(zip(rows.from_phase, rows.to_phase)) == pairs
    assert rows.p_mw.sum() == pytest.approx(.09)


def test_delta_load_between_the_only_two_phases_is_one_load(read):
    grid = feeder()
    line(grid, phases="AC", z=((.5 + .8j,), (.1 + .2j, .3 + .6j)))
    load(grid, "motor", "b", {"A": 3e4, "C": 3e4}, "D")
    rows = read(grid)["asymmetric_load"]
    assert [(r.from_phase, r.to_phase, r.p_mw) for r in rows.itertuples()] == [(3, 1, pytest.approx(.06))]


def test_open_phase_of_a_switch(read):
    grid = feeder()
    grid.equipment("LoadBreakSwitch", "sw", "ab", {"ConductingEquipment.BaseVoltage": "@mv", "Switch.open": True})
    for phase, closed in zip("ABC", (True, False, True)):
        grid.add("SwitchPhase", f"sw.{phase}", {
            "SwitchPhase.Switch": "@sw", "SwitchPhase.closed": closed, "SwitchPhase.phaseSide1": f"#SinglePhaseKind.{phase}",
            "SwitchPhase.phaseSide2": f"#SinglePhaseKind.{phase}"})
    load(grid, "house", "b", {"A": 1e4, "B": 1e4, "C": 1e4})
    with pytest.warns(ConversionWarning, match="no supply"):
        net = read(grid)
    assert list(net["switch"].closed) == [True, False, True]
    assert list(net["asymmetric_load"].in_service) == [True, False, True]


@pytest.mark.parametrize("values", [{"Equipment.inService": False}, {"Equipment.normallyInService": False}])
def test_equipment_out_of_service_is_left_out(read, values):
    grid = feeder()
    line(grid)
    load(grid, "on", "b", 2e4)
    load(grid, "off", "b", 5e4, **values)
    with pytest.warns(ConversionWarning, match="off"):
        assert read(grid)["asymmetric_load"].p_mw.sum() == pytest.approx(.02)


def test_disconnected_terminal_opens_that_end(read):
    grid = feeder()
    line(grid)
    load(grid, "house", "b", 2e4)
    text = grid.text().replace('<cim:Terminal rdf:ID="_line.2">',
                               '<cim:Terminal rdf:ID="_line.2"><cim:ACDCTerminal.connected>false</cim:ACDCTerminal.connected>')
    net = read(text)
    assert not net["asymmetric_load"].in_service.any() and net["line"].in_service.all()


# ---- transformers -----------------------------------------------------------------------


def split_phase(grid, dialect, coded=False):
    """25 kVA, 7200 to 120/240 V on phase B: X 2 %, R 0.6 + 1.2 + 1.2 %, no-load loss 0.2 %."""
    grid.add("BaseVoltage", "lv", {"BaseVoltage.nominalVoltage": 208})
    grid.add("ConnectivityNode", "s")
    grid.equipment("PowerTransformer", "pole", "bs")
    link = {} if coded else {"TransformerTank.TransformerTankInfo": "@code"}
    grid.add("TransformerTank", "tank", {"TransformerTank.PowerTransformer": "@pole", **link})
    grid.add("TransformerTankInfo", "code")
    if coded:
        grid.add("Asset", "asset", {"Asset.AssetInfo": "@code", "Asset.PowerSystemResources": ["@tank"]})
    volts, r = (7200, 120, 120), (.006, .012, .012)
    phases = (("PhaseCode.B", "PhaseCode.s1", "PhaseCode.s2") if coded else
              ("OrderedPhaseCodeKind.BN", "OrderedPhaseCodeKind.s1N", "OrderedPhaseCodeKind.Ns2"))
    for n in range(3):
        grid.add("TransformerTankEnd", f"end{n}", {
            "TransformerTankEnd.TransformerTank": "@tank", "TransformerEnd.endNumber": n + 1,
            "TransformerEnd.Terminal": "@pole.1" if n == 0 else "@pole.2", "TransformerEnd.grounded": True,
            "TransformerEnd.BaseVoltage": "@mv" if n == 0 else "@lv",
            f"TransformerTankEnd.{'phases' if coded else 'orderedPhases'}": "#" + phases[n]})
        grid.add("TransformerEndInfo", f"info{n}", {
            "TransformerEndInfo.TransformerTankInfo": "@code", "TransformerEndInfo.endNumber": n + 1,
            "TransformerEndInfo.connectionKind": "#WindingConnection.I", "TransformerEndInfo.ratedU": volts[n],
            "TransformerEndInfo.ratedS": 25000, "TransformerEndInfo.phaseAngleClock": 6 if n == 2 else 0,
            "TransformerEndInfo.r": r[n] * volts[n] ** 2 / 25000})
    watt = 1e-3 if dialect.startswith("opendss") else 1
    for i, j in ((0, 1), (0, 2), (1, 2)):
        loss = r[i] + r[j]
        leakage = .02 if dialect == "opendss 2021" else np.hypot(.02, loss)
        grid.add("ShortCircuitTest", f"sc{i}{j}", {
            "ShortCircuitTest.EnergisedEnd": f"@info{i}", "ShortCircuitTest.GroundedEnds": [f"@info{j}"],
            "ShortCircuitTest.leakageImpedance": leakage * volts[i] ** 2 / 25000,
            "ShortCircuitTest.loss": loss * 25000 * watt})
    grid.add("NoLoadTest", "nl", {"NoLoadTest.EnergisedEnd": "@info0", "NoLoadTest.excitingCurrent": .6,
                                  "NoLoadTest.loss": .002 * 25000 * watt})


@pytest.mark.parametrize("dialect", ["standard", "opendss", "opendss 2021"])
@pytest.mark.parametrize("coded", [False, True])
def test_split_phase_transformer(read, dialect, coded):
    grid = feeder()
    line(grid)
    split_phase(grid, dialect, coded)
    load(grid, "house", "s", {"s1": 5000, "s2": 8000}, base="lv")
    net = read(grid)
    rows = net["trafo1ph"]
    assert [(r.from_phase, r.to_phase) for r in rows.itertuples()] == [(2, 0), (1, 0), (0, 2)]
    np.testing.assert_allclose(rows.vkr_percent, [.6, 1.2, 1.2], rtol=1e-6)
    np.testing.assert_allclose(np.sqrt(rows.vk_percent ** 2 - rows.vkr_percent ** 2), [1, 1, 1], rtol=1e-6)
    np.testing.assert_allclose([rows.pfe_kw.sum(), rows.i0_percent.sum()], [.05, .6])
    report = check(net)
    assert report["solved"] and .98 < report["vm_min_pu"] < report["vm_max_pu"] < 1.03


def test_240_volt_load_is_between_the_two_legs(read):
    grid = feeder()
    line(grid)
    split_phase(grid, "standard")
    load(grid, "dryer", "s", {"s12": 5000}, base="lv")
    load(grid, "range", "s", {"s1": 3000, "s2": 3000}, "D", base="lv")
    rows = read(grid)["asymmetric_load"]
    assert [(r.from_phase, r.to_phase, r.p_mw) for r in rows.itertuples()] == [
        (1, 2, pytest.approx(.005)), (1, 2, pytest.approx(.006))]


def test_missing_short_circuit_test_between_secondaries_is_reported(read):
    grid = feeder()
    line(grid)
    split_phase(grid, "standard")
    grid.objects = [item for item in grid.objects if "_sc12" not in item]
    with pytest.warns(ConversionWarning, match="short-circuit test"):
        net = read(grid)
    x = np.sqrt(net["trafo1ph"].vk_percent ** 2 - net["trafo1ph"].vkr_percent ** 2)
    np.testing.assert_allclose(x, [1, 1, 1], rtol=1e-6)


def bank(grid, kinds=("D", "Yn"), clock=1, tap=None, ground=(0, 0)):
    """5 MVA, 12.47/4.16 kV, R 1 %, X 8 %."""
    grid.add("BaseVoltage", "lv", {"BaseVoltage.nominalVoltage": 4160})
    grid.add("ConnectivityNode", "s")
    grid.equipment("PowerTransformer", "sub", "bs")
    for n, (kind, volts) in enumerate(zip(kinds, (12470, 4160))):
        grid.add("PowerTransformerEnd", f"end{n}", {
            "PowerTransformerEnd.PowerTransformer": "@sub", "TransformerEnd.endNumber": n + 1,
            "TransformerEnd.Terminal": f"@sub.{n + 1}", "TransformerEnd.BaseVoltage": f"@{('mv', 'lv')[n]}",
            "PowerTransformerEnd.connectionKind": f"#WindingConnection.{kind}", "PowerTransformerEnd.ratedU": volts,
            "PowerTransformerEnd.ratedS": 5e6, "PowerTransformerEnd.r": .005 * volts ** 2 / 5e6,
            "PowerTransformerEnd.phaseAngleClock": clock * n, "TransformerEnd.grounded": kind.startswith("Y"),
            "TransformerEnd.rground": ground[0], "TransformerEnd.xground": ground[1]})
    base = 12470 ** 2 / 5e6
    grid.add("TransformerMeshImpedance", "mesh", {
        "TransformerMeshImpedance.FromTransformerEnd": "@end0", "TransformerMeshImpedance.ToTransformerEnd": "@end1",
        "TransformerMeshImpedance.r": .01 * base, "TransformerMeshImpedance.x": .08 * base})
    if tap:
        grid.add("RatioTapChanger", "tap", {
            "RatioTapChanger.TransformerEnd": "@end1", "RatioTapChanger.stepVoltageIncrement": .625,
            "TapChanger.neutralStep": 0, "TapChanger.lowStep": -16, "TapChanger.highStep": 16, "TapChanger.step": tap})


@pytest.mark.parametrize("kinds, clock", [(("D", "Yn"), 1), (("Yn", "Yn"), 0), (("Yn", "D"), 11), (("D", "D"), 0)])
def test_three_phase_bank_matches_the_builder(read, phasors, kinds, clock):
    grid = feeder()
    line(grid)
    bank(grid, kinds, clock, tap=4)
    delta = kinds[1] == "D"
    load(grid, "town", "s", 3e6 + 1e6j if delta else {"A": 1e6, "B": 5e5, "C": 8e5}, "D" if delta else "Y", base="lv")
    got = phasors(read(grid))["s"]

    build = Builder(60)
    a, b, s = build.bus("a", 12.47), build.bus("b", 12.47), build.bus("s", 4.16)
    build.source("grid", a, 1.02 * BALANCED, 1e-4j, 1e-4j)
    z = np.array([[.4 + .9j, .1 + .4j, .1 + .3j], [.1 + .4j, .4 + .9j, .1 + .4j], [.1 + .3j, .1 + .4j, .4 + .9j]])
    build.line("line", a, b, (1, 2, 3), "matrix", build.matrix_type("z", z), 2)
    build.transformer("sub", b, s, *(kind.lower() for kind in kinds), 30 * clock, 5, 12.47, 4.16, np.hypot(1, 8), 1,
                      tap_side="lv", tap_pos=4, tap_step_percent=.625)
    build.load("town", s, (1, 2, 3), (2, 3, 1) if delta else 0, 1 if delta else [1, .5, .8], 1 / 3 if delta else 0)
    np.testing.assert_allclose(got, phasors(build.finish())["s"], atol=1e-6)


def test_bus_labelled_with_its_phase_voltage(read, phasors):
    """Some files call a 277/480 V bus 277 V. The ratings of the coils there tell."""
    grid = feeder()
    line(grid)
    bank(grid, ("D", "Yn"), 1)
    load(grid, "town", "s", 3e6, base="lv")
    text = grid.text()
    stated = read(text)
    renamed = read(text.replace("nominalVoltage>4160<", "nominalVoltage>2401.777<"))
    np.testing.assert_allclose(renamed["bus"].vn_kv, stated["bus"].vn_kv, rtol=1e-5)
    np.testing.assert_allclose(abs(phasors(renamed)["s"]), abs(phasors(stated)["s"]), atol=1e-5)


def test_balanced_load_behind_an_ungrounded_winding_has_no_earth(read, phasors):
    grid = feeder()
    line(grid)
    bank(grid, ("Yn", "D"), 11)
    load(grid, "mill", "s", 3e6 + 1e6j, base="lv")
    grid.equipment("SynchronousMachine", "plant", "s", {"RotatingMachine.p": 9e5, "RotatingMachine.q": 0})
    net = read(grid)
    assert set(net["asymmetric_load"].to_phase) | set(net["asymmetric_sgen"].to_phase) == {1, 2, 3}
    v = abs(phasors(net)["s"])
    np.testing.assert_allclose(v, .983, atol=.005)                 # the line is not transposed


def test_star_point_reactance(read, phasors):
    """An unbalanced load lifts the star point by the neutral current times the reactance."""
    grid = feeder()
    line(grid)
    bank(grid, ground=(0, .4))
    load(grid, "town", "s", {"A": 6e5}, base="lv")
    with_reactance = phasors(read(grid))["s"]
    grid.objects = [item.replace("xground>0.4<", "xground>0<") for item in grid.objects]
    solid = phasors(read(grid))["s"]
    current = np.conj(.6 / (with_reactance[1] * 4.16 / SQRT3))
    lift = (with_reactance - solid)[2] * 4.16 / SQRT3
    assert abs(lift + .4j * current) < .02 * abs(.4 * current)


def test_regulator_control_becomes_a_voltage_band(read):
    grid = feeder()
    line(grid)
    bank(grid, ("Yn", "Yn"), 0, tap=2)
    grid.add("TapChangerControl", "ctrl", {
        "RegulatingControl.mode": "#RegulatingControlModeKind.voltage", "RegulatingControl.Terminal": "@sub.2",
        "RegulatingControl.enabled": True, "RegulatingControl.targetValue": 122, "RegulatingControl.targetDeadband": 2,
        "TapChangerControl.lineDropCompensation": False})
    link = '<cim:TapChanger.TapChangerControl rdf:resource="#_ctrl"/><cim:TapChanger.ptRatio>20</cim:TapChanger.ptRatio>'
    text = grid.text().replace("</cim:RatioTapChanger>", link + "</cim:RatioTapChanger>")
    control, = read(text)["controller"].object
    base = 4160 / SQRT3 / 20
    assert (control.vm_lower_pu, control.vm_upper_pu) == (pytest.approx(121 / base), pytest.approx(123 / base))
    with pytest.warns(ConversionWarning, match="saved tap"):
        assert read(text.replace("Compensation>false", "Compensation>true"))["controller"].empty


# ---- injections -----------------------------------------------------------------------------


def test_capacitors_and_inverters(read):
    grid = feeder()
    line(grid)
    grid.equipment("LinearShuntCompensator", "bank", "b", {
        "ShuntCompensator.nomU": 12470, "LinearShuntCompensator.bPerSection": 6e5 / 12470 ** 2,
        "LinearShuntCompensator.gPerSection": 0, "ShuntCompensator.normalSections": 1,
        "ShuntCompensator.phaseConnection": "#PhaseShuntConnectionKind.Y"})
    grid.equipment("LinearShuntCompensator", "single", "b", {"ShuntCompensator.normalSections": 1})
    grid.add("LinearShuntCompensatorPhase", "single.C", {
        "ShuntCompensatorPhase.ShuntCompensator": "@single", "ShuntCompensatorPhase.phase": "#SinglePhaseKind.C",
        "LinearShuntCompensatorPhase.bPerSection": 1e5 / (12470 ** 2 / 3), "ShuntCompensatorPhase.normalSections": 1})
    grid.equipment("PowerElectronicsConnection", "roof", "b", {
        "PowerElectronicsConnection.p": 9000, "PowerElectronicsConnection.q": 300, "PowerElectronicsConnection.ratedS": 12000})
    net = read(grid)
    np.testing.assert_allclose(net["asymmetric_shunt"].q_mvar, [.2, .2, .2, .1])
    np.testing.assert_allclose(net["asymmetric_sgen"].p_mw, [.003] * 3)
    np.testing.assert_allclose(net["asymmetric_sgen"].sn_mva, [.004] * 3)


def test_controls_without_data_are_reported(read):
    grid = feeder()
    line(grid)
    grid.equipment("PowerElectronicsConnection", "roof", "b", {
        "IdentifiedObject.description": "PHOTOVOLTAIC; control Volt/Var", "PowerElectronicsConnection.p": 0,
        "PowerElectronicsConnection.q": 0, "PowerElectronicsConnection.ratedS": 12000})
    grid.equipment("LinearShuntCompensator", "bank", "b", {"LinearShuntCompensator.bPerSection": 1e-3})
    grid.add("RegulatingControl", "auto", {"RegulatingControl.RegulatingCondEq": "@bank"})
    with pytest.warns(ConversionWarning) as notes:
        net = read(grid)
    text = " ".join(str(note.message) for note in notes)
    assert "Volt-var" in text and "roof" in text and "Switched capacitors" in text and "bank" in text
    np.testing.assert_allclose(net["asymmetric_sgen"].sn_mva, [.004] * 3)           # idle, but there


def test_voltage_dependent_load_is_reported(read):
    grid = feeder()
    line(grid)
    grid.add("LoadResponseCharacteristic", "z", {"LoadResponseCharacteristic.exponentModel": False,
                                                 "LoadResponseCharacteristic.pConstantImpedance": 100})
    load(grid, "lamp", "b", 2e4, **{"EnergyConsumer.LoadResponse": "@z"})
    with pytest.warns(ConversionWarning, match="0.02 MW of voltage-dependent load"):
        read(grid)


# ---- line geometry ---------------------------------------------------------------------------


def test_concentric_neutral_cable_matches_the_published_matrix(read):
    """Configuration 606 of the IEEE 13-bus feeder, as printed in Kersting's test feeder paper."""
    grid = feeder()
    inch, foot = .0254, .3048
    grid.add("WireSpacingInfo", "trench", {"WireSpacingInfo.isCable": True})
    for n in range(3):
        grid.add("WirePosition", f"at{n}", {"WirePosition.WireSpacingInfo": "@trench", "WirePosition.sequenceNumber": n + 1,
                                            "WirePosition.xCoord": n * 6 * inch, "WirePosition.yCoord": -1.2})
    grid.add("ConcentricNeutralCableInfo", "cable", {
        "WireInfo.gmr": .0171 * foot, "WireInfo.radius": .567 / 2 * inch, "WireInfo.rAC50": .41 / MILE / 1000,
        "WireInfo.insulationThickness": .22 * inch, "CableInfo.diameterOverInsulation": 1.06 * inch,
        "CableInfo.relativePermittivity": 2.3, "ConcentricNeutralCableInfo.diameterOverNeutral": 1.29 * inch,
        "ConcentricNeutralCableInfo.neutralStrandRadius": .0641 / 2 * inch,
        "ConcentricNeutralCableInfo.neutralStrandGmr": .00208 * foot,
        "ConcentricNeutralCableInfo.neutralStrandRDC20": 14.8722 / MILE / 1000,
        "ConcentricNeutralCableInfo.neutralStrandCount": 13})
    grid.equipment("ACLineSegment", "line", "ab", {"ConductingEquipment.BaseVoltage": "@mv", "Conductor.length": 100,
                                                   "ACLineSegment.WireSpacingInfo": "@trench"})
    for n, phase in enumerate("ABC", 1):
        grid.add("ACLineSegmentPhase", f"line.{phase}", {
            "ACLineSegmentPhase.ACLineSegment": "@line", "ACLineSegmentPhase.phase": f"#SinglePhaseKind.{phase}",
            "ACLineSegmentPhase.sequenceNumber": n, "ACLineSegmentPhase.WireInfo": "@cable"})
    net = read(grid)
    kind = net["std_types"]["matrix"][net["line"].std_type.iloc[0]]
    z = np.array([np.array(kind[f"r_{i}_ohm_per_km"]) + 1j * np.array(kind[f"x_{i}_ohm_per_km"]) for i in (1, 2, 3)])
    published = np.array([[.7982 + .4463j, .3192 + .0328j, .2849 - .0143j], [.3192 + .0328j, .7891 + .4041j, .3192 + .0328j],
                          [.2849 - .0143j, .3192 + .0328j, .7982 + .4463j]])
    np.testing.assert_allclose(z * MILE, published, atol=3e-3)
    # Kersting's formula counts up to the neutral strands; the insulation ends at the screens on its two sides.
    screens = 2 * np.pi * 60 * 2 * np.pi * 8.8541878e-12 * 2.3 / np.log(.53 / .31)
    np.testing.assert_allclose([kind[f"b_{i}_us_per_km"][i - 1] for i in (1, 2, 3)], screens * 1e9, rtol=1e-6)
    assert kind["b_1_us_per_km"][1] == 0


# ---- balanced exchange files (CGMES) -----------------------------------------------------------


def cgmes(folder):
    """A CGMES 2.4.15 model in kV, MW and km: equipment, state and topology in a file each."""
    eq, ssh, tp = Grid(CIM16), Grid(CIM16), Grid(CIM16)
    eq.add("BaseVoltage", "kv20", {"BaseVoltage.nominalVoltage": 20})
    for node in "ab":
        tp.add("TopologicalNode", node, {"TopologicalNode.BaseVoltage": "@kv20"})
    for kind, key, nodes, values in (
            ("ExternalNetworkInjection", "grid", "a", {}),
            ("ACLineSegment", "line", "ab", {"Conductor.length": 5, "ACLineSegment.r": 1, "ACLineSegment.x": 2,
                                             "ACLineSegment.bch": 1e-5, "ACLineSegment.r0": 3, "ACLineSegment.x0": 6,
                                             "ACLineSegment.b0ch": 5e-6}),
            ("ConformLoad", "town", "b", {}), ("SynchronousMachine", "plant", "b", {"RotatingMachine.ratedS": 3})):
        eq.add(kind, key, {"ConductingEquipment.BaseVoltage": "@kv20", **values})
        for number, node in enumerate(nodes, 1):
            eq.add("Terminal", f"{key}.{number}", {"Terminal.ConductingEquipment": f"@{key}",
                                                   "ACDCTerminal.sequenceNumber": number})
            tp.add("Terminal", f"{key}.{number}", {"Terminal.TopologicalNode": f"@{node}"}, about=True)
            ssh.add("Terminal", f"{key}.{number}", {"ACDCTerminal.connected": True}, about=True)
    eq.add("RegulatingControl", "hold", {"RegulatingControl.mode": "#RegulatingControlModeKind.voltage"})
    eq.objects = [item.replace("</cim:ExternalNetworkInjection>", '<cim:RegulatingCondEq.RegulatingControl rdf:resource='
                               '"#_hold"/></cim:ExternalNetworkInjection>') for item in eq.objects]
    ssh.add("RegulatingControl", "hold", {"RegulatingControl.targetValue": 20.6}, about=True)
    ssh.add("ExternalNetworkInjection", "grid", {"ExternalNetworkInjection.referencePriority": 1}, about=True)
    ssh.add("ConformLoad", "town", {"EnergyConsumer.p": 6, "EnergyConsumer.q": 1.5}, about=True)
    ssh.add("SynchronousMachine", "plant", {"RotatingMachine.p": -2, "RotatingMachine.q": -.3}, about=True)
    for name, grid in (("EQ", eq), ("SSH", ssh), ("TP", tp)):
        (folder / f"model_{name}.xml").write_text(grid.text(header=True), encoding="utf-8")
    return folder


def test_regulating_machines_have_their_solved_power(tmp_path):
    """SSH has the set point of a machine, SV what it really gave when the model was solved."""
    folder, state = cgmes(tmp_path), Grid(CIM16)
    state.add("SvPowerFlow", "flow", {"SvPowerFlow.Terminal": "@plant.1", "SvPowerFlow.p": -2.1, "SvPowerFlow.q": -.9})
    (folder / "model_SV.xml").write_text(state.text(header=True), encoding="utf-8")
    rows = convert(folder)["asymmetric_sgen"]
    assert (rows.p_mw.sum(), rows.q_mvar.sum()) == (pytest.approx(2.1), pytest.approx(.9))


@pytest.mark.parametrize("packed", [False, True])
def test_cgmes_files_are_read_together(tmp_path, phasors, packed):
    source = cgmes(tmp_path)
    if packed:
        source = tmp_path / "model.zip"
        with zipfile.ZipFile(source, "w") as archive:
            for file in tmp_path.glob("*.xml"):
                archive.write(file, f"inner/{file.name}")
    net = convert(source)
    assert net["f_hz"] == 50

    build = Builder(50)
    a, b = build.bus("a", 20), build.bus("b", 20)
    build.source("grid", a, 1.03 * BALANCED)
    kind = build.matrix_type("line", sequence_matrix(1 + 2j, 3 + 6j), sequence_matrix(1e-5j, 5e-6j))
    build.line("line", a, b, (1, 2, 3), "matrix", kind, 1)
    build.load("town", b, (1, 2, 3), 0, (6 - 2) / 3, (1.5 - .3) / 3)
    np.testing.assert_allclose(phasors(net)["b"], phasors(build.finish())["b"], atol=1e-6)


def test_folders_inside_a_folder_are_read_too(tmp_path):
    cgmes(tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "model_SSH.xml").rename(tmp_path / "state" / "model_SSH.xml")
    assert convert(tmp_path)["asymmetric_load"].p_mw.sum() == pytest.approx(6)


def test_command_line_reads_a_folder(tmp_path, capsys):
    folder = tmp_path / "model"
    folder.mkdir()
    cgmes(folder)
    assert cli.main([str(folder)]) == 0
    assert (tmp_path / "model.pkl").is_file() and "load 6.000 MW" in capsys.readouterr().out


def test_one_cgmes_file_of_several_says_what_is_missing(tmp_path):
    with pytest.raises(ConversionError, match="several files"):
        convert(cgmes(tmp_path) / "model_EQ.xml")


# ---- refusals ------------------------------------------------------------------------------------


def test_reference_to_a_node_in_a_missing_file_is_refused(tmp_path):
    folder = cgmes(tmp_path)
    file = folder / "model_TP.xml"
    file.write_text(file.read_text().replace('<cim:TopologicalNode rdf:ID="_b">', '<cim:TopologicalNode rdf:ID="_c">'))
    with pytest.raises(ConversionError, match="boundary.*line"):
        convert(folder)


def test_equipment_without_an_equivalent_is_refused(read):
    grid = feeder()
    line(grid)
    grid.equipment("StaticVarSystem", "svs", "b")
    with pytest.raises(ConversionError, match="StaticVarSystem svs"):
        read(grid)


def test_two_sources_are_refused(read):
    grid = feeder()
    line(grid)
    grid.equipment("EnergySource", "second", "b", {"EnergySource.nominalVoltage": 12470,
                                                   "EnergySource.voltageMagnitude": 12470})
    with pytest.raises(ConversionError, match="one source.*2"):
        read(grid)


@pytest.mark.parametrize("text, message", [
    ("<html><body/></html>", "not a CIM"), ("<rdf:RDF", "not readable"),
    ('<!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>', "document type")])
def test_other_xml_files_are_refused(read, text, message):
    with pytest.raises(ConversionError, match=message):
        read(text)


# ---- a published feeder ----------------------------------------------------------------------------


def test_ieee_13_bus_feeder(phasors, tmp_path):
    report = check(from_cim(IEEE13))
    assert report["solved"], report["reason"]
    assert report["load_mw"] == pytest.approx(3.47, abs=.01)

    # The file differs from the published feeder in two ways: the star point of the substation has a
    # reactance, and the A-B and B-C couplings of line codes 601 and 602 are exchanged. Undo both.
    text, cells = IEEE13.read_text().replace("xground>0.4<", "xground>0<"), {}
    for cell in re.findall(r"<cim:PhaseImpedanceData .*?</cim:PhaseImpedanceData>", text, re.S):
        value = dict(re.findall(r"<cim:PhaseImpedanceData\.(row|column|r|x)>([^<]+)<", cell))
        code = re.search(r'PhaseImpedance rdf:resource="([^"]+)"', cell).group(1)
        cells[code, value["row"] + value["column"]] = cell, value
    for (code, place), (cell, _) in cells.items():
        other = {"21": "32", "32": "21"}.get(place)
        if (code, other) in cells:
            new = cell
            for key in "rx":
                new = re.sub(rf"(\.{key}>)[^<]+", rf"\g<1>{cells[code, other][1][key]}", new)
            text = text.replace(cell, new)
    (tmp_path / "published.xml").write_text(text)
    v = abs(phasors(from_cim(tmp_path / "published.xml")))
    for bus, published in {"rg60": (1.0625, 1.05, 1.0687), "632": (1.021, 1.042, 1.0174), "671": (.99, 1.0529, .9778),
                           "675": (.9835, 1.0553, .9758), "634": (.994, 1.0218, .996)}.items():
        # What remains is the PV, the storage and the house that the file adds.
        np.testing.assert_allclose(v[bus], published, atol=.005, err_msg=bus)
