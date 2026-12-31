"""MATPOWER and PSS/E: balanced cases that become three equal phases."""

import cmath
import csv
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from networks.converter import ConversionError, ConversionWarning, check, convert, matpower, psse
from networks.converter.matpower import from_matpower, read_case
from networks.converter.psse import from_psse, split_record

pytestmark = pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")

FIXTURES = Path(__file__).parent / "fixtures"
RAW14 = [f"case14{version}.raw" for version in ("", "_v30", "_v31", "_v32", "_v34", "_v35")]
# Published solution of the IEEE 14-bus case, rounded as in the IEEE common data format file.
IEEE14_PU = [1.060, 1.045, 1.010, 1.019, 1.020, 1.070, 1.062, 1.090, 1.056, 1.051, 1.057, 1.055, 1.050, 1.036]
IEEE14_DEGREE = [0, -4.98, -12.72, -10.33, -8.78, -14.22, -13.37, -13.36, -14.94, -15.10, -14.79, -15.07, -15.16,
                 -16.04]


def phase_a(phasors, net):
    """Phase-A voltages by bus name, after confirming that the phases are balanced."""
    v = phasors(net).unstack()
    v = v.loc[[name for name in dict.fromkeys(net["bus"].name) if name in v.index]]          # in the order of the file
    np.testing.assert_allclose(v[2] * np.exp(2j * np.pi / 3), v[1], atol=1e-6)
    np.testing.assert_allclose(v[3] * np.exp(-2j * np.pi / 3), v[1], atol=1e-6)
    return v[1]


def behind(z, load, v1=1.0):
    """Voltage of a load behind an impedance."""
    v = v1 + 0j
    for _ in range(200):
        v = v1 - z * np.conj(load / v)
    return v


# ---- MATPOWER -----------------------------------------------------------------------

SLACK_AND_LOAD = [(1, 3, 0, 0, 0, 0, 1, 12.47), (2, 1, 2, 1, 0, 0, 1, 12.47)]
SLACK, LINE = (1, 0, 0, 1, 1), (1, 2, .01, .02, 0, 0, 0, 1)


@pytest.fixture
def case(tmp_path):
    def write(bus=SLACK_AND_LOAD, gen=(SLACK,), branch=(LINE,), after="", base=10):
        """bus: (number, type, Pd, Qd, Gs, Bs, Vm, kV); gen: (bus, P, Q, Vg, status);
        branch: (from, to, r, x, b, ratio, shift, status)."""
        path = tmp_path / "case.m"
        path.write_text("\n".join([
            "function mpc = case", "mpc.version = '2';", f"mpc.baseMVA = {base};", "mpc.bus = [",
            *("{} {} {} {} {} {} 1 {} 0 {} 1 1.1 0.9;".format(*row) for row in bus), "];", "mpc.gen = [",
            *(f"{b} {p} {q} 99 -99 {v} {base} {s} 999 0;" for b, p, q, v, s in gen), "];", "mpc.branch = [",
            *(f"{f} {t} {r} {x} {b} 0 0 0 {k} {a} {s} -360 360;" for f, t, r, x, b, k, a, s in branch), "];", after]))
        return path
    return write


@pytest.mark.parametrize("name", ["feeder", "v1", "dcline"])
def test_fixtures_solve_to_their_own_power_flow(name):
    report = check(from_matpower(FIXTURES / "matpower" / f"powercad_{name}.m"))
    assert report["solved"], report["reason"]                       # check() compares every bus
    assert report["unbalance_percent"] < 1e-6


def test_a_phase_shift_that_the_model_lacks_is_refused():
    with pytest.raises(ConversionError, match="3 degrees is not a multiple of 30"):
        from_matpower(FIXTURES / "matpower" / "powercad_mixed_voltage.m")


def test_mat_files_equal_their_text_version(tmp_path, phasors):
    text = FIXTURES / "matpower" / "powercad_dcline.m"
    fields = {key: value for key, value in read_case(text.read_text()).fields.items() if isinstance(value, np.ndarray)}
    savemat(tmp_path / "case.mat", {"mpc": fields})
    ours, theirs = (phasors(from_matpower(path)).to_numpy() for path in (tmp_path / "case.mat", text))
    np.testing.assert_allclose(ours, theirs, atol=1e-10)
    savemat(tmp_path / "other.mat", {"results": {"baseMVA": 1.0}})
    with pytest.raises(ConversionError, match="struct named mpc"):
        from_matpower(tmp_path / "other.mat")


def test_loads_are_split_equally_and_the_user_is_told(case, phasors):
    with pytest.warns(ConversionWarning, match="split equally over the phases"):
        net = from_matpower(case())
    np.testing.assert_allclose(net["asymmetric_load"].p_mw, 2 / 3)
    assert abs(phase_a(phasors, net)["2"] - behind(.01 + .02j, .2 + .1j)) < 1e-6


@pytest.mark.parametrize("table", ["bus3p", "line3p", "load3p"])
def test_the_three_phase_tables_of_matpower_8_are_refused_and_never_dropped(case, table):
    with pytest.raises(ConversionError, match=f"{table} equipment is not supported"):
        from_matpower(case(after=f"mpc.{table} = [1 2 3];"))


@pytest.mark.parametrize("kv", [(12.47, 4.16), (4.16, 12.47)])
@pytest.mark.parametrize("ratio, shift", [(.95, 0), (1, 30), (1.05, -30), (1, 60), (1, 180)])
@pytest.mark.parametrize("fed_from_the_from_bus", [True, False])
def test_tap_and_shift_sit_on_the_from_side(case, phasors, kv, ratio, shift, fed_from_the_from_bus):
    bus = [(1, 3, 0, 0, 0, 0, 1, kv[0]), (2, 1, 2, 1, 0, 0, 1, kv[1])]
    turn = ratio * np.exp(1j * np.radians(shift))
    if fed_from_the_from_bus:
        ends, expected = (1, 2), behind(.01 + .05j, .2 + .1j, 1 / ratio) * ratio / turn
    else:
        ends, expected = (2, 1), behind((.01 + .05j) * ratio**2, .2 + .1j, ratio) * turn / ratio
    v = phase_a(phasors, from_matpower(case(bus, branch=[(*ends, .01, .05, 0, ratio, shift, 1)])))
    assert abs(v["2"] - expected) < 1e-6


def test_a_transformer_with_negative_reactance(case, phasors):
    bus = [(1, 3, 0, 0, 0, 0, 1, 12.47), (2, 1, 2, 1, 0, 0, 1, 4.16)]
    v = phase_a(phasors, from_matpower(case(bus, branch=[(1, 2, .01, -.05, 0, .95, 0, 1)])))
    assert abs(v["2"] - behind(.01 - .05j, .2 + .1j, 1 / .95)) < 1e-6


def test_charging_with_and_without_a_transformer_or_impedance(case, phasors):
    bus = [(1, 3, 0, 0, 0, 0, 1, 12.47), (2, 1, 0, 0, 0, 0, 1, 4.16)]
    v = phase_a(phasors, from_matpower(case(bus, branch=[(1, 2, 0, .1, .4, .95, 0, 1)])))
    assert abs(v["2"] - (1 / .95) / (1 - .1 * .2)) < 1e-6
    bus = [*SLACK_AND_LOAD, (3, 1, 0, 0, 0, 0, 1, 12.47)]
    v = phase_a(phasors, from_matpower(case(bus, branch=[(1, 2, .01, .05, 0, 0, 0, 1), (2, 3, 0, 0, .5, 0, 0, 1)])))
    expected = 1 + 0j
    for _ in range(200):
        expected = 1 - (.01 + .05j) * (np.conj((.2 + .1j) / expected) + .5j * expected)
    assert abs(v["3"] - expected) < 1e-6


def test_generators_hold_their_voltage_and_dead_equipment_stays_out(case, phasors):
    bus = [(1, 3, 0, 0, 0, 0, 1, 12.47), (2, 2, 2, 1, 0, 0, 1, 12.47), (3, 1, 1, 0, .5, 2, 1, 12.47),
           (4, 4, 9, 9, 0, 0, 1, 12.47)]
    gen = [(1, 0, 0, 1.01, 1), (2, 9, 0, 1.09, 0), (2, 1.5, 0, 1.03, 1), (3, .2, .1, 1, 1)]
    branch = [(1, 2, .01, .05, .02, 0, 0, 1), (1, 2, .01, .05, 0, 0, 0, 0), (2, 3, .02, .06, 0, 0, 0, 1),
              (3, 4, .01, .01, 0, 0, 0, 1)]
    net = from_matpower(case(bus, gen, branch))
    v = abs(phase_a(phasors, net))
    assert v[["1", "2"]].tolist() == pytest.approx([1.01, 1.03], abs=1e-6)
    assert "4" not in v and check(net)["load_mw"] == pytest.approx(3)


def test_code_after_the_matrices_is_applied(case):
    units = """
        [PQ, PV, REF, NONE, BUS_I, BUS_TYPE, PD, QD, GS, BS, BUS_AREA, VM, ...
            VA, BASE_KV, ZONE, VMAX, VMIN, LAM_P, LAM_Q, MU_VMAX, MU_VMIN] = idx_bus;
        mpc.bus(:, [PD, QD]) = mpc.bus(:, [PD, QD]) / 1e3;      %% kW to MW
        pf = 0.8;
        mpc.bus(:, QD) = mpc.bus(:, PD) * sin(acos(pf));
        mpc.bus(:, PD) = mpc.bus(:, PD) * pf;"""
    bus = [SLACK_AND_LOAD[0], (2, 1, 2000, 0, 0, 0, 1, 12.47)]
    for text in (units, "define_constants;" + units[units.index("mpc.bus"):]):
        load = from_matpower(case(bus, after=text))["asymmetric_load"]
        assert (load.p_mw.sum(), load.q_mvar.sum()) == pytest.approx((1.6, 1.2))


@pytest.mark.parametrize("values, message", [
    (dict(after="mpc = scale_load(2, mpc);"), "cannot be interpreted"),
    (dict(after="mpc.bus(:, 3) = foo(mpc.bus(:, 3));"), "cannot interpret"),
    (dict(bus=[SLACK_AND_LOAD[0], (2, 3, 0, 0, 0, 0, 1, 12.47)], gen=[SLACK, (2, 0, 0, 1, 1)]), "one reference bus"),
    (dict(bus=[(1, 3, 0, 0, 0, 0, 1, 0), (2, 1, 2, 1, 0, 0, 1, 0)]), "base_kv"),
    (dict(branch=[(1, 2, .01, .02, 0, 1, 7, 1)]), "7 degrees is not a multiple of 30"),
    (dict(branch=[(1, 2, 5, 9, 0, 0, 0, 1)]), "did not converge"),
])
def test_matpower_problems_are_named(case, values, message):
    with pytest.raises(ConversionError, match=message):
        from_matpower(case(**values))


def test_a_missing_base_voltage_can_be_given(case):
    bus = [(1, 3, 0, 0, 0, 0, 1, 0), (2, 1, 2, 1, 0, 0, 1, 0)]
    assert check(from_matpower(case(bus), base_kv=12.47))["solved"]


# ---- PSS/E --------------------------------------------------------------------------

SECTIONS = ("bus", "load", "fixed_shunt", "generator", "branch", "transformer", "area", "two_terminal_dc", "vsc_dc",
            "impedance_correction", "multi_terminal_dc", "multi_section_line", "zone", "inter_area", "owner", "facts",
            "switched_shunt", "gne", "induction_machine")
TWO_BUS = {
    "bus": ["1,'SOURCE', 230.0, 3, 1, 1, 1, 1.02, 0.0", "2,'LOAD', 230.0, 1, 1, 1, 1, 1.0, -5.0"],
    "load": ["2,'1', 1, 1, 1, 40.0, 10.0"],
    "generator": ["1,'1', 40.0, 0.0, 999.0, -999.0, 1.02, 0, 100.0"],
    "branch": ["1, 2, '1', 0.01, 0.1, 0.02, 250.0"],
}


@pytest.fixture
def raw(tmp_path):
    def write(replace=(), **sections):
        """A version 33 file: two buses with the given sections in place of the default ones."""
        sections = TWO_BUS | sections
        lines = ["0, 100.0, 33, 0, 0, 60.0", "TEST CASE", ""]
        for name in SECTIONS:
            lines += [*sections.get(name, []), f"0 / END OF {name.upper()} DATA"]
        text = "\n".join([*lines, "Q"])
        for old, new in replace:
            assert old in text
            text = text.replace(old, new)
        path = tmp_path / "case.raw"
        path.write_bytes(text.encode())
        return path
    return write


@pytest.fixture
def matrices(monkeypatch):
    """The bus and branch matrices that a RAW file is turned into."""
    def read(path):
        with monkeypatch.context() as patch:
            patch.setattr(psse, "from_matrices", lambda base, f_hz, bus, gen, branch, *_: (bus, gen, branch))
            return from_psse(path)
    return read


@pytest.mark.parametrize("name", RAW14)
def test_every_raw_version_gives_the_published_ieee14_solution(name, phasors):
    net = from_psse(FIXTURES / "psse" / name)
    v = phase_a(phasors, net).to_numpy()
    v = v * np.exp(-1j * np.angle(v[0]))
    np.testing.assert_allclose(abs(v), IEEE14_PU, atol=1.4e-3)          # bus 4 is published 0.0013 pu too high
    np.testing.assert_allclose(np.degrees(np.angle(v)), IEEE14_DEGREE, atol=.02)
    assert (net["asymmetric_load"].p_mw.sum(), net["asymmetric_load"].q_mvar.sum()) == pytest.approx((259, 73.5))


@pytest.mark.parametrize("name", ["case3.raw", "case30.raw"])
def test_the_power_flow_of_a_case_reproduces_its_saved_state(name):
    rows = csv.reader((FIXTURES / "psse" / name).read_text().splitlines()[3:], quotechar="'", skipinitialspace=True)
    saved = []
    for row in rows:
        if row[0].split("/")[0].strip() == "0":
            break
        saved.append(float(row[7]))
    np.testing.assert_allclose(from_psse(FIXTURES / "psse" / name)["case_vm_pu"], saved, atol=2e-5)


def test_another_solution_of_the_exact_solver_is_not_reported_as_solved():
    # The tables of case3 hold its saved state, but the solver of 3PHUPFFM ends elsewhere.
    report = check(from_psse(FIXTURES / "psse" / "case3.raw"))
    assert not report["solved"] and "another solution" in report["reason"]


def polar(size, degrees):
    return cmath.rect(size, math.radians(degrees))


def seen_from(buses, bus, branch):
    """Admittance matrix in pu between the first buses, with any star bus eliminated."""
    on = branch[branch[:, matpower.BR_STATUS] > 0]
    row = {number: i for i, number in enumerate(bus[:, 0])}
    ends = np.array([[row[number] for number in pair] for pair in on[:, :2]])
    y = matpower._admittance(len(bus), (bus[:, matpower.GS] + 1j * bus[:, matpower.BS]) / 100, on, ends).toarray()
    if len(bus) == buses:
        return y
    keep, star = slice(0, buses), slice(buses, None)
    return y[keep, keep] - y[keep, star] @ np.linalg.solve(y[star, star], y[star, keep])


def windings(kv, lines):
    return dict(bus=[f"{k + 1},'B{k + 1}', {v}, {1 if k else 3}, 1, 1, 1, 1.0, 0.0" for k, v in enumerate(kv)],
                branch=[], transformer=lines)


# Bus voltages; codes CW and CZ; impedance and winding records; then ratios and impedance by hand.
@pytest.mark.parametrize("kv, codes, lines, a, t, z", [
    pytest.param((230, 115), "1, 1", ["0.01, 0.1, 100.0", "1.03, 0, 10.0", "0.97, 0"],
                 polar(1.03, 10), .97, .01 + .1j, id="per unit"),
    pytest.param((230, 115), "2, 2", ["0.005, 0.05, 50.0", "236.9, 220.0, -5.0", "111.55, 110.0"],
                 polar(236.9 / 230, -5), 111.55 / 115, (.005 + .05j) * 2 * (220 / 230) ** 2, id="kV and winding base"),
    pytest.param((115, 230), "3, 3", ["50000.0, 0.1, 50.0", "1.05, 110.0, 0.0", "1.0, 220.0"], polar(1.05 * 110 / 115, 0),
                 220 / 230, complex(.001, math.sqrt(.1**2 - .001**2)) * 2 * (110 / 115) ** 2, id="nominal voltage and loss"),
])
def test_two_winding_transformers(raw, matrices, kv, codes, lines, a, t, z):
    bus, _, branch = matrices(raw(**windings(kv, [f"1, 2, 0, '1', {codes}, 1, 0.0, 0.0, 2, 'T1', 1", *lines])))
    y = 1 / z                                                        # bus 1 -[a:1]- z -[1:t]- bus 2
    expected = [[y / abs(a) ** 2, -y / (a.conjugate() * t)], [-y / (a * t), y / t**2]]
    np.testing.assert_allclose(seen_from(2, bus, branch), expected, atol=1e-9)


@pytest.mark.parametrize("status, active", [(1, (0, 1, 2)), (2, (0, 2)), (3, (0, 1)), (4, (1, 2))])
def test_three_winding_transformers(raw, matrices, status, active):
    lines = [f"1, 2, 3, '1', 1, 1, 1, 0.0, 0.0, 2, 'T3', {status}",
             "0.002, 0.08, 100.0, 0.003, 0.05, 100.0, 0.004, 0.12, 100.0, 1.0, 0.0",
             "1.02, 0, 0.0", "0.98, 0, 30.0", "1.01, 0, -30.0"]
    bus, _, branch = matrices(raw(**windings((230, 115, 13.8), lines)))
    z12, z23, z31 = .002 + .08j, .003 + .05j, .004 + .12j
    star = [(z12 + z31 - z23) / 2, (z12 + z23 - z31) / 2, (z23 + z31 - z12) / 2]
    ratio = [polar(1.02, 0), polar(.98, 30), polar(1.01, -30)]
    y = np.zeros((4, 4), complex)
    for k in active:
        ys, a = 1 / star[k], ratio[k]
        y[np.ix_([k, 3], [k, 3])] += [[ys / abs(a) ** 2, -ys / a.conjugate()], [-ys / a, ys]]
    expected = y[:3, :3] - np.outer(y[:3, 3], y[3, :3]) / y[3, 3]
    np.testing.assert_allclose(seen_from(3, bus, branch), expected, atol=1e-9)


def test_a_three_winding_transformer_in_three_phases(raw):
    lines = ["1, 2, 3, '1', 1, 1, 1, 0.0, 0.0, 2, 'T3', 1",
             "0.002, 0.08, 100.0, 0.003, 0.05, 100.0, 0.004, 0.12, 100.0, 1.0, 0.0",
             "1.02, 0, 0.0", "0.98, 0, 30.0", "1.01, 0, -30.0"]
    net = from_psse(raw(load=["2,'1', 1, 1, 1, 20.0, 5.0", "3,'1', 1, 1, 1, 5.0, 1.0"],
                        **windings((230, 115, 13.8), lines)))
    assert check(net)["solved"], check(net)["reason"]


@pytest.mark.parametrize("head, impedance, g, b", [
    ("1, 2, 0, '1', 1, 1, 1, 0.002, -0.01", "0.01, 0.1, 100.0", .2, -1),             # pu of the system base
    ("1, 2, 0, '1', 1, 1, 2, 100000.0, 0.02", "0.01, 0.1, 50.0", .1, -math.sqrt(1 - .1**2)),     # W and pu current
])
def test_magnetising_admittance(raw, matrices, head, impedance, g, b):
    bus, *_ = matrices(raw(**windings((230, 115), [head, impedance, "1.0, 0, 0.0", "1.0, 0"])))
    assert bus[0, [matpower.GS, matpower.BS]] == pytest.approx([g, b])


def test_loads_shunts_and_statuses(raw, matrices):
    bus, _, branch = matrices(raw(
        load=["2,'1', 1, 1, 1, 60.0, 30.0, 20.0, 10.0, 20.0, -10.0", "2,'2', 0, 1, 1, 500.0, 0.0", "2,'3',,,, 1.0"],
        fixed_shunt=["2,'1', 1, 1.5, 25.0", "2,'2', 0, 0.0, -10.0"],
        switched_shunt=["2, 1, 0, 1, 1.05, 0.95, 0, 100.0, '', 30.0, 2, 15.0", "1, 0, 0, 0, 1.05, 0.95, 0, 100.0, '', 10.0"],
        branch=["1, -2, 'A', 1.0D-2, 1.0d-1, 0.02, 250.0, 0, 0, 0.0, 0.05, 0.0, 0.0", "1, 2, 'B', 0.01, 0.1, 0.02, 250.0, 0, 0, 0, 0, 0, 0, 0"]))
    assert bus[1, 2:6] == pytest.approx([101, 50, 1.5, 55])
    assert bus[0, 2:6] == pytest.approx([0, 0, 0, 5])
    assert branch[:, 2:5].tolist() == [[.01, .1, .02]] * 2 and branch[:, matpower.BR_STATUS].tolist() == [1, 0]


def test_dc_lines_carry_their_power_less_the_losses(phasors):
    net = from_psse(FIXTURES / "psse" / "two-terminal-hvdc_test.raw")
    loss = (20 / 7.5) ** 2 * .1
    assert net["asymmetric_sgen"].p_mw.sum() == pytest.approx(20 - loss)
    assert check(net)["solved"]
    assert check(from_psse(FIXTURES / "psse" / "vsc-hvdc_test.raw"))["solved"]


def test_a_missing_swing_bus_is_replaced_and_missing_equipment_is_named(raw):
    path = raw(bus=["1,'A', 230.0, 2, 1, 1, 1, 1.0, 0.0", "2,'B', 230.0, 2, 1, 1, 1, 1.0, 0.0"],
               generator=["1,'1', 10, 0, 50, -50, 1.0, 0, 100, 0, 1, 0, 0, 1, 1, 100, 50, 0",
                          "2,'1', 10, 0, 50, -50, 1.0, 0, 100, 0, 1, 0, 0, 1, 1, 100, 200, 0"],
               facts=["'FACTS 1', 1, 2, 1, 0.0, 0.0, 1.0, 9999.0"])
    with pytest.warns(ConversionWarning) as caught:
        from_psse(path)
    messages = " ".join(str(item.message) for item in caught)
    assert "bus B with the largest generator is the reference" in messages and "FACTS" in messages


@pytest.mark.parametrize("text, fields", [
    ("1,'A, B/C', 2.5 / comment", ["1", "A, B/C", "2.5"]), ("1,'1'' DROP    ', 240.0", ["1", "1' DROP    ", "240.0"]),
    ("1,,3, ''", ["1", None, "3", ""]), ("1 2\t3", ["1", "2", "3"])])
def test_records_are_split_as_psse_does(text, fields):
    assert split_record(text)[0] == fields


@pytest.mark.parametrize("sections, message", [
    (dict(load=["3,'1', 1, 1, 1, 10.0, 5.0"]), r"line 7 \(load data\): bus 3 is not in the bus data"),
    (dict(branch=["1, 2, '1', abc, 0.1"]), r"\(branch data\): field 4 \('abc'\) is not a number"),
    (dict(bus=[*TWO_BUS["bus"], "2,'AGAIN', 230.0, 1"]), "bus number 2 is used twice"),
    (dict(transformer=["1, 2, 0, '1', 1, 1, 1, 0.0, 0.0, 2, 'T1', 1", "0.01, 0.1, 100.0"]), "incomplete record"),
    (dict(replace=[(" 33,", " 29,")]), "version 29 is not supported"),
])
def test_psse_problems_are_named(raw, sections, message):
    with pytest.raises(ConversionError, match=message):
        convert(raw(**sections))
