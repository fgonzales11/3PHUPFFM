"""PowerFactory exports: a small one written here, and VeraGrid's test grids with published voltages."""

from pathlib import Path
import re

import numpy as np
import pytest

from networks.converter import ConversionError, ConversionWarning, check
from networks.converter.powerfactory import from_powerfactory, read_dgs

pytestmark = pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")

KV, LN = 20.0, 20.0 / np.sqrt(3)


def table(name, columns, *rows):
    return "\n".join(["$$" + name + ";" + ";".join(columns.split()),
                      *(";".join("" if v is None else str(v) for v in row) for row in rows)]) + "\n"


def network(load="4;1;2;3PH-'YN'", cubicle="abc", extra="", line_type=None, xnet_rows=1):
    """Grid G: bus A (source) - 2 km line - bus B with one load."""
    text = "\ufeff* a comment\n" + "".join([
        table("ElmNet", "ID(a:40) loc_name(a:40) frnom(r)", ("G", "Grid", 50), ("X", "Unused", 60)),
        table("ElmTerm", "ID(a:40) loc_name(a:40) fold_id(p) uknom(r) outserv(i)", ("A", "A", "G", KV, 0),
              ("B", "B", "G", KV, 0)),
        table("ElmXnet", "ID(a:40) loc_name(a:40) bustp(a:3) usetp(r) phiini(r) outserv(i)",
              *(("S", "Grid", "SL", 1.02, 0, 0), ("S2", "Grid 2", "SL", 1, 0, 0))[:xnet_rows]),
        table("ElmLne", "ID(a:40) loc_name(a:40) typ_id(p) dline(r) nlnum(i) outserv(i)", ("L", "line", "T", 2, 2, 0)),
        line_type or table("TypLne", "ID(a:40) loc_name(a:40) frnom(r) sline(r) rline(r) xline(r) rline0(r) xline0(r) "
                           "bline(r) bline0(r) nlnph(i)", ("T", "NA2XS", 50, ".3", "0,2", .1, .8, .4, 0, 0, 3)),
        table("StaCubic", "ID(a:40) loc_name(a:40) fold_id(p) obj_bus(i) obj_id(p) it2p1(i) it2p2(i) it2p3(i) "
              "cPhInfo(a:8)", ("c1", "c", "A", 0, "S", 0, 1, 2, "abc"), ("c2", "c", "A", 0, "L", 0, 1, 2, "abc"),
              ("c3", "c", "B", 1, "L", 0, 1, 2, "abc"), *((("c4", "c", "B", 0, "D", 0, 1, 2, cubicle),) if load else ()),
              *((("c5", "c", "B", 0, "S2", 0, 1, 2, "abc"),) if xnet_rows > 1 else ())),
        "$$ElmLod;ID(a:40);loc_name(a:40);plini(r);qlini(r);scale0(r);phtech(a:20)\n" + f"D;load;{load}\n" if load else "",
        extra])
    return text


@pytest.fixture
def convert(tmp_path):
    def run(text, **options):
        path = tmp_path / "grid.dgs"
        path.write_text(text, encoding="utf-8")
        return from_powerfactory(path, **options)
    return run


def test_parallel_line_scaling_and_decimal_commas(convert, phasors):
    net = convert(network())                                                 # 4 + j1 MVA scaled by 2, two lines
    v = phasors(net)["B"]
    expected, z = 1.02 * KV + 0j, (.2 + .1j) * 2 / 2
    for _ in range(100):
        expected = 1.02 * KV - z * np.conj((8 + 2j) / expected)
    assert abs(v[1] - expected / KV) < 1e-6
    assert net["f_hz"] == 50                                                    # the unused 60 Hz grid does not count


def test_quoted_text_vectors_and_blank_cells(tmp_path):
    path = tmp_path / "x.dgs"
    path.write_text('$$TypTow;ID(a:40);loc_name(a:40);nphas:SIZEROW(i);nphas:0(i);nphas:1(i);xy_c:0:0(r);xy_c:0:1(r);n(r)\n'
                    '1;"a;b";2;3;1;1,5;-2;\n')
    record, = read_dgs(path)["TypTow"]
    assert (record.loc_name, record.vector("nphas"), record.matrix("xy_c")) == ("a;b", [3, 1], [[1.5, -2]])
    assert record.n is None and record.number("n", 7) == 7


def test_open_switch_at_one_line_end(convert):
    switch = table("StaSwitch", "ID(a:40) fold_id(p) on_off(i)", ("s", "c3", 0))
    with pytest.warns(ConversionWarning, match="no supply"):
        net = convert(network(extra=switch))
    assert not net["asymmetric_load"].in_service.any()
    assert net["line"].in_service.all()                                         # still energised from A


@pytest.mark.parametrize("load, cubicle, pairs", [
    ("3;0;1;1PH PH-PH", "ca", {(3, 1)}), ("3;0;1;1PH PH-E", "b", {(2, 0)}), ("3;0;1;2PH PH-E", "bc", {(2, 0), (3, 0)}),
    ("3;0;1;3PH-'D'", "abc", {(1, 2), (2, 3), (3, 1)})])
def test_load_connections(convert, load, cubicle, pairs):
    order = {"ca": "2;0;2", "b": "1;1;2", "bc": "1;2;2", "abc": "0;1;2"}[cubicle]
    net = convert(network(load, cubicle).replace(f"D;0;1;2;{cubicle}", f"D;{order};{cubicle}"))
    table_ = net["asymmetric_load"]
    assert set(zip(table_.from_phase, table_.to_phase)) == pairs
    assert table_.p_mw.sum() == pytest.approx(3)


def test_unsupported_equipment_is_named(convert):
    extra = (table("ElmSvs", "ID(a:40) loc_name(a:40) outserv(i)", ("V", "SVC 1", 0))
             + "$$StaCubic;ID(a:40);fold_id(p);obj_bus(i);obj_id(p)\nc9;B;0;V\n")
    with pytest.raises(ConversionError, match="ElmSvs 'SVC 1'"):
        convert(network(extra=extra))
    convert(network(extra=extra.replace("SVC 1;0", "SVC 1;1")))              # out of service: no objection


def test_problems_are_named(convert):
    with pytest.raises(ConversionError, match="found 2: Grid, Grid 2"):
        convert(network(xnet_rows=2))
    with pytest.raises(ConversionError, match="type is missing from the export"):
        convert(network(line_type="$$TypLne;ID(a:40);loc_name(a:40)\n"))
    with pytest.raises(ConversionError, match="not a DGS file"):
        convert("hello\nworld\n")
    with pytest.raises(ConversionError, match="'abc' is not a number"):
        convert(network(load="abc;1;1;3PH-'D'"))


def transformer(h="B", l="C", vector="D;YN;5", ratings="20;0.4", tap="0;1;0"):
    """A 630 kVA transformer from B to C; ``tap`` is position, side and automatic control."""
    position, side, control = tap.split(";")
    return (f"$$ElmTerm;ID(a:40);loc_name(a:40);fold_id(p);uknom(r)\nC;C;G;0.4\n"
            "$$ElmTr2;ID(a:40);loc_name(a:40);typ_id(p);ntnum(i);nntap(i);ntrcn(i);usp_low(r);usp_up(r);t2ldc(i)\n"
            f"U;unit;K;1;{position};{control};0.99;1.01;1\n"
            "$$TypTr2;ID(a:40);loc_name(a:40);nt2ph(i);strn(r);utrn_h(r);utrn_l(r);uktr(r);pcutr(r);uk0tr(r);ur0tr(r);"
            "tr2cn_h(a:2);tr2cn_l(a:2);nt2ag(r);itapch(i);tap_side(i);dutap(r);nntap0(i);ntpmn(i);ntpmx(i)\n"
            f"K;kind;3;0.63;{ratings};6;6.3;6;1;{vector};1;{side};2.5;0;-4;4\n"
            "$$StaCubic;ID(a:40);fold_id(p);obj_bus(i);obj_id(p);it2p1(i);it2p2(i);it2p3(i);cPhInfo(a:8)\n"
            f"t1;{h};0;U;0;1;2;abc\nt2;{l};1;U;0;1;2;abcN\n"
            "$$ElmLod;ID(a:40);loc_name(a:40);plini(r);qlini(r);phtech(a:20)\nE;low;0.3;0.1;3PH PH-E\n"
            "$$StaCubic;ID(a:40);fold_id(p);obj_bus(i);obj_id(p);it2p1(i);it2p2(i);it2p3(i);cPhInfo(a:8)\n"
            "t3;C;0;E;0;1;2;abc\n")


@pytest.mark.parametrize("position, ratio", [(0, 1), (2, 1.05)])
def test_transformer_clock_impedance_and_tap(convert, phasors, position, ratio):
    net = convert(network(load=None, extra=transformer(tap=f"{position};0;0")))
    v, b = phasors(net)["C"], phasors(net)["B"]
    r, x = .01, np.sqrt(.06**2 - .01**2)
    expected = abs(b[1]) / ratio + 0j
    for _ in range(100):
        expected = abs(b[1]) / ratio - (r + 1j * x) * np.conj((.3 + .1j) / .63 / expected)
    angle = np.angle(b[1]) + np.angle(expected) - np.radians(150)
    assert abs(v[1] - abs(expected) * np.exp(1j * angle)) < 1e-4


def test_transformer_connected_the_wrong_way_round(convert, phasors):
    with pytest.warns(ConversionWarning, match="reversed"):
        net = convert(network(load=None, extra=transformer(h="C", l="B")))
    assert abs(phasors(net)["C"][1]) == pytest.approx(.99, abs=.03)
    with pytest.raises(ConversionError, match="rated 110/0.4 kV"):
        convert(network(load=None, extra=transformer(ratings="110;0.4")))


def test_automatic_low_side_tap_changer_becomes_a_control(convert):
    assert len(convert(network(load=None, extra=transformer(tap="0;1;1")))["controller"]) == 1
    with pytest.warns(ConversionWarning, match="saved taps"):
        assert len(convert(network(load=None, extra=transformer(tap="0;0;1")))["controller"]) == 0


def edit(text, table_, **values):
    """Set attributes on every record of one table, adding columns that are not there."""
    lines, inside = text.split("\n"), None
    for i, line in enumerate(lines):
        if line.startswith("$$"):
            inside = None
            if line.startswith(f"$${table_};"):
                names = [cell.split("(")[0] for cell in line.split(";")[1:]]
                inside = [names.index(name) if name in names else None for name in values]
                lines[i] = ";".join([line, *(f"{name}(r)" for name, at in zip(values, inside) if at is None)])
        elif inside is not None and line:
            cells = line.split(";")
            for at, value in zip(inside, values.values()):
                if at is None:
                    cells.append(str(value))
                else:
                    cells[at] = str(value)
            lines[i] = ";".join(cells)
    return "\n".join(lines)


def drop(text, table_, *names):
    """Remove attributes of one table, as if they had not been exported."""
    lines, keep = text.split("\n"), None
    for i, line in enumerate(lines):
        if line.startswith("$$"):
            title, *header = line.split(";")
            keep = [cell.split("(")[0] not in names for cell in header] if title == f"$${table_}" else None
            if keep:
                lines[i] = ";".join([title, *(cell for cell, kept in zip(header, keep) if kept)])
        elif keep and line:
            lines[i] = ";".join(cell for cell, kept in zip(line.split(";"), keep) if kept)
    return "\n".join(lines)


CASE = network(load=None, extra=transformer())


def test_equipment_missing_from_the_export_is_named(convert):
    with pytest.raises(ConversionError, match="does not contain: c at B"):
        convert(network().replace("c4;c;B;0;D", "c4;c;B;0;GONE"))


def test_equipment_without_a_terminal_is_reported(convert):
    extra = table("ElmSvs", "ID(a:40) loc_name(a:40) outserv(i)", ("V", "SVC 1", 0))
    with pytest.warns(ConversionWarning, match="not connected to a terminal.*SVC 1"):
        convert(network(extra=extra))
    for kind in ("ElmLodlvp", "ElmLnesec"):
        extra = table(kind, "ID(a:40) loc_name(a:40) fold_id(p) outserv(i)", ("P", "part", "L", 0))
        with pytest.raises(ConversionError, match=f"{kind} 'part'"):
            convert(network(extra=extra))


@pytest.mark.parametrize("closed", [1, 0])
def test_fuses_between_terminals_are_switches(convert, closed):
    extra = (table("ElmTerm", "ID(a:40) loc_name(a:40) fold_id(p) uknom(r)", ("C", "C", "G", KV))
             + table("RelFuse", "ID(a:40) loc_name(a:40) on_off(i)", ("F", "fuse", closed))
             + table("ElmLod", "ID(a:40) loc_name(a:40) plini(r) qlini(r) phtech(a:20)", ("E", "far", 3, 1, "3PH PH-E"))
             + table("StaCubic", "ID(a:40) fold_id(p) obj_bus(i) obj_id(p) cPhInfo(a:8)", ("f1", "B", 0, "F", "abc"),
                     ("f2", "C", 1, "F", "abc"), ("f3", "C", 0, "E", "abc")))
    loads = convert(network(load=None, extra=extra))["asymmetric_load"]
    assert loads.in_service.all() == bool(closed)


def test_open_low_voltage_breaker_with_a_neutral_wire(convert):
    """The transformer's earthed star must not bridge its own open switch."""
    tower = (table("TypCon", "ID(a:40) loc_name(a:40) rpha(r) erpha(r) diaco(r) sline(r)", ("W", "wire", .3, 4, 10, .4))
             + "$$TypTow;ID(a:40);loc_name(a:40);nphas:0(i);nphas:1(i);pcond_c:0(p);pcond_c:1(p);"
             + ";".join(f"xy_c:{i}:{j}(r)" for i in range(2) for j in range(6))
             + "\nTW;tower;3;1;W;W;0;.4;.8;8;8;8;0;;;7;;\n"
             + table("ElmTerm", "ID(a:40) loc_name(a:40) fold_id(p) uknom(r)", ("Z", "Z", "G", .4))
             + table("ElmLne", "ID(a:40) loc_name(a:40) typ_id(p) dline(r)", ("LV", "lv line", "TW", .05))
             + table("StaCubic", "ID(a:40) fold_id(p) obj_bus(i) obj_id(p) cPhInfo(a:8)", ("l1", "C", 0, "LV", "abcN"),
                     ("l2", "Z", 1, "LV", "abcN"))
             + table("StaSwitch", "ID(a:40) fold_id(p) on_off(i)", ("s", "t2", 0)))
    for text in (CASE + tower, (CASE + tower).replace("t2;C;1;U;0;1;2;abcN", "t2;C;1;U;0;1;2;abc")):
        assert not convert(text)["asymmetric_load"].in_service.any()
        assert convert(text.replace("s;t2;0", "s;t2;1"))["asymmetric_load"].in_service.all()


@pytest.mark.parametrize("unit, kind, message", [
    (dict(nntap=2), dict(tapchtype=1, dphitap=5), "phase-shifting"),
    (dict(nntap2=2), dict(itapch2=1, dutap2=5, nntap02=0), "second tap changer")])
def test_unsupported_tap_changers_off_neutral(convert, unit, kind, message):
    with pytest.raises(ConversionError, match=message):
        convert(edit(edit(CASE, "ElmTr2", **unit), "TypTr2", **kind))


def test_impedance_may_depend_on_the_tap(convert):
    text = edit(edit(CASE, "ElmTr2", nntap=2), "TypTr2", itapzdep=1, uktmn=4, uktmx=12, ukrtmn=1, ukrtmx=3)
    plain, half_way = (convert(t)["trafo1ph"] for t in (edit(CASE, "ElmTr2", nntap=2), text))
    assert (half_way.vk_percent / plain.vk_percent).unique() == pytest.approx(9 / 6)
    assert (half_way.vkr_percent / plain.vkr_percent).unique() == pytest.approx(2 / 1)


def test_similar_voltages_the_wrong_way_round(convert, phasors):
    """33/22 kV fits 22/33 kV terminals within the usual tolerance, but the other way fits exactly."""
    text = edit(network(load=None, extra=transformer(ratings="33;20", vector="YN;YN;0")).replace("C;C;G;0.4", "C;C;G;33"),
                "ElmTr2", nntap=0)
    with pytest.warns(ConversionWarning, match="reversed"):
        assert abs(phasors(convert(text))["C"][1]) == pytest.approx(1.0, abs=.05)


def test_swapped_phases_reverse_the_clock(convert, phasors):
    swapped = CASE.replace("t1;B;0;U;0;1;2;abc", "t1;B;0;U;0;2;1;abc").replace("t2;C;1;U;0;1;2;abcN", "t2;C;1;U;0;2;1;abcN")
    for text, lag in ((CASE, -150), (swapped, 150)):
        net = convert(text)
        assert np.degrees(np.angle(phasors(net)["C"][1] / phasors(net)["B"][1])) == pytest.approx(lag, abs=3)


@pytest.mark.parametrize("conductivity, resistivity", [(100, 100), (10, 1000), (0, 100)])
def test_earth_conductivity(convert, conductivity, resistivity):
    tower = (table("TypCon", "ID(a:40) loc_name(a:40) rpha(r) erpha(r) diaco(r) sline(r)", ("W", "wire", .3, 4, 10, .4))
             + "$$TypTow;ID(a:40);loc_name(a:40);gearth(r);nphas:0(i);pcond_c:0(p);"
             + ";".join(f"xy_c:0:{j}(r)" for j in range(6)) + f"\nT;tower;{conductivity};3;W;0;1;2;10;10;10\n")
    net = convert(network(line_type=tower))
    data, = net["std_types"]["matrix"].values()
    spacing = 1000 * np.array([[.004, 1, 2], [1, .004, 1], [2, 1, .004]]) / 1000
    depth = 658.87 * np.sqrt(resistivity / 50)                                # Carson's equivalent earth return
    expected = 2 * np.pi * 50 * 2e-4 * np.log(depth / spacing) / 2                   # two parallel lines
    np.testing.assert_allclose([data[f"x_{i}_ohm_per_km"] for i in (1, 2, 3)], expected, rtol=.01)


@pytest.mark.parametrize("code, cubicle, pairs", [
    (0, "0;1;2;abc", {(1, 0), (2, 0), (3, 0)}), (2, "1;1;2;", {(2, 0)}), (3, "2;1;2;", {(3, 0)}), (4, "0;1;2;ab", {(1, 2)}),
    (4, "1;2;2;", {(2, 3)})])
def test_generator_connections(convert, code, cubicle, pairs):
    extra = (table("ElmGenstat", "ID(a:40) loc_name(a:40) sgini(r) cosgini(r) phtech(i)", ("P", "PV", .5, .8, code))
             + "$$StaCubic;ID(a:40);fold_id(p);obj_bus(i);obj_id(p);it2p1(i);it2p2(i);it2p3(i);cPhInfo(a:8)\n"
             + f"g;B;0;P;{cubicle}\n")
    units = convert(network(extra=extra))["asymmetric_sgen"]
    assert set(zip(units.from_phase, units.to_phase)) == pairs
    assert (units.p_mw.sum(), units.q_mvar.sum()) == pytest.approx((.4, .3))


def test_inductance_and_capacitance_replace_missing_values(convert):
    text = drop(network(), "TypLne", "xline", "xline0", "bline", "bline0")
    with pytest.raises(ConversionError, match="xline is missing"):
        convert(text)
    omega = 2 * np.pi * 50
    text = edit(text, "TypLne", lline=.1 / omega * 1e3, lline0=.4 / omega * 1e3, cline=.3, cline0=.2, gline=2)
    data, = convert(text)["std_types"]["matrix"].values()
    x, b, g = (np.array([data[f"{q}_{i}_{u}_per_km"] for i in (1, 2, 3)]) for q, u in (("x", "ohm"), ("b", "us"), ("g", "us")))
    assert (x[0, 0] - x[0, 1], x[0, 0] + 2 * x[0, 1]) == pytest.approx((.1 / 2, .4 / 2))
    assert (b[0, 0] - b[0, 1], b[0, 0] + 2 * b[0, 1]) == pytest.approx((2 * .3 * omega, 2 * .2 * omega))
    assert g[0, 0] - g[0, 1] == pytest.approx(4)


@pytest.mark.parametrize("columns, values, q", [
    ("shtype(i) ncapa(i) ncapx(i) qtotn(r)", (2, 2, 4, 4), 2), ("shtype(i) ncapa(i) ncapx(i) qtotn(r)", (1, 1, 2, 4), -2),
    ("shtype(i) ncapa(i) qcapn(r)", (2, 3, .5), 1.5), ("shtype(i) ncapa(i) bcap(r)", (2, 1, 9), None)])
def test_shunt_steps(convert, phasors, columns, values, q):
    extra = (table("ElmShnt", "ID(a:40) loc_name(a:40) ctech(i) ushnm(r) " + columns, ("H", "bank", 2, KV, *values))
             + table("StaCubic", "ID(a:40) fold_id(p) obj_bus(i) obj_id(p) cPhInfo(a:8)", ("h", "B", 0, "H", "abcN")))
    if q is None:
        with pytest.raises(ConversionError, match="'bank': qcapn is missing"):
            convert(network(extra=extra))
        return
    net = convert(network(extra=extra))
    without = abs(phasors(convert(network()))["B"][1])
    assert abs(net["asymmetric_shunt"].q_mvar.sum()) == pytest.approx(abs(q))
    assert np.sign(abs(phasors(net)["B"][1]) - without) == np.sign(q)               # a capacitor raises the voltage


def test_missing_power_is_named(convert):
    with pytest.raises(ConversionError, match="'load': its power is missing"):
        convert(drop(network(), "ElmLod", "plini", "qlini"))


# ---- PowerFactory exports with published voltages (VeraGrid's test data) --------------------

VERAGRID = Path(__file__).resolve().parents[4] / "VeraGrid" / "src" / "tests"          # a sibling checkout
REFERENCES = VERAGRID / "ThreePhasePowerFlow" / "test_unbalanced_dgs_parser.py"
# Shunts the solver can only connect to earth: approximated when balanced, refused otherwise.
APPROXIMATE = {"ThreePhaseShuntDelta", "ThreePhaseShuntFloatingStar", "ThreePhaseShuntNeutralStar"}
REFUSED = {"TwoPhaseShuntNeutralStar", "TwoPhaseShuntFloatingStar", "TwoPhaseShuntDelta", "SinglePhaseShuntNeutralStar"}


def references():
    """(case, buses, voltages of phases A/B/C) as VeraGrid's tests state them."""
    if not REFERENCES.is_file():
        return [pytest.param("", (), (), marks=pytest.mark.skip("VeraGrid checkout not found"))]
    found = []
    for body in REFERENCES.read_text().split("\ndef ")[1:]:
        case = re.search(r"DGS/(\w+)\.dgs", body)
        values = re.findall(r"U[abc]_reference = np\.array\(\[([^\]]*)\]", body) or re.findall(
            r"voltage_[ABC]\[0\]\), ([\d.]+)", body)
        if case and len(values) == 3:
            values = [[float(v) for v in row.split(",")] for row in values]
            found.append(pytest.param(case[1], ("Load",) if len(values[0]) == 1 else ("633", "634"), values, id=case[1]))
    return found


@pytest.mark.parametrize("case, buses, expected", references())
def test_published_voltages(phasors, case, buses, expected):
    path = VERAGRID / "data" / "grids" / "DGS" / f"{case}.dgs"
    if case in REFUSED:
        with pytest.raises(ConversionError, match="not connected to earth"):
            from_powerfactory(path)
        return
    # PowerFactory solved these with the voltage-dependent loads that 3PHUPFFM lacks.
    exponent = 1 if "Current" in case or case.startswith("DD") else 2 if "Impedance" in case else 0
    voltage = abs(phasors(from_powerfactory(path), exponent))
    actual = np.transpose([voltage[bus].reindex([1, 2, 3]).fillna(0) for bus in buses])
    np.testing.assert_allclose(actual, expected, atol=3e-3 if case in APPROXIMATE else 3.5e-4)


@pytest.mark.parametrize("case, phases, expected", [
    ("AB", (1, 2), .8516), ("BC", (2, 3), .8515), ("CA", (3, 1), .8517)])
def test_phase_to_phase_transformers(phasors, case, phases, expected):
    path = VERAGRID / "data" / "grids" / "DGS" / f"DDconnection_non_auto_phases{case}.dgs"
    if not path.is_file():
        pytest.skip("VeraGrid checkout not found")
    v = phasors(from_powerfactory(path))["634"]
    assert abs(v[phases[0]] - v[phases[1]]) / 2 == pytest.approx(expected, abs=3e-4)


@pytest.mark.parametrize("case, load_mw", [("IEEE13_NoCables", 2.325), ("IEEE14_test", 259), ("IEEE30_test", 283.4)])
def test_whole_networks(case, load_mw):
    path = VERAGRID / "data" / "grids" / "DGS" / f"{case}.dgs"
    if not path.is_file():
        pytest.skip("VeraGrid checkout not found")
    report = check(from_powerfactory(path))
    assert report["solved"], report["reason"]
    assert report["load_mw"] == pytest.approx(load_mw)
