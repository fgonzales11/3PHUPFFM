"""CYME studies: a small one written here, and the IEEE 123-node feeder against its published data."""

import sqlite3

import numpy as np
import pytest

from networks.converter import ConversionError, ConversionWarning, check, from_multiconductor
from networks.converter.builder import Builder
from networks.converter.cyme import from_cyme

pytestmark = pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")

NET = {"NetworkId": "F1"}
LN = 12.47 / np.sqrt(3)


def study():
    """Source S - cable - N1 - breaker and overhead line - N2 - transformer - N3, with loads."""
    device = dict(NET, Status=0)
    return {
        "CYMSECTION": [dict(NET, SectionId=s, FromNodeId=a, ToNodeId=b, Phase=p) for s, a, b, p in (
            ("s1", "S", "N1", 7), ("s2", "N1", "N2", 7), ("s3", "N2", "N3", 7))],
        "CYMSECTIONDEVICE": [dict(NET, SectionId=s, DeviceNumber=d, DeviceType=t, Location=x) for s, d, t, x in (
            ("s1", "cable", 1, 0), ("s2", "breaker", 8, 1), ("s2", "ohl", 2, 0), ("s3", "xfm", 5, 0),
            ("s2", "n2load", 20, 2), ("s3", "n3load", 20, 2))],
        "CYMSOURCE": [dict(NET, NodeId="S", EquipmentId="grid", OperatingVoltageA=LN, OperatingVoltageB=LN,
                           OperatingVoltageC=LN, UseSecondLevelImpedance=0)],
        "CYMEQSOURCE": [dict(EquipmentId="grid", NominalKVLL=12.47, VoltagePhaseAngle=0, ImpedanceUnit=0,
                             **{f"FirstLevel{q}{i}": v for q, v in (("R", .1), ("X", .5)) for i in "120"})],
        "CYMUNDERGROUNDLINE": [dict(device, DeviceNumber="cable", CableId="c", Length=2000, NumberOfCableInParallel=2)],
        "CYMEQCABLE": [sequence_line("c", .2, .1, .6, .3, 100)],
        "CYMOVERHEADLINE": [dict(device, DeviceNumber="ohl", LineId="o", Length=1000)],
        "CYMEQOVERHEADLINE": [sequence_line("o", .3, .4, .6, 1.2, 0)],
        "CYMBREAKER": [dict(device, DeviceNumber="breaker", ClosedPhase=7)],
        "CYMTRANSFORMER": [transformer("xfm", "t")],
        "CYMEQTRANSFORMER": [dict(EquipmentId="t", PhaseType=2, NominalRatingKVA=1000, PrimaryVoltageKVLL=12.47,
                                  SecondaryVoltageKVLL=.48, PosSeqImpedancePercent=5, ZeroSeqImpedancePercent=5,
                                  XRRatio=10, NoLoadLossesKW=0, MagnetizingCurrent=0)],
        "CYMLOAD": [dict(device, DeviceNumber=d, ConnectionConfiguration=0) for d in ("n2load", "n3load")],
        "CYMCUSTOMERLOAD": [customer("n2load", 7, 0, 300, 90), customer("n3load", 7, 1, 100, 80)],
        "CYMCONSUMERCLASSLOADMODEL": [
            dict(ConsumerClassId=k, LoadModelId=1, IsExponentialModel=0, ConstantImpedanceZ_P=z,
                 ConstantImpedanceZ_Q=z, ConstantCurrentI_P=0, ConstantCurrentI_Q=0) for k, z in (("PQ", 0), ("Z", 100))],
    }


def sequence_line(name, r1, x1, r0, x0, b):
    return dict(EquipmentId=name, NominalRating=400, PositiveSequenceResistance=r1, PositiveSequenceReactance=x1,
                ZeroSequenceResistance=r0, ZeroSequenceReactance=x0, PosSeqShuntSusceptance=b,
                ZeroSequenceShuntSusceptance=b, PosSeqShuntConductance=0, ZeroSequenceShuntConductance=0)


def transformer(name, equipment, code=0, **values):
    return dict(NET, DeviceNumber=name, EquipmentId=equipment, TransformerConnection=code, Status=0, PhaseShift=0,
                NormalFeedingNodeId="", PrimaryTapSettingPercent=100, SecondaryTapSettingPercent=100,
                PrimaryGroundingResistance=0, PrimaryGroundingReactance=0, SecondaryGroundingResistance=0,
                SecondaryGroundingReactance=0) | values


def customer(device, phase, kind, first, second, model="PQ"):
    return dict(NET, DeviceNumber=device, Phase=phase, LoadValueType=kind, LoadValue1=first, LoadValue2=second,
                ConsumerClassId=model, LoadModelId=1, Status=0)


def add_device(tables, table, section, kind, location, row):
    tables.setdefault(table, []).append(row)
    tables["CYMSECTIONDEVICE"].append(dict(NET, SectionId=section, DeviceNumber=row["DeviceNumber"], DeviceType=kind,
                                           Location=location))


def regulator(tables, resistance=0):
    letters = {f"{k}{p}": v for k, v in (("SetVoltage", 122), ("Bandwidth", 2), ("Rset", resistance), ("Xset", 0))
               for p in "ABC"}
    add_device(tables, "CYMREGULATOR", "s2", 4, 1, dict(
        NET, DeviceNumber="reg", EquipmentId="r", ConnectionConfiguration=0, PTRatio=60, BoostPercent=10, BuckPercent=10,
        TapPositionA=3, TapPositionB=0, TapPositionC=-2, Status=0))
    tables["CYMEQREGULATOR"] = [dict(EquipmentId="r", PhaseType=1, RatedKVLN=7.2, NumberOfTaps=32)]
    tables["CYMLDCSETTINGS"] = [dict(NET, DeviceNumber="reg", Forward=1, **letters)]


@pytest.fixture
def convert(tmp_path):
    def run(tables, **options):
        path = tmp_path / "study.db"
        path.unlink(missing_ok=True)
        with sqlite3.connect(path) as connection:
            for table, rows in tables.items():
                columns = list(dict.fromkeys(key for row in rows for key in row))
                connection.execute(f"create table {table} ({','.join(columns)})")
                connection.executemany(f"insert into {table} values ({','.join('?' * len(columns))})",
                                       [[row.get(c) for c in columns] for row in rows])
        connection.close()
        return from_cyme(path, **options)
    return run


def test_devices_with_unlisted_type_numbers_are_found_by_table(convert, phasors):
    voltage = phasors(convert(study()))
    # Independent per-phase hand calculation of the same chain, in kV and MW.
    source, v2, v3 = 12.47, 12.47 + 0j, 12.47 + 0j
    z_cable, z_line, z_xfm = (.2 + .1j) * 2 / 2, .3 + .4j, .05 * 12.47**2 * (1 + 10j) / np.sqrt(101)
    s2, s3, half = .3 + .09j, .1 * (.8 + .6j), 1j * 100e-6 * 2 * 2 / 2
    for _ in range(100):
        i3, i2 = np.conj(s3 / v3), np.conj(s2 / v2)
        v1 = (source - z_cable * (i2 + i3)) / (1 + z_cable * half)
        v2 = v1 - z_line * (i2 + i3)
        v3 = v2 - z_xfm * i3
    for bus, expected in (("N1", v1), ("N2", v2), ("N3", v3)):
        assert abs(voltage[bus, 1] - expected / 12.47) < 1e-5


@pytest.mark.parametrize("change, message", [
    (lambda t: t["CYMSECTIONDEVICE"].append(dict(NET, SectionId="s2", DeviceNumber="gen", DeviceType=37, Location=2)),
     "gen.*37.*not supported"),
    (lambda t: t["CYMSOURCE"].append(dict(t["CYMSOURCE"][0], NodeId="N3")), "one source but found 2"),
    (lambda t: t["CYMTRANSFORMER"][0].update(TransformerConnection=12), "connection code 12"),
    (lambda t: t["CYMTRANSFORMER"][0].update(PrimaryGroundingResistance=5), "grounding impedance"),
    (lambda t: t["CYMCUSTOMERLOAD"][1].update(LoadValue2=0), "power factor"),
    (lambda t: t["CYMEQCABLE"][0].update(EquipmentId="d"), "'c' is not in CYMEQCABLE"),
    (lambda t: t["CYMEQSOURCE"][0].update(ImpedanceUnit=1), "in ohm"),
    (lambda t: t["CYMSECTION"][2].pop("Phase"), "phase code None"),
])
def test_problems_are_named(convert, change, message):
    tables = study()
    change(tables)
    with pytest.raises(ConversionError, match=message):
        convert(tables)


def test_not_a_study(tmp_path, convert):
    (tmp_path / "text.db").write_text("not a database, but long enough to have a header" * 20)
    with pytest.raises(ConversionError, match="SQLite"):
        from_cyme(tmp_path / "text.db")
    with pytest.raises(ConversionError, match="no CYME sections"):
        convert({"OTHER": [{"a": 1}]})


def test_one_feeder_of_several_can_be_chosen(convert):
    tables = study()
    for table, rows in list(tables.items()):
        if rows and "NetworkId" in rows[0]:
            tables[table] = rows + [dict(row, NetworkId="F2") for row in rows]
    with pytest.raises(ConversionError, match="one source but found 2"):
        convert(tables)
    net = convert(tables, network="F2")
    assert net["asymmetric_load"].p_mw.sum() == pytest.approx(.38)
    with pytest.raises(ConversionError, match="F1, F2"):
        convert(tables, network="F3")


@pytest.mark.parametrize("kind, first, second, expected", [
    (0, 90, 30, (90, 30)), (1, 100, 80, (80, 60)), (2, 80, 80, (80, 60)), (2, 80, -80, (80, -60)),
    (3, 10, 100, (10 * 3 * LN, 0))])
def test_load_values(convert, kind, first, second, expected):
    tables = study()
    tables["CYMCUSTOMERLOAD"] = [customer("n2load", 7, kind, first, second)]
    load = convert(tables)["asymmetric_load"]
    assert (load.p_mw.sum() * 1000, load.q_mvar.sum() * 1000) == pytest.approx(expected)


def test_delta_and_single_phase_loads(convert):
    tables = study()
    tables["CYMLOAD"][0]["ConnectionConfiguration"] = 2
    tables["CYMCUSTOMERLOAD"] = [customer("n2load", 3, 0, 30, 9), customer("n3load", 2, 0, 20, 5, "Z")]
    with pytest.warns(ConversionWarning, match=r"0\.02 MW of voltage-dependent load"):
        load = convert(tables)["asymmetric_load"]
    assert load[["from_phase", "to_phase"]].values.tolist() == [[3, 1], [2, 0]]
    assert load.p_mw.tolist() == pytest.approx([.03, .02])


def test_a_load_in_the_middle_of_a_line_is_shared_between_its_ends(convert):
    tables = study()
    tables["CYMSECTIONDEVICE"][4]["Location"] = 0
    net = convert(tables)
    load = net["asymmetric_load"][net["asymmetric_load"].name == "n2load"]
    by_bus = load.groupby("bus").p_mw.sum()
    assert dict(zip(net["bus"].name.xs(0, level=1)[by_bus.index], by_bus)) == pytest.approx({"N1": .15, "N2": .15})


def test_open_breaker_cuts_the_supply(convert):
    tables = study()
    tables["CYMBREAKER"][0]["ClosedPhase"] = 0
    with pytest.warns(ConversionWarning, match="has no supply"):
        net = convert(tables)
    assert not net["asymmetric_load"].in_service.any()


def test_a_transformer_may_be_drawn_from_its_secondary(convert, phasors):
    tables = study()
    forward = convert(tables)
    tables["CYMSECTION"][2].update(FromNodeId="N3", ToNodeId="N2")
    tables["CYMSECTIONDEVICE"][5]["Location"] = 1
    backward = convert(tables)
    np.testing.assert_allclose(phasors(backward)["N3"], phasors(forward)["N3"], atol=1e-9)


def test_delta_wye_transformer_lags_by_thirty_degrees(convert, phasors):
    tables = study()
    tables["CYMTRANSFORMER"] = [transformer("xfm", "t", 1)]
    tables["CYMCUSTOMERLOAD"] = [customer("n3load", 7, 0, 1, 0)]
    assert np.degrees(np.angle(phasors(convert(tables))["N3", 1])) == pytest.approx(-30, abs=.05)


CONNECTIONS = {0: ("yn", "yn"), 1: ("d", "yn"), 2: ("d", "d"), 3: ("y", "y"), 6: ("yn", "d"), 7: ("d", "y"),
               8: ("y", "d"), 9: ("yn", "y"), 10: ("y", "yn")}


@pytest.mark.parametrize("code, expected", CONNECTIONS.items())
def test_transformer_connection_codes(convert, monkeypatch, code, expected):
    """Codes 0 and 3 are Yg_Yg and Y_Y where one study is at hand as database and as XML."""
    seen = []
    build = Builder.transformer
    monkeypatch.setattr(Builder, "transformer", lambda *args, **kwargs: seen.append(args[4:6]) or build(*args, **kwargs))
    tables = study()
    tables["CYMTRANSFORMER"] = [transformer("xfm", "t", code)]
    convert(tables)
    assert seen == [expected]


def test_capacitor_rating_is_moved_to_the_bus_voltage(convert):
    tables = study()
    capacitor = dict(NET, DeviceNumber="cap", ConnectionConfiguration=0, KVLN=7.6, CapacitorControlType=0, Status=0,
                     CurrentClosedPhase="", **{f"KVAR{p}": 100 for p in "ABC"}, **{f"Losses{p}": 0 for p in "ABC"})
    add_device(tables, "CYMSHUNTCAPACITOR", "s2", 17, 2, capacitor)
    np.testing.assert_allclose(convert(tables)["asymmetric_shunt"].q_mvar, .1 * (LN / 7.6) ** 2)


def test_regulator_moves_its_taps_into_the_band(convert, phasors):
    tables = study()
    regulator(tables)
    net = convert(tables)
    assert len(net["controller"]) == 1
    per_unit = 60 / (1000 * LN)
    for value in abs(phasors(net, control=True)["s2:2"]):
        assert 121 * per_unit <= value <= 123 * per_unit


@pytest.mark.parametrize("feeding", ["given", "", "absent"])
@pytest.mark.parametrize("resistance", [0, 3])
def test_a_regulator_may_be_drawn_against_the_flow(convert, phasors, feeding, resistance):
    results = []
    for reverse in (False, True):
        tables = study()
        regulator(tables, resistance)
        device = tables["CYMREGULATOR"][0]
        name = device["DeviceNumber"]
        section = next(row for row in tables["CYMSECTIONDEVICE"] if row["DeviceNumber"] == name)["SectionId"]
        row = next(row for row in tables["CYMSECTION"] if row["SectionId"] == section)
        if feeding != "absent":
            device["NormalFeedingNodeId"] = row["FromNodeId"] if feeding == "given" else ""
        if reverse:
            row.update(FromNodeId=row["ToNodeId"], ToNodeId=row["FromNodeId"])
            for item in tables["CYMSECTIONDEVICE"]:
                if item["SectionId"] == section and item["Location"] in (1, 2):
                    item["Location"] = 3 - item["Location"]
        results.append(abs(phasors(convert(tables))).loc[["N1", "N2", "N3"]])
    np.testing.assert_allclose(*results, atol=1e-6)


@pytest.mark.parametrize("column, option", [("LoadModelId", "load_model"), ("LoadYear", "load_year")])
def test_alternative_loads_are_not_added_up(convert, column, option):
    tables = study()
    tables["CYMCUSTOMERLOAD"] = [dict(row, **{column: value}, LoadValue1=value * 100, LoadValueType=0, LoadValue2=0)
                                 for value in (1, 2) for row in tables["CYMCUSTOMERLOAD"]]
    with pytest.raises(ConversionError, match=f"{column} 1, 2; choose one with {option}"):
        convert(tables)
    assert convert(tables, **{option: "2"})["asymmetric_load"].p_mw.sum() == pytest.approx(.4)
    with pytest.raises(ConversionError, match="choose one"):
        convert(tables, **{option: 3})


def test_loads_of_different_years_for_different_customers_belong_together(convert):
    tables = study()
    for row, year in zip(tables["CYMCUSTOMERLOAD"], (2002, 2008)):
        row["LoadYear"] = year
    assert convert(tables)["asymmetric_load"].p_mw.sum() == pytest.approx(.38)


def test_the_case_of_the_column_names_does_not_matter(convert, phasors):
    tables = study()
    regulator(tables)
    lower = {table: [{column.lower(): value for column, value in row.items()} for row in rows]
             for table, rows in tables.items()}
    expected = phasors(convert(tables))
    assert abs(phasors(convert(lower)) - expected).max() < 1e-9


def test_loads_on_phases_that_their_section_lacks_are_left_out_loudly(convert):
    tables = study()
    tables["CYMSECTION"].append(dict(NET, SectionId="s4", FromNodeId="N2", ToNodeId="N4", Phase=2))
    add_device(tables, "CYMLOAD", "s4", 20, 2, dict(NET, DeviceNumber="lateral", ConnectionConfiguration=0, Status=0))
    tables["CYMCUSTOMERLOAD"] += [customer("lateral", phase, 0, power, 1) for phase, power in ((1, 14), (2, 20), (3, 0))]
    with pytest.warns(ConversionWarning, match=r"14 kW.*phases that their section does not have.*lateral") as record:
        load = convert(tables)["asymmetric_load"]
    assert load[load.name == "lateral"][["from_phase", "p_mw"]].values.tolist() == [[2, .02]]
    assert sum("does not have" in str(item.message) for item in record) == 1


def test_a_fixed_tap_is_kept(convert):
    tables = study()
    regulator(tables)
    tables["CYMREGULATOR"][0]["SettingOption"] = 2
    with pytest.warns(ConversionWarning, match="fixed tap.*reg"):
        assert len(convert(tables)["controller"]) == 0


def test_line_drop_compensation_keeps_the_saved_taps(convert, phasors):
    tables = study()
    regulator(tables, resistance=3)
    with pytest.warns(ConversionWarning, match="line-drop compensation"):
        net = convert(tables)
    assert len(net["controller"]) == 0
    voltage = abs(phasors(net))
    ratio = voltage["s2:2"] / voltage["N1"]
    np.testing.assert_allclose(ratio, [1 + 3 * .00625, 1, 1 - 2 * .00625], atol=1e-4)


def test_source_impedance_is_optional(convert, phasors):
    held, behind = convert(study()), convert(study(), source_impedance=True)
    assert abs(phasors(held)["S", 1]) == pytest.approx(1, abs=1e-6)
    assert abs(phasors(behind)["S", 1]) < .9999


# ---- IEEE 123 nodes: a real CYME study against the published network ---------------------

TAPS = {"reg1a_1": 7, "reg1a_2": 7, "reg1a_3": 7, "reg2a_1": -1, "reg3a_1": 0, "reg3c_3": -1, "reg4a_1": 8,
        "reg4b_2": 1, "reg4c_3": 5}


@pytest.fixture
def ieee123(sibling):
    return from_cyme(sibling("multiconductor/tutorials/CYMEDB-IEEE123.db"))


def test_ieee123_is_an_unbalanced_feeder(ieee123):
    load = ieee123["asymmetric_load"]
    assert (load.p_mw.sum(), load.q_mvar.sum()) == pytest.approx((3.49, 1.92))
    assert ieee123["asymmetric_shunt"].q_mvar.sum() == pytest.approx(.75 * (4.16 / np.sqrt(3) / 2.4) ** 2)
    assert load.groupby("from_phase").p_mw.sum().tolist() == pytest.approx([1.42, .915, 1.155])      # as published
    report = check(ieee123)
    assert report["solved"]
    assert (report["buses"], report["partial_buses"]) == (221, 117)
    assert report["unbalance_percent"] == pytest.approx(1.08, abs=.01)


def test_ieee123_voltages_match_the_reference(ieee123, phasors, sibling):
    """The bundled reference has PV, ZIP loads, other taps and two other line lengths; align those."""
    ref = from_multiconductor(sibling("multiconductor/multiconductor/addons/ieee/ieee123.pkl"))
    ref["asymmetric_sgen"]["in_service"] = False
    for name, tap in TAPS.items():
        ref["trafo1ph"].loc[ref["trafo1ph"].index[ref["trafo1ph"].name == name][1], "vn_kv"] = 2.401777 * (1 + tap * .00625)
    names = ref["bus"].name.groupby(level=0).first().astype(str)
    ends = [{names[a], names[b]} for a, b in zip(ref["line"].from_bus, ref["line"].to_bus)]
    for pair, factor in (({"80", "81"}, 475 / 175), ({"89", "90"}, 225 / 250)):
        ref["line"].loc[[end == pair for end in ends], "length_km"] *= factor
    ours, theirs = phasors(ieee123), phasors(ref)
    theirs.index = theirs.index.set_levels(theirs.index.levels[0].astype(str), level=0)
    # The reference has a wye - wye bank at 610; published, and in CYME, is delta - delta.
    common = [key for key in ours.keys().intersection(theirs.keys()) if key[0] != "610"]
    assert len(common) == 259
    assert max(abs(ours[key] - theirs[key]) for key in common) < 1e-3
