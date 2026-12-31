"""The files that hold a CYME study: the same small feeder as text export and as study XML, and real ones."""

from pathlib import Path

import numpy as np
import pytest

from networks.converter import ConversionError, check, convert, from_multiconductor

pytestmark = pytest.mark.filterwarnings("ignore::networks.converter.ConversionWarning")

# Source S - cable - N1 - breaker and overhead line - N2 - transformer - N3, with a load at N2 and N3,
# a capacitor at N3 and a regulator on a fixed tap in front of N4.
NETWORK = """[GENERAL]
CYME_VERSION=8.00

[SI]

[NODE]
FORMAT_NODE=NodeID,CoordX,CoordY,TagText
S,0,0,
N1,1,0,
N2,2,0,
FORMAT_NODE=NodeID,CoordX1,CoordY1,CoordX2,CoordY2,Width,TagText
N3,3,0,3,2,1,

[SOURCE]
FORMAT_SOURCE=SourceID,DeviceNumber,NodeID,NetworkID
grid,src,S,F1

[SOURCE EQUIVALENT]
FORMAT_SOURCEEQUIVALENT=NodeID,LoadModelName,Voltage,OperatingAngle1,OperatingAngle2,OperatingAngle3,\
PositiveSequenceResistance,PositiveSequenceReactance,ZeroSequenceResistance,ZeroSequenceReactance,\
OperatingVoltage1,OperatingVoltage2,OperatingVoltage3,ImpedanceUnit
S,DEFAULT,12.47,0,-120,120,0,0,0,0,7.199558,7.199558,7.199558,0

[UNDERGROUNDLINE SETTING]
FORMAT_UNDERGROUNDLINESETTING=SectionID,DeviceNumber,LineCableID,Length,NumberOfCableInParallel,ConnectionStatus
s1,cable,c,2000,2,0

[OVERHEADLINE SETTING]
FORMAT_OVERHEADLINESETTING=SectionID,DeviceNumber,LineCableID,Length,ConnectionStatus
s2,ohl,o,1000,0

[OVERHEAD BYPHASE SETTING]
FORMAT_OVERHEADBYPHASESETTING=SectionID,DeviceNumber,CondID_A,CondID_B,CondID_C,CondID_N,SpacingID,Length,\
ConnectionStatus,ConductorPosition,EarthResistivity
s4,byphase,w,w,w,n,p,500,0,11,100

[SECTION]
FORMAT_SECTION=SectionID,FromNodeID,ToNodeID,Phase,ZoneID
FORMAT_FEEDER=NetworkID,HeadNodeID,CoordSet
FEEDER=F1,S,1
s1,S,N1,ABC,
s2,N1,N2,ABC,
s3,N2,N3,ABC,
s4,N2,N4,ABC,

[BREAKER SETTING]
FORMAT_BREAKERSETTING=SectionID,Location,EqID,DeviceNumber,ClosedPhase,ConnectionStatus
s2,S,b,breaker,ABC,0

[TRANSFORMER SETTING]
FORMAT_TRANSFORMERSETTING=SectionID,Location,EqID,DeviceNumber,Conn,PrimTap,SecondaryTap,RgPrim,XgPrim,RgSec,XgSec,\
FromNodeID,PhaseShiftType,ConnectionStatus
s3,M,t,xfm,Y_Y,100,100,0,0,0,0,N2,0,0

[REGULATOR SETTING]
FORMAT_REGULATORSETTING=SectionID,Location,EqID,DeviceNumber,MaxBuck,MaxBoost,BandWidth,PT,SettingOption,VsetA,VsetB,\
VsetC,RsetA,RsetB,RsetC,XsetA,XsetB,XsetC,TapA,TapB,TapC,Conn,FromNodeID,ConnectionStatus
s4,S,r,reg,10,10,2,60,F,122,122,122,0,0,0,0,0,0,5,0,-3,0,N2,0

[SHUNT CAPACITOR SETTING]
FORMAT_SHUNTCAPACITORSETTING=SectionID,DeviceNumber,Location,Connection,FixedKVARA,FixedKVARB,FixedKVARC,FixedLossesA,\
FixedLossesB,FixedLossesC,SwitchedKVARA,SwitchedKVARB,SwitchedKVARC,SwitchedLossesA,SwitchedLossesB,SwitchedLossesC,\
KV,Control,CurrentClosedPhase,ConnectionStatus
s3,cap,L,Y,20,20,20,0,0,0,0,0,0,0,0,0,0.277,0,NONE,0

[DEVICETAG]
FORMAT_DEVICETAG=DeviceNumber,DeviceType,TagText
ohl,2,something, with a comma
"""

LOAD = """[GENERAL]
CYME_VERSION=8.00

[SI]

[CUSTOMER CLASS]
FORMAT_CUSTOMERCLASS=ID,IsExponentialModel,ConstantImpedanceZP,ConstantImpedanceZQ,ConstantCurrentIP,ConstantCurrentIQ
PQ,0,0,0,0,0
Z,0,100,100,0,0

[LOADS]
FORMAT_LOADS=SectionID,DeviceNumber,LoadType,Connection,Location
s2,n2load,SPOT,0,1
s3,n3load,SPOT,0,1

[CUSTOMER LOADS]
FORMAT_CUSTOMERLOADS=SectionID,DeviceNumber,LoadType,CustomerNumber,CustomerType,ConnectionStatus,Year,LoadModelID,\
ValueType,LoadPhase,Value1,Value2
s2,n2load,SPOT,1,PQ,0,2002,1,0,A,100,30
s2,n2load,SPOT,1,PQ,0,2002,1,0,B,60,20
s3,n3load,SPOT,2,Z,0,2008,1,2,ABC,80,80
"""

EQUIPMENT = """[GENERAL]
CYME_VERSION=8.00

[SI]

[CABLE]
FORMAT_CABLE=ID,R1,R0,X1,X0,B1,B0,Amps,PositiveSequenceShuntConductance,ZeroSequenceShuntConductance
c,0.2,0.6,0.1,0.3,100,100,400,0,0

[CONDUCTOR]
FORMAT_CONDUCTOR=ID,Diameter,GMR,R25,R50,Amps
w,2.35,0.95,0.1156,0.1156,730
n,1.43,0.25,0.3679,0.3679,340

[SPACING TABLE FOR LINE]
FORMAT_SPACINGTABLEFORLINE=ID,GMDPh-Ph,PosOfCond1_X,PosOfCond1_Y,PosOfCond2_X,PosOfCond2_Y,PosOfCond3_X,PosOfCond3_Y,\
PosOfNeutralCond_X,PosOfNeutralCond_Y,NBConductorsPerPhase
p,,0,8.5344,0.762,8.5344,2.1336,8.5344,1.2192,7.3152,1

[LINE]
FORMAT_LINE=ID,R1,R0,X1,X0,B1,B0,Amps,PositiveSequenceShuntConductance,ZeroSequenceShuntConductance
o,0.3,0.6,0.4,1.2,0,0,400,0,0

[REGULATOR]
FORMAT_REGULATOR=ID,Type,KVLN,Taps
r,0,7.2,32

[TRANSFORMER]
FORMAT_TRANSFORMER=ID,Type,KVA,VoltageUnit,KVLLprim,KVLLsec,Z1,Z0,XR,Conn,NoLoadLosses
t,2,1000,0,12.47,0.48,5,5,10,Y_Y,0
"""


def write(folder, network=NETWORK, load=LOAD, equipment=EQUIPMENT):
    for name, text in (("Network.txt", network), ("LOAD.TXT", load), ("equipment.txt", equipment)):
        if text is not None:
            (folder / name).write_text(text)
    return folder


def values(**items):
    return "".join(f"<{name}>{value}</{name}>" for name, value in items.items())


def section(name, start, end, *devices):
    return (f"<Section>{values(SectionID=name, OwnerID='F1', FromNodeID=start, ToNodeID=end, Phase='ABC')}"
            f"<Devices>{''.join(devices)}</Devices></Section>")


def device(tag, number, inside="", **items):
    return f"<{tag}>{values(DeviceNumber=number, ConnectionStatus='Connected', **items)}{inside}</{tag}>"


def customer_load(number, year, model, kind, *phases):
    names = kind.split("_")
    loads = "".join(f"<CustomerLoadValue><Phase>{phase}</Phase><LoadValue Type='LoadValue{kind}'>"
                    f"{values(**dict(zip(names, pair)))}</LoadValue></CustomerLoadValue>" for phase, *pair in phases)
    return (f"<CustomerLoads><CustomerLoad>{values(CustomerNumber=number, CustomerType=model, Year=year)}"
            f"<ConnectionStatus>Connected</ConnectionStatus><CustomerLoadModels><CustomerLoadModel>"
            f"{values(LoadModelID=1, LoadValueType=kind)}<CustomerLoadValues>{loads}</CustomerLoadValues>"
            "</CustomerLoadModel></CustomerLoadModels></CustomerLoad></CustomerLoads>")


def per_phase(name, *numbers):
    return {f"{name}{phase}": number for phase, number in zip("ABC", numbers)}


def study_xml():
    line = dict(PositiveSequenceShuntConductance=0, ZeroSequenceShuntConductance=0)
    source = values(
        KVLL=12.47, ImpedanceUnit="Ohms", **{f"OperatingVoltage{i}": 7.199558 for i in (1, 2, 3)}, OperatingAngle1=0,
        OperatingAngle2=-120, OperatingAngle3=120, PositiveSequenceResistance=0, PositiveSequenceReactance=0,
        ZeroSequenceResistance=0, ZeroSequenceReactance=0, NegativeSequenceResistance=0, NegativeSequenceReactance=0)
    sections = [
        section("s1", "S", "N1", device("Cable", "cable", CableID="c", Length=2000, NumberOfCableInParallel=2)),
        section("s2", "N1", "N2", device("Breaker", "breaker", DeviceID="b", Location="From", ClosedPhase="ABC"),
                device("OverheadLine", "ohl", LineID="o", Length=1000),
                device("SpotLoad", "n2load", customer_load(1, 2002, "PQ", "KW_KVAR", ("A", 100, 30), ("B", 60, 20)),
                       ConnectionConfiguration="Yg", Location="To")),
        section("s3", "N2", "N3", device(
            "Transformer", "xfm", DeviceID="t", Location="Middle", TransformerConnection="Yg_Yg", PhaseShift="0deg",
            PrimaryTapSettingPercent=100, SecondaryTapSettingPercent=100, PrimaryGroundingResistance=0,
            PrimaryGroundingReactance=0, SecondaryGroundingResistance=0, SecondaryGroundingReactance=0,
            NormalFeedingNodeID="N2"),
            device("SpotLoad", "n3load", customer_load(2, 2008, "Z", "KW_PF", ("ABC", 80, 80)),
                   ConnectionConfiguration="Yg", Location="To"),
            device("ShuntCapacitor", "cap", Location="To", ConnectionConfiguration="Yg", KVLN=.277,
                   **per_phase("FixedKVAR", 20, 20, 20), **per_phase("FixedLosses", 0, 0, 0),
                   **per_phase("SwitchedKVAR", 0, 0, 0))),
        section("s4", "N2", "N4", device(
            "Regulator", "reg", f"<ForwardSettings>{values(**per_phase('SetVoltage', 122, 122, 122))}</ForwardSettings>",
            DeviceID="r", Location="From", ConnectionConfiguration="Yg", PTRatio=60, BandWidth=2, BoostPercent=10,
            BuckPercent=10, SettingOption="FixedTap", NormalFeedingNodeID="N2", **per_phase("TapPosition", 5, 0, -3)),
            device("OverheadByPhase", "byphase", Length=500, ConductorPosition="PositionBAC", ConductorSpacingID="p",
                   NeutralConductorID1="n", NeutralConductorID2="NONE", EarthResistivity=100,
                   **per_phase("PhaseConductorID", "w", "w", "w")))]
    nodes = "".join(f"<Node><NodeID>{n}</NodeID><Connectors>{points}</Connectors></Node>" for n, points in (
        ("S", "<Point><X>0</X><Y>0</Y></Point>"),
        ("N3", "<Point><X>3</X><Y>0</Y></Point><Point><X>3</X><Y>2</Y></Point>")))
    points = [("PositionOfConductor1_C1", 0, 8.5344), ("PositionOfConductor2_C1", .762, 8.5344),
              ("PositionOfConductor3_C1", 2.1336, 8.5344), ("PositionOfConductorN1", 1.2192, 7.3152)]
    equipment = {
        "CableDB": [values(EquipmentID="c", NominalRating=400, PositiveSequenceResistance=.2,
                           PositiveSequenceReactance=.1, ZeroSequenceResistance=.6, ZeroSequenceReactance=.3,
                           PositiveSequenceShuntSusceptance=100, ZeroSequenceShuntSusceptance=100, **line)],
        "OverheadLineDB": [values(EquipmentID="o", NominalRating=400, PositiveSequenceResistance=.3,
                                  PositiveSequenceReactance=.4, ZeroSequenceResistance=.6, ZeroSequenceReactance=1.2,
                                  PositiveSequenceShuntSusceptance=0, ZeroSequenceShuntSusceptance=0, **line)],
        "ConductorDB": [values(EquipmentID=n, NominalRating=i, OutsideDiameter=d, GMR=g, ResistanceAC1=r)
                        for n, i, d, g, r in (("w", 730, 2.35, .95, .1156), ("n", 340, 1.43, .25, .3679))],
        "OverheadSpacingOfConductorDB": ["<EquipmentID>p</EquipmentID><GeometricalArrangement>" + "".join(
            f"<{n}>{values(X=x, Y=y)}</{n}>" for n, x, y in points)
            + "<NbConductorsPerPhase>1</NbConductorsPerPhase></GeometricalArrangement>"],
        "RegulatorDB": [values(EquipmentID="r", Type="SinglePhase", RatedKVLN=7.2, NumberOfTaps=32)],
        "TransformerDB": [values(EquipmentID="t", TransfoType="ThreePhase", NominalRatingKVA=1000,
                                 TransfoVoltageUnit="E_TransformerVoltageUnit_KVLL", PrimaryVoltage=12.47,
                                 SecondaryVoltage=.48, PositiveSequenceImpedancePercent=5,
                                 ZeroSequenceImpedancePercent=5, XRRatio=10, NoLoadLossesKW=0)]}
    shares = ("ConstantImpedanceZ_P", "ConstantImpedanceZ_Q", "ConstantCurrentI_P", "ConstantCurrentI_Q")
    classes = "".join(f"<ConsumerClass>{values(Name=n, IsExponentialModel=0, **dict(zip(shares, (z, z, 0, 0))))}"
                      "</ConsumerClass>" for n, z in (("PQ", 0), ("Z", 100)))
    return (
        "<Cyme><Version>7.2</Version><Networks><Network><Topos><Topo><NetworkID>F1</NetworkID><Sources><Source>"
        "<SourceNodeID>S</SourceNodeID><EquivalentSourceModels><EquivalentSourceModel><LoadModelID>1</LoadModelID>"
        f"<EquivalentSource>{source}</EquivalentSource></EquivalentSourceModel></EquivalentSourceModels></Source>"
        f"</Sources></Topo></Topos><Sections>{''.join(sections)}</Sections><Nodes>{nodes}</Nodes></Network></Networks>"
        "<Equipments><Equipments><EquipmentDBs>"
        + "".join(f"<{tag}>{item}</{tag}>" for tag, items in equipment.items() for item in items)
        + f"</EquipmentDBs></Equipments></Equipments><ConsumerClasses>{classes}</ConsumerClasses></Cyme>")


@pytest.fixture(params=["text", "xml"])
def feeder(request, tmp_path):
    if request.param == "text":
        return convert(write(tmp_path))
    (tmp_path / "study.sxst").write_text(study_xml())
    return convert(tmp_path / "study.sxst")


def test_the_small_feeder(feeder, phasors):
    """Independent hand calculation per phase, in kV and MW; the by-phase line is unloaded."""
    voltage = phasors(feeder)
    z_cable, z_line = np.array([.2 + .1j, .6 + .3j]), np.array([.3 + .4j, .6 + 1.2j])

    def matrix(z):
        return np.eye(3) * z[0] + (z[1] - z[0]) / 3

    turn = np.exp(-2j * np.pi / 3 * np.arange(3))
    source = 7.199558 * turn
    z_xfm = .05 * 12.47**2 * (1 + 10j) / np.sqrt(101)
    v2, v3 = source, source
    for _ in range(100):
        i3 = np.conj((.08 + .06j) / 3 / v3) + 1j * .06 / 3 * (.48 / np.sqrt(3) / .277) ** 2 / 7.199558**2 * v3
        i2 = np.conj(np.array([.1 + .03j, .06 + .02j, 0]) / v2)
        shunt = 1j * 100e-6 * 2 * 2 / 2
        v1 = np.linalg.solve(np.eye(3) + matrix(z_cable) * shunt, source - matrix(z_cable) @ (i2 + i3))
        v2 = v1 - matrix(z_line) @ (i2 + i3)
        v3 = v2 - z_xfm * i3
    for bus, expected in (("N1", v1), ("N2", v2), ("N3", v3)):
        np.testing.assert_allclose(voltage[bus], expected / (12.47 / np.sqrt(3)), atol=2e-5)
    # A fixed tap stays where it was saved: 5, 0 and -3 steps of 0.625 %.
    np.testing.assert_allclose(abs(voltage["N4"]) / abs(voltage["N2"]), [1.03125, 1, 1 - .01875], atol=1e-4)
    assert len(feeder["controller"]) == 0


def test_what_else_the_files_say(feeder):
    names = feeder["bus"].name.xs(0, level=1)
    place = feeder["bus_geodata"].set_axis(names[feeder["bus_geodata"].index], axis=0)
    assert place.loc["S", ["x", "y"]].tolist() == [0, 0]
    assert place.loc["N3", ["x", "y"]].tolist() == [3, 1]                  # the middle of a busbar
    load = feeder["asymmetric_load"]
    assert load.groupby("name").p_mw.sum().to_dict() == pytest.approx({"n2load": .16, "n3load": .08})


def test_both_files_give_the_same_voltages(tmp_path, phasors):
    (tmp_path / "study.sxst").write_text(study_xml())
    nets = convert(tmp_path / "study.sxst"), convert(write(tmp_path) / "Network.txt")
    first, second = (phasors(net) for net in nets)
    assert abs(first - second.reindex(first.index)).max() < 1e-9


# ---- text export ---------------------------------------------------------------------------


@pytest.mark.parametrize("change, message", [
    (dict(network=NETWORK.replace("[SI]", "[IMPERIAL]")), r"Network\.txt.*IMPERIAL.*SI"),
    (dict(load=None), "load"),
    (dict(equipment=None), "equipment"),
    (dict(network=None), "network"),
    (dict(network=NETWORK.replace("s4,N2,N4,ABC,", "s4,N2,N4,ABC,,,")), "SECTION.*s4,N2,N4,ABC,,,.*7 values for 5"),
    (dict(network=NETWORK + "\n[PHOTOVOLTAIC SETTINGS]\nFORMAT_PHOTOVOLTAICSETTING=SectionID,Location,DeviceNumber\n"
                            "s3,L,pv\n"), "'pv'.*PHOTOVOLTAIC.*not supported"),
    (dict(network=NETWORK.replace("xfm,Y_Y", "xfm,Y_Q")), "xfm.*Y_Q"),
    (dict(network=NETWORK.replace("b,breaker,ABC", "b,breaker,ABX")), "ABX"),
    (dict(network=NETWORK.replace("s2,S,b", "s2,Q,b")), "'Q'"),
    (dict(equipment=EQUIPMENT.replace("R25,", "R75,")), "R25"),
])
def test_text_exports_that_cannot_be_read(tmp_path, change, message):
    with pytest.raises(ConversionError, match=message):
        convert(write(tmp_path, **change))


def test_two_exports_in_one_folder(tmp_path):
    write(tmp_path)
    (tmp_path / "Network old.txt").write_text(NETWORK)
    (tmp_path / "notes.txt").write_text("not part of the export")
    with pytest.raises(ConversionError, match=r"Network old\.txt.*Network\.txt|Network\.txt.*Network old\.txt"):
        convert(tmp_path)


def test_one_file_with_everything_and_two_feeders(tmp_path):
    second = NETWORK[NETWORK.index("s1,S,N1"):NETWORK.index("[BREAKER")].replace(",N", ",M").replace(",S,", ",M0,")
    both = NETWORK.replace("[BREAKER", f"FEEDER=F2,M0,1\n{second.strip().replace('s', 't')}\n\n[BREAKER", 1)
    folder = write(tmp_path, network=both)
    assert check(convert(folder, network="F1"))["solved"]
    with pytest.raises(ConversionError, match="F1, F2"):
        convert(folder, network="F3")


def test_a_folder_with_text_files_is_a_cyme_export_only_without_xml(tmp_path):
    write(tmp_path)
    (tmp_path / "model.xml").write_text("<other/>")
    with pytest.raises(ConversionError, match="not a CIM file"):
        convert(tmp_path)


# ---- study XML -----------------------------------------------------------------------------


@pytest.mark.parametrize("old, new, message", [
    ("<Cyme>", "<!DOCTYPE Cyme [<!ENTITY a 'b'>]><Cyme>", "document type"),
    ("<Cyme>", "<Cyme><open>", "not readable as XML"),
    ("Cable>", "Photovoltaic>", "Photovoltaic.*not supported"),
    ("Yg_Yg", "Yg_CT", "xfm.*Yg_CT"),
    ("PositionBAC", "PositionXYZ", "PositionXYZ"),
    ("<Location>From", "<Location>Somewhere", "Somewhere"),
    ("Unit_KVLL", "Unit_KVA", "Unit_KVA"),
    ("Ohms", "PU", "in ohm"),
    ("KW_PF", "KW_X", "KW_X"),
])
def test_study_xml_that_cannot_be_read(tmp_path, old, new, message):
    text = study_xml()
    assert old in text
    (tmp_path / "study.sxst").write_text(text.replace(old, new))
    with pytest.raises(ConversionError, match=message):
        convert(tmp_path / "study.sxst")


def test_other_xml_is_not_a_study(tmp_path):
    (tmp_path / "study.sxst").write_text("<rdf/>")
    with pytest.raises(ConversionError, match="not a CYME study"):
        convert(tmp_path / "study.sxst")


# ---- real studies of the IEEE test feeders ---------------------------------------------------

# Published power-flow results in pu, by bus and phase.
IEEE13 = {
    "RG60": (1.0625, 1.0500, 1.0687), "632": (1.0210, 1.0420, 1.0174), "633": (1.0180, 1.0401, 1.0148),
    "634": (.9940, 1.0218, .9960), "645": (None, 1.0329, 1.0155), "646": (None, 1.0311, 1.0134),
    "671": (.9900, 1.0529, .9778), "680": (.9900, 1.0529, .9778), "684": (.9881, None, .9758),
    "611": (None, None, .9738), "652": (.9825, None, None), "692": (.9900, 1.0529, .9777),
    "675": (.9835, 1.0553, .9758)}


def largest_difference(net, phasors, published):
    size = abs(phasors(net))
    return max((abs(size[bus, phase] - value), bus, phase) for bus, row in published.items()
               for phase, value in enumerate(row, 1) if value is not None)


def test_the_ieee13_network_of_the_demo(phasors):
    net = from_multiconductor(Path(__file__).resolve().parents[2] / "ieee" / "ieee13.pkl")
    assert largest_difference(net, phasors, IEEE13)[0] < .001


@pytest.mark.parametrize("path, margin", [
    ("cyme-extract/autotest/input_1/IEEE13.mdb", .001),
    ("ditto/tests/data/cyme_models/13_node/Network.txt", .003)])           # has other data for cable 692-675
def test_ieee13_against_the_published_voltages(sibling, phasors, path, margin):
    net = convert(sibling(path))
    assert net["asymmetric_load"].p_mw.sum() == pytest.approx(3.466)
    assert largest_difference(net, phasors, IEEE13)[0] < margin


def test_ieee4_step_down_wye_delta(sibling, phasors):
    """Line-to-line volts behind the grounded wye - delta bank as OpenDSS solves the same circuit."""
    voltage = phasors(convert(sibling("ditto/tests/data/cyme_models/4_node/Network.txt")))
    low = voltage["3"].to_numpy() * 4160 / np.sqrt(3)
    np.testing.assert_allclose(abs(low - np.roll(low, -1)), [3897.1, 3972.7, 3875.9], atol=1.5)


def test_ieee123_from_the_access_database(sibling, phasors):
    net = convert(sibling("cyme-extract/autotest/input_2/IEEE123.mdb"))
    assert check(net)["solved"]
