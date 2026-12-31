"""The files that hold a CYME study: SQLite, Access, study XML and the ASCII export.

Each is read into the tables of CYME's own database, ``{"CYMSECTION": [row, ...], ...}``, so that
:mod:`.cyme` sees one layout. A column that a file does not state is left out of the row; asking for
it raises an IndexError, which ends as a message about the missing column.
"""

from itertools import permutations
from pathlib import Path
import sqlite3
import xml.etree.ElementTree as ElementTree

from .access import Row, read_access
from .builder import ConversionError

# Which phase hangs at which position of the pole: A, B, C, AB, AC, BA, ..., CBA.
POSITIONS = [order for n in (1, 2, 3) for order in permutations((1, 2, 3), n)]
FIXED_TAP = 2

# Transformer connection codes. The XML writes Yg for a grounded star and Y for an isolated one; the
# ASCII export writes Y and YNG ("not grounded") for the same two.
CONNECTIONS = {0: "Yg_Yg", 1: "D_Yg", 2: "D_D", 3: "Y_Y", 4: "DO_DO", 5: "YO_DO", 6: "Yg_D", 7: "D_Y", 8: "Y_D",
               9: "Yg_Y", 10: "Y_Yg"}
_XML_CONNECTIONS = {name: code for code, name in CONNECTIONS.items()}
_TEXT_CONNECTIONS = {"_".join({"Yg": "Y", "Y": "YNG"}.get(side, side) for side in name.split("_")): code
                     for code, name in CONNECTIONS.items()}
_PHASES = {"": 0, "NONE": 0, "A": 1, "B": 2, "C": 3, "AB": 4, "AC": 5, "BC": 6, "ABC": 7}
_SWITCHES = {"Switch": "CYMSWITCH", "Breaker": "CYMBREAKER", "Fuse": "CYMFUSE", "Recloser": "CYMRECLOSER",
             "Sectionalizer": "CYMSECTIONALIZER"}


def read_study(path, wanted):
    """The ``wanted`` tables of the study at ``path``, a file or the folder of an ASCII export."""
    suffix = path.suffix.lower()
    if path.is_dir() or suffix == ".txt":
        return _read_text(path)
    if suffix == ".mdb":
        return read_access(path, wanted)
    if suffix == ".sxst":
        return _read_xml(path)
    return _read_sqlite(path, wanted)


def _read_sqlite(path, wanted):
    try:
        with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            names = [name for name, in connection.execute(
                "select name from sqlite_master where type in ('table', 'view')")]
            tables = {name.upper(): connection.execute(f'select * from "{name}"').fetchall()
                      for name in names if name.upper() in wanted}
        connection.close()
        return tables
    except sqlite3.DatabaseError as exc:
        raise ConversionError(f"{path}: not a readable SQLite database ({exc})") from exc


def _code(names, value, label):
    if value not in names:
        raise ConversionError(f"{label}: {value!r} is not supported")
    return names[value]


def _phase_code(value, label):
    return _code(_PHASES, "".join(sorted(value.upper())) if value.upper() != "NONE" else "", f"{label}, phases")


class _Tables(dict):
    def add(self, table, **row):
        self.setdefault(table, []).append(Row(row))

    def place(self, table, network, section, location, row):
        """Add a device and its place on a section."""
        self.add(table, NetworkId=network, **row)
        self.add("CYMSECTIONDEVICE", NetworkId=network, SectionId=section, DeviceNumber=row["DeviceNumber"],
                 DeviceType=table, Location=location)


# ---- ASCII export -----------------------------------------------------------------------------

_ABC = "ABC"


def _letters(new, old):
    return {f"{old}{letter}": f"{new}{letter}" for letter in _ABC}


_SEQUENCE_LINE = {"ID": "EquipmentId", "R1": "PositiveSequenceResistance", "X1": "PositiveSequenceReactance",
                  "R0": "ZeroSequenceResistance", "X0": "ZeroSequenceReactance", "B1": "PosSeqShuntSusceptance",
                  "B0": "ZeroSequenceShuntSusceptance", "PositiveSequenceShuntConductance": "PosSeqShuntConductance",
                  "Amps": "NominalRating"}
_TEXT_EQUIPMENT = {
    "CABLE": ("CYMEQCABLE", _SEQUENCE_LINE),
    "LINE": ("CYMEQOVERHEADLINE", _SEQUENCE_LINE),
    "LINE UNBALANCED": ("CYMEQOVERHEADLINEUNBALANCED", {
        "ID": "EquipmentId", **{f"{own}{p.lower()}": f"{name}{p}" for p in _ABC for own, name in (
            ("R", "SelfResistance"), ("X", "SelfReactance"), ("B", "ShuntSusceptance"))},
        **_letters("NominalRating", "Amps")}),
    "CONDUCTOR": ("CYMEQCONDUCTOR", {"ID": "EquipmentId", "Amps": "NominalRating"}),
    "SPACING TABLE FOR LINE": ("CYMEQGEOMETRICALARRANGEMENT", {
        "ID": "EquipmentId", "NBConductorsPerPhase": "NbConductorsPerPhase",
        **{f"PosOf{old}_{axis}": f"{new}_{name}" for axis, name in (("X", "Horizontal"), ("Y", "Vertical"))
           for old, new in (("Cond1", "ConductorA"), ("Cond2", "ConductorB"), ("Cond3", "ConductorC"),
                            ("NeutralCond", "NeutralConductor"))}}),
    "REGULATOR": ("CYMEQREGULATOR", {"ID": "EquipmentId", "KVLN": "RatedKVLN", "Taps": "NumberOfTaps"}),
    "TRANSFORMER": ("CYMEQTRANSFORMER", {
        "ID": "EquipmentId", "KVA": "NominalRatingKVA", "KVLLprim": "PrimaryVoltageKVLL",
        "KVLLsec": "SecondaryVoltageKVLL", "Z1": "PosSeqImpedancePercent", "Z0": "ZeroSeqImpedancePercent",
        "XR": "XRRatio", "NoLoadLosses": "NoLoadLossesKW"}),
    "CUSTOMER CLASS": ("CYMCONSUMERCLASS", {
        "ID": "ConsumerClassId", **{f"{part}{letter}{axis}": f"{part}{letter}_{axis}" for axis in "PQ" for part, letter in (
            ("ConstantImpedance", "Z"), ("ConstantCurrent", "I"))}}),
}
_DEVICE = {"ConnectionStatus": "Status", "EqID": "EquipmentId", "FromNodeID": "NormalFeedingNodeId"}
_TEXT_DEVICES = {
    "OVERHEADLINE SETTING": ("CYMOVERHEADLINE", {"LineCableID": "LineId"}),
    "OVERHEADLINEUNBALANCED SETTING": ("CYMOVERHEADLINEUNBALANCED", {"LineCableID": "LineId"}),
    "UNDERGROUNDLINE SETTING": ("CYMUNDERGROUNDLINE", {"LineCableID": "CableId"}),
    "OVERHEAD BYPHASE SETTING": ("CYMOVERHEADBYPHASE", {
        **_letters("PhaseConductorId", "CondID_"), "CondID_N": "NeutralConductorId", "CondID_N1": "NeutralConductorId",
        "CondID_N2": "NeutralConductorId2", "SpacingID": "ConductorSpacingId"}),
    "REGULATOR SETTING": ("CYMREGULATOR", {
        "MaxBoost": "BoostPercent", "MaxBuck": "BuckPercent", "PT": "PTRatio", "Conn": "ConnectionConfiguration",
        **_letters("TapPosition", "Tap"), **_letters("SetVoltage", "Vset"), **_letters("Bandwidth", "BandWidth")}),
    "TRANSFORMER SETTING": ("CYMTRANSFORMER", {
        "PrimTap": "PrimaryTapSettingPercent", "SecondaryTap": "SecondaryTapSettingPercent",
        "PhaseShiftType": "PhaseShift", "RgPrim": "PrimaryGroundingResistance", "XgPrim": "PrimaryGroundingReactance",
        "RgSec": "SecondaryGroundingResistance", "XgSec": "SecondaryGroundingReactance"}),
    "SHUNT CAPACITOR SETTING": ("CYMSHUNTCAPACITOR", {
        "KV": "KVLN", "Control": "CapacitorControlType", **_letters("KVAR", "FixedKVAR"),
        **_letters("Losses", "FixedLosses")}),
    **{f"{name.upper()} SETTING": (table, {}) for name, table in _SWITCHES.items()},
}
_TEXT_LOCATIONS = {"": 0, "M": 0, "S": 1, "L": 2, "2": 0, "0": 1, "1": 2}        # middle, source side, load side
_TEXT_LOADS = {"0": 0, "Y": 0, "1": 1, "YNG": 1, "2": 2, "D": 2}


def _text_files(path):
    """The export's files. Their names are free, so they are known by their first line."""
    folder, files = path if path.is_dir() else path.parent, {}
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() == ".txt" and file.is_file():
            with file.open("rb") as stream:
                if stream.readline().strip(b"\xef\xbb\xbf \r\n").upper() == b"[GENERAL]":
                    files[file] = None
    if path.is_file() and path not in files:
        raise ConversionError(f"{path}: not a CYME text export; it does not start with [GENERAL]")
    return list(files)


def _text_sections(path):
    """``{section: [(file, line, network, {column: value})]}`` of all files together."""
    sections, home = {}, {}
    for file in _text_files(path):
        section, formats, network = None, {}, None
        raw = file.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", "replace")
        units = None
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                section, formats, network = line[1:-1].strip().upper(), {}, None
                if units is None and section != "GENERAL":
                    units = section
                    if units != "SI":
                        raise ConversionError(f"{file}: the export is in {units} units; export it in SI units")
                if section in _TEXT_EQUIPMENT or section in _TEXT_DEVICES or section in _TEXT_OTHERS:
                    if home.setdefault(section, file) != file:
                        raise ConversionError(f"[{section}] is in {home[section]} and in {file}; keep the files of one "
                                              "export in a folder of their own")
                    sections.setdefault(section, [])
                continue
            key, equals, rest = line.partition("=")
            if key.startswith("FORMAT_") and equals:
                # A section may hold several formats: the last one counts, but [SECTION] lists the
                # format of the feeders, whose rows start with FEEDER=, after its own.
                name = key[7:].upper()
                formats[name if name in ("FEEDER", "SUBSTATION", "TRANSMISSION LINE") else ""] = rest.split(",")
            elif section == "SECTION" and equals and "," not in key:
                network = rest.split(",")[0].strip()
            elif line and section in sections or line and section.endswith(("SETTING", "SETTINGS")):
                columns, cells = formats.get("", []), [cell.strip() for cell in line.split(",")]
                if len(cells) > len(columns):
                    raise ConversionError(f"{file}: [{section}] {line!r} has {len(cells)} values for {len(columns)} "
                                          "columns")
                sections.setdefault(section, []).append((network, dict(zip(columns, cells))))
    return sections


_TEXT_OTHERS = ("NODE", "SECTION", "SOURCE EQUIVALENT", "LOADS", "CUSTOMER LOADS")


def _renamed(row, *names):
    names = {old: new for part in names for old, new in part.items()}
    return {names.get(column, column): value for column, value in row.items()}


def _read_text(path):
    sections, tables = _text_sections(path), _Tables()
    for part, any_of in (("network", ("SECTION",)), ("load", ("LOADS",)),
                         ("equipment", ("TRANSFORMER", "LINE", "CONDUCTOR", "CABLE"))):
        if not any(section in sections for section in any_of):
            folder = path if path.is_dir() else path.parent
            raise ConversionError(f"{folder}: the {part} file of the CYME text export is missing. The export consists of "
                                  "a network, an equipment and a load file; keep them together in one folder")
    network_of = {}
    for network, row in sections["SECTION"]:
        name = row["SectionID"]
        network_of[name] = network
        tables.add("CYMSECTION", NetworkId=network, SectionId=name, FromNodeId=row["FromNodeID"],
                   ToNodeId=row["ToNodeID"], Phase=_phase_code(row["Phase"], f"Section {name}"))
    for _, row in sections.get("NODE", []):
        x, y = ([float(row[c]) for c in (axis, f"{axis}1", f"{axis}2") if row.get(c)] for axis in ("CoordX", "CoordY"))
        tables.add("CYMNODE", NodeId=row["NodeID"], X=sum(x) / len(x) if x else None, Y=sum(y) / len(y) if y else None)
    for _, row in sections.get("SOURCE EQUIVALENT", []):
        tables.add("CYMEQUIVALENTSOURCE", **_renamed(row, {"NodeID": "NodeId", "Voltage": "KVLL",
                                                           "LoadModelName": "LoadModelId"}))
    for section, (table, names) in _TEXT_EQUIPMENT.items():
        for _, row in sections.get(section, []):
            row = _renamed(row, names)
            if section == "REGULATOR":
                row["PhaseType"] = 1 if row["Type"] == "0" else 2
            elif section == "TRANSFORMER":
                row["PhaseType"] = 1 if row["Type"] == "1" else 2
            tables.add(table, **row)

    def network(row, label):
        if row["SectionID"] not in network_of:
            raise ConversionError(f"{label} is on section {row['SectionID']!r}, which does not exist")
        return network_of[row["SectionID"]]

    def location(row, label):
        return _code(_TEXT_LOCATIONS, row.get("Location", ""), f"{label}: location")

    for section, rows in sections.items():
        if section in _TEXT_DEVICES or section.endswith(("SETTING", "SETTINGS")):
            table, names = _TEXT_DEVICES.get(section, (section, {}))
            for _, row in rows:
                if "SectionID" not in row or "DeviceNumber" not in row:
                    continue                          # settings of a device that is listed elsewhere
                label = f"{section.removesuffix(' SETTING').capitalize()} {row['DeviceNumber']}"
                tables.place(table, network(row, label), row["SectionID"], location(row, label),
                             _text_device(table, _renamed(row, _DEVICE, names), label))
    for row in tables.get("CYMREGULATOR", []):
        width = {f"Bandwidth{letter}": row["BandWidth"] for letter in _ABC} if "BandWidth" in row else {}
        tables.add("CYMLDCSETTINGS", Forward=1, **{**row, **width})
    for _, row in sections["LOADS"]:
        label = f"Load {row['DeviceNumber']}"
        tables.place("CYMLOAD", network(row, label), row["SectionID"], location(row, label), {
            "DeviceNumber": row["DeviceNumber"], "Status": 0,
            "ConnectionConfiguration": _code(_TEXT_LOADS, row["Connection"], f"{label}: connection")})
    for _, row in sections.get("CUSTOMER LOADS", []):
        label = f"Load {row['DeviceNumber']}"
        tables.add("CYMCUSTOMERLOAD", NetworkId=network(row, label), DeviceNumber=row["DeviceNumber"],
                   CustomerNumber=row.get("CustomerNumber"), ConsumerClassId=row["CustomerType"],
                   Status=row["ConnectionStatus"], LoadYear=row.get("Year"), LoadModelId=row["LoadModelID"],
                   LoadValueType=row["ValueType"], Phase=_phase_code(row["LoadPhase"], label),
                   LoadValue1=row["Value1"], LoadValue2=row["Value2"])
    return tables


def _text_device(table, row, label):
    for column in ("ClosedPhase", "CurrentClosedPhase"):
        if column in row:
            row[column] = _phase_code(row[column], label)
    if table == "CYMTRANSFORMER":
        value = row["Conn"]
        row["TransformerConnection"] = value if value.isdigit() else _code(_TEXT_CONNECTIONS, value,
                                                                           f"{label}: connection")
    elif table == "CYMREGULATOR":
        row["SettingOption"] = FIXED_TAP if row.get("SettingOption") == "F" else None
    elif table == "CYMSHUNTCAPACITOR":
        row["ConnectionConfiguration"] = _code(_TEXT_LOADS, row["Connection"], f"{label}: connection")
        if "KVARA" not in row:                        # older versions: one value for each phase of the bank
            phases = row["Phase"]
            for letter in _ABC:
                for name in ("KVAR", "Losses"):
                    row[f"{name}{letter}"] = (float(row[name] or 0) + float(row[f"ThreePhase{name}"] or 0) / len(phases)
                                              if letter in phases else 0)
    return row


# ---- study XML --------------------------------------------------------------------------------

_XML_DEVICES = {"OverheadLine": "CYMOVERHEADLINE", "OverheadLineUnbalanced": "CYMOVERHEADLINEUNBALANCED",
                "OverheadByPhase": "CYMOVERHEADBYPHASE", "Cable": "CYMUNDERGROUNDLINE",
                "Underground": "CYMUNDERGROUNDLINE", "Regulator": "CYMREGULATOR", "Transformer": "CYMTRANSFORMER",
                "ShuntCapacitor": "CYMSHUNTCAPACITOR", "SpotLoad": "CYMLOAD", "DistributedLoad": "CYMLOAD", **_SWITCHES}
_XML_EQUIPMENT = {"CableDB": "CYMEQCABLE", "OverheadLineDB": "CYMEQOVERHEADLINE",
                  "OverheadLineUnbalancedDB": "CYMEQOVERHEADLINEUNBALANCED", "ConductorDB": "CYMEQCONDUCTOR",
                  "OverheadSpacingOfConductorDB": "CYMEQGEOMETRICALARRANGEMENT", "RegulatorDB": "CYMEQREGULATOR",
                  "TransformerDB": "CYMEQTRANSFORMER"}
_XML_NAMES = {
    "DeviceId": "EquipmentId", "NeutralConductorId1": "NeutralConductorId", "ConnectionStatus": "Status",
    **_letters("KVAR", "FixedKVAR"), **_letters("Losses", "FixedLosses"),
    **{f"SwitchedLosses{p}_KW": f"SwitchedLosses{p}" for p in _ABC},
    "OutsideDiameter": "Diameter", "ResistanceAC1": "R25", "PrimaryVoltage": "PrimaryVoltageKVLL",
    "SecondaryVoltage": "SecondaryVoltageKVLL", "PositiveSequenceImpedancePercent": "PosSeqImpedancePercent",
    "ZeroSequenceImpedancePercent": "ZeroSeqImpedancePercent",
    "PositiveSequenceShuntSusceptance": "PosSeqShuntSusceptance",
    "PositiveSequenceShuntConductance": "PosSeqShuntConductance"}
_XML_LOCATIONS = {"": 0, "Middle": 0, "From": 1, "Source": 1, "To": 2, "Load": 2}
_XML_STARS = {"Yg": 0, "Y": 1, "D": 2}
_XML_STATUS = {"Connected": 0, "Disconnected": 1}
_XML_VALUES = {"KW_KVAR": (0, "KW", "KVAR"), "KVA_PF": (1, "KVA", "PF"), "KW_PF": (2, "KW", "PF"),
               "AMP_PF": (3, "AMP", "PF")}
_XML_PLACES = {"PositionOfConductor1_C1": "ConductorA", "PositionOfConductor2_C1": "ConductorB",
               "PositionOfConductor3_C1": "ConductorC", "PositionOfConductorN1": "NeutralConductor"}
_XML_POSITIONS = {"Position" + "".join(_ABC[p - 1] for p in order): i for i, order in enumerate(POSITIONS)}


class _TreeBuilder(ElementTree.TreeBuilder):
    def doctype(self, *_):
        raise ConversionError("it has a document type declaration, which CYME studies do not use")


def _text_of(element, tag, default=""):
    return (element.findtext(tag) or default).strip()


def _columns(element):
    """The plain values below an element under the names that the database uses."""
    row = {}
    for child in element:
        if len(child) == 0:
            name = child.tag.replace("ID", "Id")
            row[_XML_NAMES.get(name, name)] = (child.text or "").strip()
    return row


def _read_xml(path):
    try:
        root = ElementTree.parse(path, ElementTree.XMLParser(target=_TreeBuilder())).getroot()
    except ElementTree.ParseError as exc:
        raise ConversionError(f"{path}: not readable as XML ({exc})") from exc
    except ConversionError as exc:
        raise ConversionError(f"{path}: {exc}") from None
    if root.tag != "Cyme":
        raise ConversionError(f"{path}: not a CYME study; its first element is {root.tag!r}")
    tables = _Tables()
    for topo in root.iter("Topo"):
        for source in topo.iter("Source"):
            for model in source.iter("EquivalentSourceModel"):
                tables.add("CYMEQUIVALENTSOURCE", NetworkId=_text_of(topo, "NetworkID"),
                           LoadModelId=_text_of(model, "LoadModelID"), NodeId=_text_of(source, "SourceNodeID"),
                           **{**_columns(model.find("EquivalentSource")),
                              "ImpedanceUnit": 0 if model.findtext("EquivalentSource/ImpedanceUnit") == "Ohms" else 1})
    for section in root.iterfind("Networks/Network/Sections/Section"):
        _xml_section(tables, section)
    for node in root.iterfind("Networks/Network/Nodes/Node"):
        x, y = ([float(p.findtext(axis)) for p in node.iterfind("Connectors/Point")] for axis in "XY")
        tables.add("CYMNODE", NodeId=_text_of(node, "NodeID"), X=sum(x) / len(x) if x else None,
                   Y=sum(y) / len(y) if y else None)
    for tag, table in _XML_EQUIPMENT.items():
        for element in root.iterfind(f"Equipments//{tag}"):
            row = _columns(element)
            label = f"Equipment {row['EquipmentId']}"
            if tag == "OverheadSpacingOfConductorDB":
                shape = element.find("GeometricalArrangement")
                if shape is None:
                    continue                          # only average distances; nothing to look up
                row.update(_columns(shape))
                for place, name in _XML_PLACES.items():
                    row[f"{name}_Horizontal"] = _text_of(shape, f"{place}/X", "0")
                    row[f"{name}_Vertical"] = _text_of(shape, f"{place}/Y", "0")
            elif tag in ("RegulatorDB", "TransformerDB"):
                kind = row["Type" if tag == "RegulatorDB" else "TransfoType"]
                row["PhaseType"] = 1 if kind == "SinglePhase" else 2
                if row.get("TransfoVoltageUnit", "_KVLL").rpartition("_")[2] != "KVLL":
                    raise ConversionError(f"{label}: voltages in {row['TransfoVoltageUnit']} are not supported")
            tables.add(table, **row)
    for element in root.iterfind("ConsumerClasses/ConsumerClass"):
        tables.add("CYMCONSUMERCLASS", ConsumerClassId=_text_of(element, "Name"), **_columns(element))
    return tables


def _xml_section(tables, section):
    network, name = _text_of(section, "OwnerID"), _text_of(section, "SectionID")
    tables.add("CYMSECTION", NetworkId=network, SectionId=name, FromNodeId=_text_of(section, "FromNodeID"),
               ToNodeId=_text_of(section, "ToNodeID"), Phase=_phase_code(_text_of(section, "Phase"), f"Section {name}"))
    for element in section.iterfind("Devices/*"):
        table, row = _XML_DEVICES.get(element.tag, element.tag), _columns(element)
        label = f"{element.tag} {row['DeviceNumber']}"
        location = _code(_XML_LOCATIONS, row.pop("Location", ""), f"{label}: location")
        row["Status"] = _code(_XML_STATUS, row.get("Status", "Connected"), f"{label}: status")
        if "ClosedPhase" in row:
            row["ClosedPhase"] = _phase_code(row["ClosedPhase"], label)
        if table in ("CYMLOAD", "CYMSHUNTCAPACITOR", "CYMREGULATOR"):
            row["ConnectionConfiguration"] = _code(_XML_STARS, row["ConnectionConfiguration"], f"{label}: connection")
        if table == "CYMOVERHEADBYPHASE":
            row["ConductorPosition"] = _code(_XML_POSITIONS, row["ConductorPosition"], f"{label}: conductor position")
        elif table == "CYMTRANSFORMER":
            row["TransformerConnection"] = _code(_XML_CONNECTIONS, row["TransformerConnection"], f"{label}: connection")
            row["PhaseShift"] = row["PhaseShift"].removesuffix("deg")
        elif table == "CYMREGULATOR":
            row["SettingOption"] = FIXED_TAP if row["SettingOption"] == "FixedTap" else None
            settings = _columns(element.find("ForwardSettings"))
            width = {f"Bandwidth{letter}": row["BandWidth"] for letter in _ABC}
            tables.add("CYMLDCSETTINGS", Forward=1, NetworkId=network, DeviceNumber=row["DeviceNumber"],
                       **{**width, **settings})
        elif table == "CYMSHUNTCAPACITOR":
            # The state of a controlled bank is not known to be in this file.
            if any(float(row.get(f"SwitchedKVAR{letter}") or 0) for letter in _ABC):
                raise ConversionError(f"{label}: switched capacitors are not supported in study XML")
            row["CapacitorControlType"] = 0
        elif table == "CYMLOAD":
            _xml_customers(tables, element, network, row["DeviceNumber"], label)
        tables.place(table, network, name, location, row)


def _xml_customers(tables, element, network, number, label):
    for customer in element.iterfind("CustomerLoads/CustomerLoad"):
        status = _code(_XML_STATUS, _text_of(customer, "ConnectionStatus", "Connected"), f"{label}: status")
        for model in customer.iterfind("CustomerLoadModels/CustomerLoadModel"):
            for item in model.iterfind("CustomerLoadValues/CustomerLoadValue"):
                value = item.find("LoadValue")
                kind, *names = _code(_XML_VALUES, value.get("Type", "").removeprefix("LoadValue"),
                                     f"{label}: load value type")
                values = {child.tag.upper(): child.text for child in value}
                if not set(names) <= values.keys():
                    raise ConversionError(f"{label}: load value holds {', '.join(values)} instead of {', '.join(names)}")
                tables.add("CYMCUSTOMERLOAD", NetworkId=network, DeviceNumber=number, Status=status,
                           CustomerNumber=_text_of(customer, "CustomerNumber"),
                           ConsumerClassId=_text_of(customer, "CustomerType"), LoadYear=_text_of(customer, "Year"),
                           LoadModelId=_text_of(model, "LoadModelID"), LoadValueType=kind,
                           Phase=_phase_code(_text_of(item, "Phase"), label),
                           LoadValue1=values[names[0]], LoadValue2=values[names[1]])
