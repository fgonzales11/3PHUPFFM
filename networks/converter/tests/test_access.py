"""The Access reader: a small database written here page by page, and a real one against its SQLite copy."""

import sqlite3
import struct

import pytest

from networks.converter import ConversionError
from networks.converter.access import Row, read_access

PAGE = 4096
BOOL, INT, DOUBLE, TEXT, MEMO = 1, 4, 7, 10, 12
SIZE = {BOOL: 0, INT: 4, DOUBLE: 8}


def pointer(row, page):
    return bytes([row]) + page.to_bytes(3, "little")


def record(columns, values, stored=None):
    """One row; ``stored`` columns are kept when the table got the rest later."""
    columns = columns[:stored] if stored else columns
    fixed, places, variable, mask = b"", [], b"", 0
    count = len(columns)
    fixed_size = sum(SIZE.get(kind, 0) for _, kind in columns)
    for i, (name, kind) in enumerate(columns):
        value = values.get(name)
        if kind in SIZE:
            blank = b"\0" * SIZE[kind]
            fixed += b"" if kind == BOOL else blank if value is None else struct.pack("<i" if kind == INT else "<d", value)
        else:
            places.append(2 + fixed_size + len(variable))
            if value is not None:
                variable += value if isinstance(value, bytes) else value.encode("utf-16-le")
        if value is not None and value is not False:
            mask |= 1 << i
    places.append(2 + fixed_size + len(variable))
    row = struct.pack("<H", count) + fixed + variable + b"".join(struct.pack("<H", p) for p in reversed(places))
    return row + struct.pack("<H", len(places) - 1) + mask.to_bytes((count + 7) // 8, "little")


def data_page(owner, rows):
    """``rows``: bytes, or (bytes, flags) with 0x8000 for a deleted and 0x4000 for a moved row."""
    page, end, offsets = bytearray(PAGE), PAGE, []
    for row in rows:
        body, flags = row if isinstance(row, tuple) else (row, 0)
        end -= len(body)
        page[end:end + len(body)] = body
        offsets.append(end | flags)
    page[0:2] = b"\x01\x01"
    struct.pack_into("<I", page, 4, owner)
    struct.pack_into("<H", page, 12, len(rows))
    struct.pack_into(f"<{len(rows)}H", page, 14, *offsets)
    return bytes(page)


def definition(columns, map_page, map_row, split=None):
    """A table definition; ``split`` = (length of the first part, page of the rest)."""
    body = bytearray(63)
    struct.pack_into("<I", body, 16, 0)
    struct.pack_into("<HHH", body, 41, len(columns), sum(k not in SIZE for _, k in columns), len(columns))
    body[55:59] = pointer(map_row, map_page)
    fixed = variable = 0
    for i, (_, kind) in enumerate(columns):
        column = bytearray(25)
        column[0] = kind
        struct.pack_into("<HHH", column, 5, i, variable, i)
        column[15] = 0x01 if kind in SIZE else 0
        struct.pack_into("<HH", column, 21, fixed, SIZE.get(kind, 100))
        fixed, variable = fixed + SIZE.get(kind, 0), variable + (kind not in SIZE)
        body += column
    for name, _ in columns:
        encoded = name.encode("utf-16-le")
        body += struct.pack("<H", len(encoded)) + encoded
    struct.pack_into("<I", body, 8, len(body))
    body[0:2] = b"\x02\x01"
    if split is None:
        return [bytes(body).ljust(PAGE, b"\0")]
    first, page = split
    struct.pack_into("<I", body, 4, page)
    # A page is full in a real file, so the first part has to end at the page's end.
    assert len(body) > PAGE and first == PAGE
    return [bytes(body[:PAGE]), (b"\x02\x01\0\0\0\0\0\0" + bytes(body[PAGE:])).ljust(PAGE, b"\0")]


def inline_map(*pages):
    bits = bytearray(64)
    for page in pages:
        bits[page // 8] |= 1 << page % 8
    return b"\0" + struct.pack("<I", 0) + bytes(bits)


CATALOG = [("Id", INT), ("Name", TEXT), ("Type", INT)]
COLUMNS = [("Name", TEXT), ("Count", INT), ("On", BOOL), ("Note", TEXT), ("Size", DOUBLE)]


def database(path, rows, *, columns=COLUMNS, version=1, key=0, extra=(), used=(6,), kind=1):
    header = bytearray(PAGE)
    header[:20] = b"\0\x01\0\0Standard Jet DB\0"
    header[20] = version
    # The header is stored RC4-encrypted; a plain database has this as the cipher of zeros.
    from networks.converter.access import _HEADER_KEY, _rc4
    header[0x18:0x18 + 128] = _rc4(_HEADER_KEY, bytes(0x26) + struct.pack("<I", key) + bytes(128 - 0x2a))
    split = len(definition(columns, 3, 1)[0]) > PAGE
    table = definition(columns, 3, 1, (PAGE, 7) if split else None)
    pages = [bytes(header), bytes(PAGE), *definition(CATALOG, 3, 0),
             data_page(1, [inline_map(4), inline_map(*used)]),
             data_page(2, [record(CATALOG, {"Id": 5, "Name": "CYMTHING", "Type": kind}),
                           record(CATALOG, {"Id": 2, "Name": "MSysObjects", "Type": 1})]),
             table[0], data_page(5, rows), *(table[1:] or [bytes(PAGE)]), *extra]
    path.write_bytes(b"".join(pages))
    return path


def test_values_of_every_kind(tmp_path):
    rows = [record(COLUMNS, {"Name": "F 1", "Count": -7, "On": True, "Size": 2.5}),
            record(COLUMNS, {"Name": "", "On": False, "Note": "é\u20ac"})]
    first, second = read_access(database(tmp_path / "a.mdb", rows), {"CYMTHING"})["CYMTHING"]
    assert dict(first) == {"Name": "F 1", "Count": -7, "On": 1, "Note": None, "Size": 2.5}
    assert dict(second) == {"Name": "", "Count": None, "On": 0, "Note": "é\u20ac", "Size": None}
    with pytest.raises(IndexError, match="Absent"):          # as sqlite3.Row does
        first["Absent"]


def test_compressed_text(tmp_path):
    # FF FE marks one byte per character; a zero byte switches to two bytes and back.
    packed = b"\xff\xfeab\0" + "\u20ac".encode("utf-16-le") + b"\0c"
    row, = read_access(database(tmp_path / "a.mdb", [record(COLUMNS, {"Name": packed})]), {"CYMTHING"})["CYMTHING"]
    assert row["Name"] == "ab\u20acc"


def test_deleted_moved_and_older_rows(tmp_path):
    row = {name: record(COLUMNS, {"Name": name, "Count": 1}) for name in ("kept", "deleted", "moved")}
    older = record(COLUMNS, {"Name": "older", "Count": 2}, stored=2)         # before the other columns were added
    # A moved row leaves a pointer to its new place, where it is flagged so that a scan passes over it.
    path = database(tmp_path / "a.mdb", [row["kept"], (row["deleted"], 0x8000), (pointer(3, 6), 0x4000),
                                         (row["moved"], 0x8000), older])
    found = read_access(path, {"CYMTHING"})["CYMTHING"]
    assert [r["Name"] for r in found] == ["kept", "moved", "older"]
    assert (found[2]["Size"], found[2]["On"]) == (None, 0)


def test_only_pages_in_use_are_read(tmp_path):
    stale = data_page(5, [record(COLUMNS, {"Name": "stale"})])              # freed, but never overwritten
    path = database(tmp_path / "a.mdb", [record(COLUMNS, {"Name": "now"})], extra=[stale])
    assert [r["Name"] for r in read_access(path, {"CYMTHING"})["CYMTHING"]] == ["now"]


def test_a_definition_over_two_pages(tmp_path):
    columns = [(f"Column with quite a long name {i}", INT) for i in range(60)]
    path = database(tmp_path / "a.mdb", [record(columns, {columns[59][0]: 42})], columns=columns)
    assert read_access(path, {"CYMTHING"})["CYMTHING"][0][columns[59][0]] == 42


def test_long_text_columns_are_left_out(tmp_path):
    columns = [("Name", TEXT), ("Story", MEMO)]
    path = database(tmp_path / "a.mdb", [record(columns, {"Name": "a", "Story": bytes(12)})], columns=columns)
    assert dict(read_access(path, {"CYMTHING"})["CYMTHING"][0]) == {"Name": "a"}


def test_only_wanted_tables(tmp_path):
    assert read_access(database(tmp_path / "a.mdb", []), {"OTHER"}) == {}


def test_a_linked_table_is_refused(tmp_path):
    with pytest.raises(ConversionError, match="CYMTHING.*another database"):
        read_access(database(tmp_path / "a.mdb", [], kind=6), {"CYMTHING"})


@pytest.mark.parametrize("change, message", [
    (dict(version=0), "Access 97"), (dict(key=1234), "encrypted")])
def test_unsupported_databases(tmp_path, change, message):
    with pytest.raises(ConversionError, match=message):
        read_access(database(tmp_path / "a.mdb", [], **change), {"CYMTHING"})


def test_broken_files(tmp_path):
    (tmp_path / "a.mdb").write_text("something else")
    with pytest.raises(ConversionError, match="not an Access database"):
        read_access(tmp_path / "a.mdb", {"CYMTHING"})
    whole = database(tmp_path / "b.mdb", [record(COLUMNS, {"Name": "a"})]).read_bytes()
    for damaged in (whole[:5 * PAGE], whole[:6 * PAGE] + b"\xff" * PAGE):
        (tmp_path / "a.mdb").write_bytes(damaged)
        with pytest.raises(ConversionError, match="damaged"):
            read_access(tmp_path / "a.mdb", {"CYMTHING"})


def test_a_real_study_against_its_sqlite_copy(sibling):
    tables = read_access(sibling("cyme-extract/autotest/input_2/IEEE123.mdb"),
                         {"CYMSECTION", "CYMNODE", "CYMEQCONDUCTOR"})
    other = sibling("multiconductor/tutorials/CYMEDB-IEEE123.db")
    with sqlite3.connect(f"{other.as_uri()}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        sections = {row["SectionId"]: row for row in connection.execute("select * from CYMSECTION")}
        wires = {row["EquipmentId"]: row for row in connection.execute("select * from CYMEQCONDUCTOR")}
    # Two versions of one study: a few sections were redrawn in between.
    shared = [row for row in tables["CYMSECTION"] if row["SectionId"] in sections]
    ends = ("FromNodeId", "ToNodeId", "Phase")
    same = sum([row[c] for c in ends] == [sections[row["SectionId"]][c] for c in ends] for row in shared)
    assert len(shared) > 200 and same > .98 * len(shared)
    assert len(tables["CYMEQCONDUCTOR"]) == len(wires) == 10
    for row in tables["CYMEQCONDUCTOR"]:
        assert row["GMR"] == pytest.approx(wires[row["EquipmentId"]]["GMR"])


def test_a_row_finds_its_columns_in_any_case():
    """As sqlite3.Row does: some CYME versions write "status" in one table and "Status" in the next."""
    row = Row(status=1, Length=2)
    assert row["Status"] == row["STATUS"] == row["status"] == 1
    with pytest.raises(IndexError, match="Width"):
        row["Width"]
