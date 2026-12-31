"""Read tables from Microsoft Access databases (Jet 4, the .mdb of Access 2000 to 2003) without a driver.

A database is a row of 4,096-byte pages. A table has a definition page with its columns, a
map of the pages in use and data pages with the rows. Numbers are little endian.
"""

from pathlib import Path
import struct

from .builder import ConversionError

_PAGE = 4096
_HEADER_KEY = bytes.fromhex("c7da396b")               # the header of every file is stored encrypted with this
_BOOLEAN, _TEXT = 1, 10
_FIXED = {2: "<B", 3: "<h", 4: "<i", 5: "<q", 6: "<f", 7: "<d", 8: "<d", 19: "<q"}
_CATALOG = 2                                          # page of MSysObjects, the list of all tables


class Row(dict):
    """A table row that finds columns in any case and reports a missing one as sqlite3.Row does."""

    def __missing__(self, column):
        for name, value in self.items():
            if name.lower() == column.lower():
                self[column] = value                   # the next look-up finds it at once
                return value
        raise IndexError(f"No item with that key: {column}")


def read_access(path, wanted):
    """The rows of the ``wanted`` tables (upper-case names), without long-text, binary and similar columns."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) < _PAGE or data[4:19] not in (b"Standard Jet DB", b"Standard ACE DB"):
        raise ConversionError(f"{path}: not an Access database")
    if data[0x14] == 0:
        raise ConversionError(f"{path}: Access 97 databases are not supported; convert it to Access 2000 or later")
    if data[4:19] != b"Standard Jet DB":
        raise ConversionError(f"{path}: .accdb databases are not supported; save it as an Access 2000-2003 .mdb")
    if any(_rc4(_HEADER_KEY, data[0x18:0x98])[0x26:0x2a]):
        raise ConversionError(f"{path}: the database is encrypted; save it without encryption")
    try:
        tables = {}
        for entry in _table(data, _CATALOG):
            name = (entry["Name"] or "").upper()
            if name in wanted and entry["Type"] in (4, 6):
                raise ConversionError(f"{path}: table {name} is only a link to another database; use that one")
            if name in wanted and entry["Type"] == 1:
                tables[name] = _table(data, entry["Id"] & 0xFFFFFF)
        return tables
    except (IndexError, struct.error, UnicodeDecodeError) as exc:
        raise ConversionError(f"{path}: the database is damaged ({exc})") from exc


def _rc4(key, data):
    state, j = list(range(256)), 0
    for i in range(256):
        j = (j + state[i] + key[i % len(key)]) % 256
        state[i], state[j] = state[j], state[i]
    out, i, j = bytearray(), 0, 0
    for byte in data:
        i = (i + 1) % 256
        j = (j + state[i]) % 256
        state[i], state[j] = state[j], state[i]
        out.append(byte ^ state[(state[i] + state[j]) % 256])
    return bytes(out)


def _page(data, number, kind):
    page = data[number * _PAGE:(number + 1) * _PAGE]
    if len(page) < _PAGE or page[0] != kind:
        raise IndexError(f"page {number} is not what it should be")
    return page


def _table(data, number):
    page = definition = _page(data, number, 2)
    seen = {number}
    while following := struct.unpack_from("<I", page, 4)[0]:
        if following in seen:
            raise IndexError(f"page {following} follows itself")
        seen.add(following)
        page = _page(data, following, 2)
        definition += page[8:]
    count, indexes = struct.unpack_from("<H", definition, 45)[0], struct.unpack_from("<I", definition, 51)[0]
    place = 63 + 12 * indexes
    columns, names = [], place + 25 * count
    for i in range(count):
        column = definition[place + 25 * i:place + 25 * (i + 1)]
        length, = struct.unpack_from("<H", definition, names)
        name = definition[names + 2:names + 2 + length].decode("utf-16-le")
        names += 2 + length
        numbered, variable = struct.unpack_from("<HH", column, 5)
        columns.append((name, column[0], numbered, variable, column[15] & 1, struct.unpack_from("<H", column, 21)[0]))
    rows = []
    for used in _pages_in_use(data, definition[55:59]):
        page = _page(data, used, 1)
        if struct.unpack_from("<I", page, 4)[0] != number:
            raise IndexError(f"page {used} belongs to another table")
        for i in range(struct.unpack_from("<H", page, 12)[0]):
            body = _record(data, page, i, scan=True)
            if body is not None:
                rows.append(_row(body, columns))
    return rows


def _record(data, page, number, scan=False):
    """The bytes of one row; None in a scan if it was deleted or belongs to another place."""
    start, = struct.unpack_from("<H", page, 14 + 2 * number)
    end = struct.unpack_from("<H", page, 12 + 2 * number)[0] & 0x1FFF if number else _PAGE
    if scan and start & 0x8000:
        return None
    body = page[start & 0x1FFF:end]
    if scan and start & 0x4000:                       # moved: a pointer to its new place is left
        return _record(data, *_pointer(data, body))
    return body


def _pointer(data, value):
    if len(value) < 4:
        raise IndexError("a pointer is cut off")
    return _page(data, int.from_bytes(value[1:4], "little"), 1), value[0]


def _pages_in_use(data, pointer):
    usage = _record(data, *_pointer(data, pointer))
    if usage[0] == 0:                                 # a bitmap right here, from a first page onwards
        parts = [(struct.unpack_from("<I", usage, 1)[0], usage[5:])]
    else:                                             # pages with one bitmap each, 0 where there is none
        maps = struct.unpack_from(f"<{(len(usage) - 1) // 4}I", usage, 1)
        size = 8 * (_PAGE - 4)
        parts = [(i * size, _page(data, page, 5)[4:]) for i, page in enumerate(maps) if page]
    return [first + 8 * i + bit for first, bits in parts for i, byte in enumerate(bits) if byte
            for bit in range(8) if byte >> bit & 1]


def _row(body, columns):
    stored, = struct.unpack_from("<H", body)          # fewer than the table has if columns were added later
    mask = len(body) - (stored + 7) // 8
    row = Row()
    for name, kind, number, variable, fixed, offset in columns:
        present = number < stored and body[mask + number // 8] >> number % 8 & 1
        if kind == _BOOLEAN:
            row[name] = int(present)
        elif kind in _FIXED and fixed:
            row[name] = struct.unpack_from(_FIXED[kind], body, 2 + offset)[0] if present else None
            if kind == 5 and present:
                row[name] /= 10000                    # currency
        elif kind == _TEXT:
            row[name] = _text(_variable(body, mask, variable)) if present else None
    return row


def _variable(body, mask, number):
    count, = struct.unpack_from("<H", body, mask - 2)
    if number >= count:
        return b""
    end, start = struct.unpack_from("<HH", body, mask - 6 - 2 * number)
    return body[start:end]


def _text(value):
    if value[:2] != b"\xff\xfe":
        return value.decode("utf-16-le")
    text, packed, value = "", True, value[2:]         # one byte per character; a zero byte switches
    while value:
        if packed:
            part, _, value = value.partition(b"\0")
            text += part.decode("latin-1")
        else:
            end = next((i for i in range(0, len(value) - 1, 2) if value[i] == 0), len(value))
            text, value = text + value[:end].decode("utf-16-le"), value[end + 1:]
        packed = not packed
    return text
