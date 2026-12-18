"""Non-destructive recovery for footerless dictionary-encoded recording shards.

Supports the recorder's small row groups: one dictionary page and one v1 data
page per column. Other layouts are rejected. A finalized shard from the same
dataset supplies the schema; all reconstructed data is decoded by PyArrow
before a new, ordinary Parquet file is written. Source files are never edited.
"""

import copy
from pathlib import Path
import struct
import tempfile


class CompactReader:
    """Read the subset of Thrift Compact Protocol used by Parquet metadata."""

    def __init__(self, data, offset=0):
        self.data, self.pos = data, offset

    def take(self, size):
        if size < 0 or self.pos + size > len(self.data):
            raise ValueError("Truncated Parquet page or metadata")
        value = self.data[self.pos:self.pos + size]
        self.pos += size
        return value

    def varint(self):
        result = 0
        for shift in range(0, 70, 7):
            byte = self.take(1)[0]
            result |= (byte & 127) << shift
            if byte < 128:
                return result
        raise ValueError("Invalid compact integer")

    def integer(self):
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def value(self, kind):
        if kind in (1, 2):
            return kind == 1
        if kind == 3:
            return struct.unpack("b", self.take(1))[0]
        if kind in (4, 5, 6):
            return self.integer()
        if kind == 7:
            return struct.unpack("<d", self.take(8))[0]
        if kind == 8:
            return self.take(self.varint())
        if kind in (9, 10):
            header = self.take(1)[0]
            size, element = header >> 4, header & 15
            if size == 15:
                size = self.varint()
            if size > len(self.data) - self.pos:
                raise ValueError("Invalid compact collection size")
            return element, [self.value(element) for _ in range(size)]
        if kind == 11:
            size = self.varint()
            types = self.take(1)[0] if size else 0
            key, val = types >> 4, types & 15
            return key, val, [(self.value(key), self.value(val)) for _ in range(size)]
        if kind == 12:
            return self.record()
        raise ValueError(f"Unsupported compact type {kind}")

    def record(self):
        result, previous = {}, 0
        while True:
            header = self.take(1)[0]
            if header == 0:
                return result
            delta, kind = header >> 4, header & 15
            field = previous + delta if delta else self.integer()
            result[field] = kind, self.value(kind)
            previous = field


def _varint(value):
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _integer(value):
    return _varint((value << 1) ^ (value >> 63))


def _value(kind, value):
    if kind in (1, 2):
        return b""
    if kind == 3:
        return struct.pack("b", value)
    if kind in (4, 5, 6):
        return _integer(value)
    if kind == 7:
        return struct.pack("<d", value)
    if kind == 8:
        return _varint(len(value)) + value
    if kind in (9, 10):
        element, values = value
        header = bytes([(min(len(values), 15) << 4) | element])
        if len(values) >= 15:
            header += _varint(len(values))
        return header + b"".join(_value(element, item) for item in values)
    if kind == 11:
        key, val, items = value
        if not items:
            return b"\x00"
        return (_varint(len(items)) + bytes([(key << 4) | val])
                + b"".join(_value(key, k) + _value(val, v) for k, v in items))
    if kind == 12:
        return _record(value)
    raise ValueError(f"Unsupported compact type {kind}")


def _record(fields):
    result, previous = bytearray(), 0
    for field, (kind, value) in sorted(fields.items()):
        delta = field - previous
        if 0 < delta < 16:
            result.append((delta << 4) | kind)
        else:
            result.append(kind)
            result.extend(_integer(field))
        result.extend(_value(kind, value))
        previous = field
    result.append(0)
    return bytes(result)


def _get(record, field):
    return record[field][1]


def recover_recording_shard(source, template, output):
    """Recover every complete row group, refusing partial pages or overwrites."""
    import pyarrow.parquet as pq

    source, template, output = map(Path, (source, template, output))
    if output.exists():
        raise FileExistsError(output)
    raw, example = source.read_bytes(), template.read_bytes()
    if raw[:4] != b"PAR1" or raw[-4:] == b"PAR1":
        raise ValueError("Source must be a footerless, unencrypted Parquet file")
    if example[-4:] != b"PAR1":
        raise ValueError("Template must be finalized")
    footer_size = struct.unpack("<I", example[-8:-4])[0]
    meta = CompactReader(example, len(example) - 8 - footer_size).record()
    template_group = _get(meta, 4)[1][0]
    template_columns = _get(template_group, 1)[1]
    rows = _get(template_group, 3)
    widths = []
    for chunk in template_columns:
        count = _get(_get(chunk, 3), 5)
        if count % rows:
            raise ValueError("Template has variable-width or nullable columns")
        widths.append(count // rows)
    groups, offset = [], 4
    while offset < len(raw):
        columns, group_rows = [], None
        compressed = uncompressed = 0
        group_start = offset
        for original, width in zip(template_columns, widths, strict=True):
            starts, sizes, pages = [], [], []
            for page_type in (2, 0):  # dictionary, then v1 data page
                reader = CompactReader(raw, offset)
                header = reader.record()
                if _get(header, 1) != page_type:
                    raise ValueError("Unsupported layout: expected one dictionary and one v1 data page per column")
                body_size = _get(header, 3)
                if body_size < 0:
                    raise ValueError("Negative page size")
                end = reader.pos + body_size
                if end > len(raw):
                    raise ValueError("Incomplete data page; source left untouched")
                starts.append(offset)
                sizes.append((_get(header, 2) + reader.pos - offset, end - offset))
                pages.append(header)
                offset = end
            values = _get(_get(pages[1], 5), 1)
            if not width or values % width:
                raise ValueError("Data-page size disagrees with template schema")
            n = values // width
            if n <= 0 or group_rows not in (None, n):
                raise ValueError("Inconsistent row counts between columns")
            group_rows = n
            old = _get(original, 3)
            column_meta = {k: copy.deepcopy(v) for k, v in old.items() if k in (1, 2, 3, 4)}
            u, c = sum(s[0] for s in sizes), sum(s[1] for s in sizes)
            column_meta.update({5: (6, values), 6: (6, u), 7: (6, c),
                                9: (6, starts[1]), 11: (6, starts[0])})
            columns.append({2: (6, 0), 3: (12, column_meta)})
            uncompressed += u
            compressed += c
        groups.append({1: (9, (12, columns)), 2: (6, uncompressed), 3: (6, group_rows),
                       5: (6, group_start), 6: (6, compressed), 7: (4, len(groups))})
    if not groups:
        raise ValueError("No complete row groups")
    meta[3] = 6, sum(_get(group, 3) for group in groups)
    meta[4] = 9, (12, groups)
    footer = _record(meta)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="parquet-recovery-", dir=output.parent) as folder:
        candidate = Path(folder) / "reconstructed.parquet"
        candidate.write_bytes(raw + footer + struct.pack("<I", len(footer)) + b"PAR1")
        table = pq.read_table(candidate)  # fully decompress and validate every column
        if len(table) != _get(meta, 3):
            raise ValueError("Decoded row count disagrees with recovered metadata")
        pq.write_table(table, Path(folder) / "validated.parquet")
        if output.exists():
            raise FileExistsError(output)
        (Path(folder) / "validated.parquet").rename(output)
    return {"rows": len(table), "row_groups_recovered": len(groups), "output": str(output)}
