# -*- coding: utf-8 -*-
"""Wreckfest vehicle metadata reader: VHCM (bbVehicleMeta v2) and VVPM (v0)."""
from __future__ import annotations
import math
import re
import struct
try:
    from . import vhcl_format as _vf
except ImportError:
    import vhcl_format as _vf

VHCLFormatError = _vf.VHCLFormatError


def _read_string_list(reader):
    reader.tag("bstr")
    _, count = reader.version_count("bstr", {0})
    return [reader.text() for _ in range(count)]


def _read_vpart_record(reader):
    return {"slots": _read_string_list(reader), "variants": _read_string_list(reader)}


def parse_vvpm(data: bytes):
    payload, compression = _vf.decompress_container(data, b"mpvv", {0})
    reader = _vf.Reader(payload)
    record = _read_vpart_record(reader)
    if not reader.eof():
        raise VHCLFormatError("VVPM: %d bytes remain after record" % (len(payload) - reader.offset))
    record["compression"] = compression
    return record


def parse_vhcm(data: bytes):
    payload, compression = _vf.decompress_container(data, b"mchv", {2})
    reader = _vf.Reader(payload)
    reader.tag("vvpm")
    _, record_count = reader.version_count("vvpm", {0})
    records = [_read_vpart_record(reader) for _ in range(record_count)]
    boxes = []
    while not reader.eof() and reader.peek_tag() == "vbox":
        reader.tag("vbox")
        _, count = reader.version_count("vbox", {0})
        for _ in range(count):
            name = reader.text()
            values = reader.floats(6)
            boxes.append({"name": name, "min": tuple(values[:3]), "max": tuple(values[3:])})
    tail = payload[reader.offset:]
    if len(tail) % 4:
        raise VHCLFormatError("VHCM: tail has %d bytes; expected a multiple of 4" % len(tail))
    tail_floats = struct.unpack("<%df" % (len(tail) // 4), tail) if tail else ()
    if len(tail_floats) not in (0, 2):
        raise VHCLFormatError("VHCM: expected 2 trailing floats (front/rear track width), found %d" % len(tail_floats))
    if any(not math.isfinite(v) for v in tail_floats):
        raise VHCLFormatError("VHCM: non-finite track width")
    track_front = float(tail_floats[0]) if len(tail_floats) >= 1 else None
    track_rear = float(tail_floats[1]) if len(tail_floats) >= 2 else None
    return {
        "slots": [s for record in records for s in record["slots"]],
        "variants": [v for record in records for v in record["variants"]],
        "collision_boxes": boxes,
        "tail_floats": tuple(tail_floats),
        "track_width_front": track_front,
        "track_width_rear": track_rear,
        "compression": compression,
    }


_INDEX_RE = re.compile(r"^(?P<slot>.+)_(?P<index>\d+)$")


def group_variants(slots, variants):
    """Group variants by exact slot prefix; preserve order and remove duplicates."""
    unique_slots = list(dict.fromkeys(str(slot) for slot in slots))
    groups = {slot: [] for slot in unique_slots}
    orphans = []
    for variant in dict.fromkeys(str(v) for v in variants):
        match = _INDEX_RE.match(variant)
        slot_name = match.group("slot") if match else None
        # Exact match prevents a dlc_prop variant from stealing dlc_prop_skeleton variants.
        if slot_name not in groups:
            orphans.append(variant)
            continue
        groups[slot_name].append((int(match.group("index")), variant))
    for items in groups.values():
        items.sort(key=lambda item: (item[0], item[1].casefold()))
    return {slot: items for slot, items in groups.items() if items}, orphans


def parse_overrides(text):
    result = {}
    for item in re.split(r"[,;\s]+", text or ""):
        if not item:
            continue
        slot, sep, value = item.partition("=")
        if not sep or not value.strip().isdigit() or not slot.strip():
            raise ValueError("Invalid override %r (use slot=number, e.g. hood=2)" % item)
        result[slot.strip()] = int(value)
    return result


def select_variants(groups, available_files, preset="DEFAULT", include_dlc=False,
                    overrides=None, skip=()):
    """Select one variant per slot. File names are case-insensitive stems without .vhcl."""
    overrides = overrides or {}
    available = {str(name).casefold() for name in available_files}
    skip_set = {str(s).strip().casefold() for s in skip if str(s).strip()}
    chosen, missing, warnings = [], [], []
    if preset == "BODY":
        return chosen, missing, warnings
    known_slots = {slot.casefold() for slot in groups}
    for override_slot in overrides:
        if override_slot.casefold() not in known_slots:
            warnings.append("Override ignorado: slot %s não existe nos metadados" % override_slot)
    for slot, items in groups.items():
        is_dlc = slot.casefold().startswith("dlc_") or slot.casefold() == "tour_prop"
        if slot.casefold() in skip_set or (is_dlc and not include_dlc and slot not in overrides):
            continue
        present = [(idx, name) for idx, name in items if name.casefold() in available]
        missing.extend(name for _, name in items if name.casefold() not in available)
        if not present:
            continue
        override_key = next((key for key in overrides if key.casefold() == slot.casefold()), None)
        if override_key is not None:
            wanted_index = overrides[override_key]
            wanted = [name for idx, name in present if idx == wanted_index]
            if not wanted:
                warnings.append("%s: variant %d not found (available: %s)" %
                                (slot, wanted_index, ", ".join(str(i) for i, _ in present)))
            else:
                chosen.extend(wanted)
        elif preset == "ALL":
            chosen.extend(name for _, name in present)
        else:
            chosen.append(present[0][1])
    return chosen, missing, warnings


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        blob = open(path, "rb").read()
        meta = parse_vhcm(blob) if path.lower().endswith(".vhcm") else parse_vvpm(blob)
        groups, orphans = group_variants(meta["slots"], meta["variants"])
        print(path, "slots=%d variants=%d unique=%d" %
              (len(meta["slots"]), len(meta["variants"]), len(set(meta["variants"]))))
        for slot, items in groups.items(): print("  %-28s %s" % (slot, " ".join(str(i) for i, _ in items)))
        if orphans: print("  without slot:", orphans)
        for box in meta.get("collision_boxes", []): print("  box", box["name"], "min", box["min"], "max", box["max"])
        if "track_width_front" in meta: print("  track widths:", meta["track_width_front"], meta["track_width_rear"])
