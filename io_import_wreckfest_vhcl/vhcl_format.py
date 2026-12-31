# -*- coding: utf-8 -*-
"""Wreckfest Bag/VHCL reader. Container framing follows WreckEdit BagContainer.

The reader is intentionally Python-only and has no third-party dependencies.
"""
from __future__ import annotations
import math
import struct
try:
    from . import schema8
except ImportError:
    import schema8

class VHCLFormatError(Exception):
    """Invalid or unsupported Wreckfest data."""

MAX_BLOCK_COMPRESSED = 0x10111  # LZ4_compressBound(64 KiB), CompStream2 standard block
WINDOW = 65536
MAX_CONTAINER_BYTES = 2 * 1024 * 1024 * 1024


def _build_crc32c_table():
    table = []
    for value in range(256):
        crc = value
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
        table.append(crc & 0xFFFFFFFF)
    return tuple(table)

_CRC32C_TABLE = _build_crc32c_table()

def crc32c(data: bytes) -> int:
    """CRC-32C (Castagnoli), reflected polynomial used by WreckEdit/Bag."""
    crc = 0xFFFFFFFF
    for value in data:
        crc = _CRC32C_TABLE[(crc ^ value) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def lz4_block_decompress(src: bytes, history: bytes = b"", max_output: int = WINDOW) -> bytes:
    """Decode a raw LZ4 block, allowing references into the prior 64 KiB window."""
    buf = bytearray(history[-WINDOW:])
    hlen = len(buf)
    n = len(src)
    i = 0
    while i < n:
        token = src[i]
        i += 1
        literal_len = token >> 4
        if literal_len == 15:
            while True:
                if i >= n:
                    raise VHCLFormatError("LZ4: literal length extension is truncated")
                ext = src[i]
                i += 1
                literal_len += ext
                if ext != 255:
                    break
        if i + literal_len > n:
            raise VHCLFormatError("LZ4: literals exceed compressed block")
        buf += src[i:i + literal_len]
        i += literal_len
        if len(buf) - hlen > max_output:
            raise VHCLFormatError("LZ4: block expands beyond %d bytes" % max_output)
        if i == n:
            break
        if i + 2 > n:
            raise VHCLFormatError("LZ4: match offset is truncated")
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        if offset == 0 or offset > len(buf):
            raise VHCLFormatError("LZ4: invalid match offset (%d)" % offset)
        match_len = token & 0x0F
        if match_len == 15:
            while True:
                if i >= n:
                    raise VHCLFormatError("LZ4: match length extension is truncated")
                ext = src[i]
                i += 1
                match_len += ext
                if ext != 255:
                    break
        match_len += 4
        start = len(buf) - offset
        # Slice/repeat copies preserve LZ4 overlap semantics and are much faster
        # than appending each byte in Python for large vehicle containers.
        if offset >= match_len:
            buf.extend(buf[start:start + match_len])
        else:
            pattern = bytes(buf[start:])
            repeat_count = (match_len + offset - 1) // offset
            buf.extend((pattern * repeat_count)[:match_len])
        if len(buf) - hlen > max_output:
            raise VHCLFormatError("LZ4: block expands beyond %d bytes" % max_output)
    return bytes(buf[hlen:])


def _container_magic_text(raw: bytes) -> str:
    try:
        return raw[::-1].decode("ascii", "strict")
    except Exception:
        return repr(raw)


def _decrypt_v8(data):
    """[u32 8][tag][u32 payload][20 bytes hash][ciphertext][16 bytes tag]"""
    if len(data) < 32 + 16:
        raise VHCLFormatError("Container schema 8 truncado")
    try:
        plain = schema8.decrypt(data[12:32], data[32:-16], data[-16:])
    except ValueError as exc:
        raise VHCLFormatError("Schema 8: %s" % exc)
    return data[:12] + plain


def decompress_bag_container(data: bytes, expected_magic: bytes | None = None,
                              payload_versions=None, strict_crc: bool = False):
    """Read a Wreckfest Bag/CompStream2 container.

    Header: u32 container version, four bytes of reversed tag, u32 payload version.
    v1 stores raw payload. v2-v6 store [u32 compressed_size][raw LZ4].
    v7+ stores [u32 compressed_size][u32 CRC32C of decoded block][raw LZ4].

    CRC mismatches are recorded; by default parsing continues like WreckEdit's UI.
    Set strict_crc=True to reject a mismatching block.
    """
    if len(data) < 12:
        raise VHCLFormatError("Bag container is shorter than its 12-byte header")
    if len(data) > MAX_CONTAINER_BYTES:
        raise VHCLFormatError("Bag container exceeds the safety limit")
    wrapper, magic_raw, payload_version = struct.unpack_from("<I4sI", data, 0)
    if wrapper < 1 or wrapper > 64:
        raise VHCLFormatError("Unsupported Bag container version: %d" % wrapper)
    if expected_magic is not None and magic_raw != expected_magic:
        raise VHCLFormatError("Unexpected signature %r (expected %r)" % (magic_raw, expected_magic))
    if payload_versions is not None and payload_version not in payload_versions:
        raise VHCLFormatError("Unsupported payload version: wrapper=%d, payload=%d (expected %s)" %
                              (wrapper, payload_version, "/".join(map(str, sorted(payload_versions)))))
    encrypted = wrapper == 8
    if encrypted:
        data = _decrypt_v8(data)
        strict_crc = True  # sem CRC válido = chave/IV errados
    if wrapper == 1:
        raw = data[12:]
        meta = {"wrapper_version": wrapper, "payload_version": payload_version,
                "block_count": 0, "decompressed_bytes": len(raw), "block_sizes": [],
                "blocks_start": 12, "verified": True, "crc_present": False,
                "crc_checked": False, "crc_ok": True, "crc_failures": [],
                "container_magic": _container_magic_text(magic_raw)}
        return raw, meta

    offset = 12
    history = b""
    output = bytearray()
    block_sizes = []
    crc_failures = []
    crc_present = wrapper >= 7
    while offset < len(data):
        if offset + 4 > len(data):
            raise VHCLFormatError("Truncated compressed-block size at 0x%X" % offset)
        comp_size = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        expected_crc = None
        if crc_present:
            if offset + 4 > len(data):
                raise VHCLFormatError("Truncated CRC32C at 0x%X" % offset)
            expected_crc = struct.unpack_from("<I", data, offset)[0]
            offset += 4
        if comp_size == 0 or comp_size > MAX_BLOCK_COMPRESSED:
            raise VHCLFormatError("Invalid compressed block size %d at 0x%X" % (comp_size, offset))
        if offset + comp_size > len(data):
            raise VHCLFormatError("Compressed block at 0x%X exceeds end of file" % offset)
        block_data = data[offset:offset + comp_size]
        offset += comp_size
        decoded = lz4_block_decompress(block_data, history, WINDOW)
        if not decoded:
            raise VHCLFormatError("Empty decompressed LZ4 block at 0x%X" % (offset - comp_size))
        if crc_present:
            actual_crc = crc32c(decoded)
            if actual_crc != expected_crc:
                crc_failures.append({"block": len(block_sizes), "expected": expected_crc, "actual": actual_crc})
                if strict_crc:
                    raise VHCLFormatError("CRC32C mismatch in block %d (expected %08X, got %08X)" %
                                          (len(block_sizes), expected_crc, actual_crc))
        output.extend(decoded)
        history = (history + decoded)[-WINDOW:]
        block_sizes.append((comp_size, len(decoded)))
    crc_ok = not crc_failures
    # v4 is the known WF1 sample; v7+ has an explicit checksum and is structurally verified.
    verified = (wrapper == 4) or (crc_present and crc_ok)
    meta = {"wrapper_version": wrapper, "payload_version": payload_version,
            "block_count": len(block_sizes), "decompressed_bytes": len(output),
            "block_sizes": block_sizes, "blocks_start": 12, "verified": verified,
            "crc_present": crc_present, "crc_checked": crc_present, "encrypted": encrypted,
            "crc_ok": crc_ok, "crc_failures": crc_failures,
            "container_magic": _container_magic_text(magic_raw)}
    return bytes(output), meta


def decompress_container(data: bytes, magic: bytes, payload_versions=None, strict_wrappers=(4,), strict_crc=False):
    """Compatibility wrapper retained for the parser API; framing is version-driven."""
    return decompress_bag_container(data, expected_magic=magic, payload_versions=payload_versions,
                                    strict_crc=strict_crc)


def decompress_vhcl_file(data: bytes):
    return decompress_container(data, b"lchv", {5})


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def take(self, count: int) -> bytes:
        if count < 0 or self.offset + count > len(self.data):
            raise VHCLFormatError("Read exceeds payload at 0x%X (requested %d bytes)" % (self.offset, count))
        result = self.data[self.offset:self.offset + count]
        self.offset += count
        return result

    def skip(self, count: int):
        if count < 0 or self.offset + count > len(self.data):
            raise VHCLFormatError("Skip exceeds payload at 0x%X (requested %d bytes)" % (self.offset, count))
        self.offset += count

    def eof(self) -> bool:
        return self.offset >= len(self.data)

    def peek_tag(self) -> str:
        return _container_magic_text(self.data[self.offset:self.offset + 4])

    def i32(self) -> int: return struct.unpack("<i", self.take(4))[0]
    def u32(self) -> int: return struct.unpack("<I", self.take(4))[0]
    def u16(self) -> int: return struct.unpack("<H", self.take(2))[0]
    def i16(self) -> int: return struct.unpack("<h", self.take(2))[0]
    def f32(self) -> float: return struct.unpack("<f", self.take(4))[0]
    def floats(self, count: int): return struct.unpack("<" + "f" * count, self.take(4 * count))

    def text(self) -> str:
        size = self.i32()
        if size < 0 or size > 1_048_576:
            raise VHCLFormatError("Invalid string length (%d) at 0x%X" % (size, self.offset - 4))
        try:
            return self.take(size).decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            raise VHCLFormatError("Invalid UTF-8 string at 0x%X: %s" % (self.offset - size, exc))

    def tag(self, expected: str):
        raw = self.take(4)
        actual = _container_magic_text(raw)
        if actual != expected:
            raise VHCLFormatError("Expected tag %r at 0x%X, found %r" % (expected, self.offset - 4, actual))

    def optional_tag(self, expected: str) -> bool:
        raw = self.take(4)
        if raw == b"\0" * 4:
            if self.take(4) != b"\0" * 4:
                raise VHCLFormatError("Malformed optional marker %r at 0x%X" % (expected, self.offset - 8))
            return False
        actual = _container_magic_text(raw)
        if actual != expected:
            raise VHCLFormatError("Expected optional marker %r at 0x%X, found %r" % (expected, self.offset - 4, actual))
        return True

    def version_count(self, name: str, versions):
        version, count = self.i32(), self.i32()
        if version not in versions or count < 0 or count > 2_000_000:
            raise VHCLFormatError("Invalid version/count for %s: (%d, %d) at 0x%X" %
                                  (name, version, count, self.offset - 8))
        return version, count


def blender_matrix(raw):
    return (raw[0], raw[2], raw[1], raw[3], raw[8], raw[10], raw[9], raw[11],
            raw[4], raw[6], raw[5], raw[7], raw[12], raw[14], raw[13], raw[15])


def transform_point(point, matrix):
    x, y, z = point
    return (x * matrix[0] + y * matrix[4] + z * matrix[8] + matrix[12],
            x * matrix[1] + y * matrix[5] + z * matrix[9] + matrix[13],
            x * matrix[2] + y * matrix[6] + z * matrix[10] + matrix[14])


def source_point_to_blender(point): return (point[0], point[2], point[1])

_IDENTITY = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
             0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _unpack_normal(value: int):
    """Normal em ângulos: byte 0 = azimute, byte 1 = elevação (byte 2 não usado aqui)."""
    azimuth = (value & 255) / 255.0 * 2.0 * math.pi
    elevation = (((value >> 8) & 255) / 127.5 - 1.0) * math.pi / 2.0
    radius = math.cos(elevation)
    return (-math.cos(azimuth) * radius, math.sin(azimuth) * radius, math.sin(elevation))


def normal_matrix(matrix):
    a,b,c = matrix[0],matrix[1],matrix[2]; d,e,f = matrix[4],matrix[5],matrix[6]; g,h,i = matrix[8],matrix[9],matrix[10]
    det = a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
    if not math.isfinite(det) or abs(det) <= 1e-12:
        raise VHCLFormatError("Model matrix has no valid normal transform")
    return (((e*i-f*h)/det,(c*h-b*i)/det,(b*f-c*e)/det),
            ((f*g-d*i)/det,(a*i-c*g)/det,(c*d-a*f)/det),
            ((d*h-e*g)/det,(b*g-a*h)/det,(a*e-b*d)/det))


def _transform_normal(normal, inv):
    out = tuple(inv[r][0]*normal[0] + inv[r][1]*normal[1] + inv[r][2]*normal[2] for r in range(3))
    length = math.sqrt(sum(v*v for v in out))
    if not math.isfinite(length) or length <= 1e-12:
        raise VHCLFormatError("Invalid transformed normal")
    return tuple(v / length for v in out)


def decode_normal(value: int, matrix): return _transform_normal(_unpack_normal(value), normal_matrix(matrix))

_VERTEX = struct.Struct("<4hI2h16x")


def parse_mesh(reader: Reader, model_matrix, keep=True, bake=True):
    _, mesh_count = reader.version_count("mesh", {0})
    batches = []
    inv = normal_matrix(model_matrix) if (keep and bake) else None
    for mesh_index in range(mesh_count):
        mesh_name = reader.text()
        reader.tag("btch")
        _, batch_count = reader.version_count("btch", {2})
        for batch_index in range(batch_count):
            batch_offset = reader.offset
            bias_x, bias_vertical, bias_longitudinal, scale = reader.floats(4)
            bounds = reader.floats(6)
            if not math.isfinite(scale) or scale <= 0:
                raise VHCLFormatError("Invalid vertex scale in batch %d" % batch_index)
            reader.tag("mtrl")
            material_version, material_count = reader.version_count("mtrl", {7})
            if material_count not in (0, 1):
                raise VHCLFormatError("Unsupported material count: %d" % material_count)
            material, textures = "wf_empty", []
            if material_count:
                material = reader.text()
                shader_id, priority = reader.i32(), reader.i32()
                material_parameters = reader.floats(4)
                if material_version > 4: material_parameters += reader.floats(8)
                if material_version > 6: material_parameters += reader.floats(4)
                reader.tag("txtr")
                _, texture_count = reader.version_count("txtr", {0})
                for _ in range(texture_count):
                    texture_type = reader.i32()
                    if reader.optional_tag("bmap"):
                        textures.append({"type": texture_type, "path": reader.text()})
                reader.tag("cltr")
                _, clutter_count = reader.version_count("cltr", {3})
                if clutter_count:
                    raise VHCLFormatError("Non-empty CLTR records are not supported yet")
            else:
                shader_id, priority, material_parameters = 0, 0, ()
            reader.tag("vert")
            _, vertex_count = reader.version_count("vert", {4})
            raw_vertices = reader.take(vertex_count * 32)
            positions, local_positions, normals, local_normals, uvs = [], [], [], [], []
            tetra = []
            if keep:
                normal_cache = {}
                for sx, sy, sz, tetra_index, packed, uvx, uvy in _VERTEX.iter_unpack(raw_vertices):
                    local_n = normal_cache.get(packed)
                    if local_n is None: local_n = normal_cache[packed] = _unpack_normal(packed)
                    local_normals.append(local_n)
                    tetra.append(tetra_index)
                    local_positions.append((sx*scale+bias_x, sz*scale+bias_longitudinal, sy*scale+bias_vertical))
                    uvs.append((uvx / 2048.0, 1.0 - uvy / 2048.0))
                if bake:
                    positions = [transform_point(p, model_matrix) for p in local_positions]
                    normals = [_transform_normal(n, inv) for n in local_normals]
            reader.tag("tria")
            _, triangle_count = reader.version_count("tria", {0})
            raw_tris = reader.take(triangle_count * 6)
            triangles = []
            if keep:
                values = struct.unpack("<%dH" % (triangle_count * 3), raw_tris) if triangle_count else ()
                if values and max(values) >= vertex_count:
                    raise VHCLFormatError("Triangle index outside vertex range in batch 0x%X" % batch_offset)
                triangles = [(values[i], values[i+2], values[i+1]) for i in range(0, len(values), 3)]
            reader.tag("edgm")
            _, edge_count = reader.version_count("edgm", {0})
            for _ in range(edge_count):
                for _ in range(4):
                    blob_size = reader.i32()
                    if blob_size < 0: raise VHCLFormatError("Negative edge-map size")
                    reader.skip(blob_size)
            if keep:
                batches.append({"mesh_name": mesh_name, "mesh_index": mesh_index, "batch_index": batch_index,
                    "offset": batch_offset, "material": material, "shader_id": shader_id,
                    "material_priority": priority, "material_parameters": tuple(material_parameters),
                    "textures": textures, "positions": positions, "local_positions": local_positions,
                    "normals": normals, "local_normals": local_normals, "uvs": uvs,
                    "triangles": triangles, "bounds": bounds, "tetra": tetra})
    return batches


def parse_pmsh(reader: Reader, model_matrix, keep=True, bake=True):
    reader.tag("pmsh")
    pmsh_version, physical_mesh_count = reader.version_count("pmsh", {1})
    batches = []
    for _ in range(physical_mesh_count):
        reader.floats(6)
        if reader.optional_tag("mesh"):
            batches.extend(parse_mesh(reader, model_matrix, keep=keep, bake=bake))
        if pmsh_version > 0 and reader.optional_tag("mesh"):
            parse_mesh(reader, model_matrix, keep=False)
    return batches


def parse_animation(reader: Reader):
    reader.tag("anim")
    _, count = reader.version_count("anim", {0})
    total_keys = 0
    for _ in range(count):
        reader.tag("kfra")
        _, key_count = reader.version_count("kfra", {0})
        reader.skip(key_count * 32)
        total_keys += key_count
    return count, total_keys


def _matrix_record(reader: Reader): return tuple(reader.floats(16))


def parse_vhcl(data: bytes, bake_vehicle_space=True, strict_crc=False):
    payload, compression = decompress_container(data, b"lchv", {5}, strict_crc=strict_crc)
    reader = Reader(payload)
    reader.tag("modl")
    model_version, model_count = reader.version_count("modl", {5})
    models = []
    for model_index in range(model_count):
        name, dynamic_name = reader.text(), reader.text()
        reader.take(4)  # optional dntp marker
        external_path = reader.text()
        raw_matrix = _matrix_record(reader)
        matrix = blender_matrix(raw_matrix)
        aabb = tuple(reader.floats(6))
        render_batches = parse_pmsh(reader, matrix, keep=True, bake=bake_vehicle_space)
        shadow_batches = parse_pmsh(reader, matrix, keep=False)
        reader.tag("shpe")
        _, shape_count = reader.version_count("shpe", {1})
        shape_records = []
        for _ in range(shape_count):
            shape_id, blob_size = reader.i32(), reader.i32()
            if blob_size < 0 or blob_size > 1_048_576: raise VHCLFormatError("Invalid shape blob size")
            shape_blob = reader.take(blob_size)
            reader.tag("shbx")
            _, box_count = reader.version_count("shbx", {1})
            boxes = []
            for _ in range(box_count):
                values = reader.floats(22)
                boxes.append({"matrix": tuple(values[:16]), "aabb_center": tuple(values[16:19]),
                              "aabb_extents": tuple(values[19:22])})
            shape_records.append({"id": shape_id, "blob_size": blob_size, "boxes": boxes,
                "shape_data_floats": tuple(struct.unpack("<6f", shape_blob)) if blob_size == 24 else None})
        animation_count, animation_keys = parse_animation(reader)
        reader.tag("skin")
        _, skin_count = reader.version_count("skin", {0})
        bones, skin_animation_keys = [], 0
        for _ in range(skin_count):
            reader.tag("bone")
            _, bone_count = reader.version_count("bone", {0})
            for _ in range(bone_count):
                bone_name, bone_matrix = reader.text(), _matrix_record(reader)
                reader.tag("kfra")
                _, key_count = reader.version_count("kfra", {0})
                reader.skip(key_count * 32)
                skin_animation_keys += key_count
                bones.append({"name": bone_name, "matrix": bone_matrix})
        reader.tag("dmmy")
        _, dummy_count = reader.version_count("dmmy", {0})
        dummies = []
        for _ in range(dummy_count):
            dummy_matrix, dummy_name = _matrix_record(reader), reader.text()
            dummies.append({"name": dummy_name, "matrix": dummy_matrix})
        trailer = (reader.i32(), reader.i32(), reader.i32())
        if trailer[2] != 0 or any(value < -1 for value in trailer[:2]):
            raise VHCLFormatError("Invalid trailer in model %s: %r" % (name, trailer))
        models.append({"index": model_index, "name": name, "dynamic": dynamic_name, "external": external_path,
            "matrix": raw_matrix, "matrix_blender": matrix, "aabb": aabb, "render_batches": render_batches,
            "shadow_batches_count": len(shadow_batches), "shape_records": shape_records,
            "animation_count": animation_count, "animation_keys": animation_keys, "skin_count": skin_count,
            "bones": bones, "skin_animation_keys": skin_animation_keys, "dummies": dummies, "trailer": trailer})
    reader.tag("dmmy")
    _, global_dummy_count = reader.version_count("dmmy", {0})
    global_dummies = []
    for _ in range(global_dummy_count):
        matrix, name = _matrix_record(reader), reader.text()
        global_dummies.append({"name": name, "matrix": matrix})
    reader.tag("vsph")
    _, sphere_count = reader.version_count("vsph", {0})
    spheres = [{"name": reader.text(), "center": tuple(reader.floats(3)), "radius": reader.f32()}
               for _ in range(sphere_count)]
    reader.tag("vbox")
    _, box_count = reader.version_count("vbox", {0})
    boxes = []
    for _ in range(box_count):
        box_name = reader.text(); v = reader.floats(6)
        boxes.append({"name": box_name, "min": tuple(v[:3]), "max": tuple(v[3:]),
                      "center": tuple(v[:3]), "half_extents": tuple(v[3:])})
    reader.tag("vect")
    _, deformation_nodes_count = reader.version_count("vect", {0})
    deformation_nodes = [tuple(reader.floats(4)) for _ in range(deformation_nodes_count)]
    reader.tag("line")
    _, deformation_lines_count = reader.version_count("line", {0})
    deformation_lines = [tuple(struct.unpack("<2H", reader.take(4))) for _ in range(deformation_lines_count)]
    reader.tag("tetr")
    _, deformation_tetra_count = reader.version_count("tetr", {0})
    deformation_tetrahedra = [tuple(struct.unpack("<4H", reader.take(8))) for _ in range(deformation_tetra_count)]
    reader.tag("vect")
    _, collision_sample_count = reader.version_count("vect", {0})
    collision_samples = [tuple(reader.floats(4)) for _ in range(collision_sample_count)]
    collision_radius = reader.f32()
    if reader.offset != len(payload):
        raise VHCLFormatError("Parser stopped at 0x%X but payload ends at 0x%X" % (reader.offset, len(payload)))
    mesh_names = sorted({b["mesh_name"] for m in models for b in m["render_batches"]})
    return {"compression": compression, "payload_bytes": len(payload), "model_version": model_version,
        "model_count": model_count, "models": models, "mesh_names": mesh_names,
        "global_dummies": global_dummies, "spheres": spheres, "boxes": boxes,
        "deformation_nodes": deformation_nodes, "deformation_lines": deformation_lines,
        "deformation_tetrahedra": deformation_tetrahedra, "collision_samples": collision_samples,
        "collision_radius": collision_radius, "consumed_bytes": reader.offset}


def summarize(parsed):
    comp = parsed["compression"]
    batches = [b for m in parsed["models"] for b in m["render_batches"]]
    return ("wrapper=%d payload=%d crc=%s blocos=%d bytes=%d modelos=%d batches=%d vertices=%d triangulos=%d dummies=%d esferas=%d caixas=%d" %
        (comp["wrapper_version"], comp["payload_version"], comp.get("crc_ok", True), comp["block_count"],
         parsed["payload_bytes"], parsed["model_count"], len(batches),
         sum(len(b["local_positions"]) for b in batches), sum(len(b["triangles"]) for b in batches),
         len(parsed["global_dummies"]), len(parsed["spheres"]), len(parsed["boxes"])))

if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        blob = open(path, "rb").read()
        try: print(path, "->", summarize(parse_vhcl(blob, bake_vehicle_space=False)))
        except VHCLFormatError as exc: print(path, "-> ERROR:", exc, "\nheader:", blob[:64].hex(" "))
