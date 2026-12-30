# -*- coding: utf-8 -*-
"""Wreckfest BMAP -> DDS -> RGBA decoder and Blender image cache.

Vectorized NumPy support (with pure-Python fallback): DXT1/BC1, DXT3/BC2,
DXT5/BC3, ATI1/BC4, ATI2/BC5 and classic uncompressed DDS formats. The optional
`texture2ddecoder` package adds native decoding and BC6H/BC7 support.
"""
from __future__ import annotations

import os
import re
import struct
import tempfile
import hashlib
import zlib

try:
    from . import vhcl_format
except ImportError:
    import vhcl_format


class TextureError(Exception):
    pass


def _png_chunk(tag, payload):
    return (struct.pack(">I", len(payload)) + tag + payload +
            struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))


def write_rgba_png(path, width, height, rgba):
    """Write an RGBA PNG using only stdlib; Blender then decodes pixels in native code."""
    if len(rgba) != width * height * 4:
        raise TextureError("RGBA buffer size does not match image dimensions")
    row_bytes = width * 4
    compressor = zlib.compressobj(level=1)
    compressed = []
    for y in range(height):
        row = rgba[y * row_bytes:(y + 1) * row_bytes]
        part = compressor.compress(b"\x00" + row)  # PNG filter 0
        if part:
            compressed.append(part)
    tail = compressor.flush()
    if tail:
        compressed.append(tail)
    ihdr = struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0)
    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        handle.write(_png_chunk(b"IHDR", ihdr))
        # IDAT may be split to keep individual chunks moderate.
        for part in compressed:
            for offset in range(0, len(part), 1024 * 1024):
                handle.write(_png_chunk(b"IDAT", part[offset:offset + 1024 * 1024]))
        handle.write(_png_chunk(b"IEND", b""))


def _find_tga_offset(data):
    """Find a plausible embedded TGA header (TGA has no fixed magic)."""
    limit = min(512, max(0, len(data) - 18))
    for offset in range(limit + 1):
        try:
            id_len, cmap_type, image_type = struct.unpack_from("<BBB", data, offset)
            width, height, depth, descriptor = struct.unpack_from("<HHBB", data, offset + 12)
        except struct.error:
            continue
        if cmap_type != 0 or image_type not in (2, 3, 10, 11):
            continue
        if not (1 <= width <= 16384 and 1 <= height <= 16384):
            continue
        if depth not in ((8,) if image_type in (3, 11) else (24, 32)):
            continue
        start = offset + 18 + id_len
        pixel_bytes = depth // 8
        required = width * height * pixel_bytes
        if image_type in (2, 3) and start + required > len(data):
            continue
        if start >= len(data):
            continue
        return offset
    return None


def decode_tga(data: bytes, max_side=2048, offset=0):
    """Decode uncompressed or RLE true-colour/grayscale TGA into top-left RGBA."""
    if offset + 18 > len(data):
        raise TextureError("Truncated TGA header")
    id_len, cmap_type, image_type = struct.unpack_from("<BBB", data, offset)
    width, height, depth, descriptor = struct.unpack_from("<HHBB", data, offset + 12)
    if cmap_type != 0 or image_type not in (2, 3, 10, 11):
        raise TextureError("Unsupported TGA type %d / color map %d" % (image_type, cmap_type))
    gray = image_type in (3, 11)
    if width <= 0 or height <= 0 or depth not in ((8,) if gray else (24, 32)):
        raise TextureError("Unsupported TGA dimensions/bit depth: %dx%d %dbpp" % (width, height, depth))
    if width * height > 268_435_456:
        raise TextureError("TGA dimensions exceed safety limit")
    pos = offset + 18 + id_len
    bpp = depth // 8
    total = width * height
    pixels = bytearray(total * 4)

    def read_pixel():
        nonlocal pos
        if pos + bpp > len(data):
            raise TextureError("Truncated TGA pixel data")
        raw = data[pos:pos + bpp]
        pos += bpp
        if gray:
            return (raw[0], raw[0], raw[0], 255)
        if bpp == 3:
            return (raw[2], raw[1], raw[0], 255)
        return (raw[2], raw[1], raw[0], raw[3])

    stream = []
    if image_type in (2, 3):
        for _ in range(total):
            stream.append(read_pixel())
    else:
        while len(stream) < total:
            if pos >= len(data):
                raise TextureError("Truncated TGA RLE packet")
            packet = data[pos]
            pos += 1
            count = (packet & 0x7F) + 1
            if packet & 0x80:
                pixel = read_pixel()
                stream.extend([pixel] * min(count, total - len(stream)))
            else:
                for _ in range(min(count, total - len(stream))):
                    stream.append(read_pixel())
    top_origin = bool(descriptor & 0x20)
    right_origin = bool(descriptor & 0x10)
    for src_index, pixel in enumerate(stream):
        sy, sx = divmod(src_index, width)
        y = sy if top_origin else height - 1 - sy
        x = width - 1 - sx if right_origin else sx
        dst = (y * width + x) * 4
        pixels[dst:dst + 4] = bytes(pixel)
    rgba, out_w, out_h = _downscale_nearest(bytes(pixels), width, height, max_side)
    return {"width": out_w, "height": out_h, "rgba": rgba, "format": "TGA",
            "source_width": width, "source_height": height, "mip_level": 0}


def _u32(data, offset):
    if offset + 4 > len(data):
        raise TextureError("Truncated DDS header")
    return struct.unpack_from("<I", data, offset)[0]


def extract_image_from_bmap(blob: bytes):
    """Extract an embedded DDS or TGA image from a raw BMAP or Bag container."""
    if blob.startswith(b"DDS "):
        return "DDS", blob, {"container": False, "wrapper_version": None, "crc_ok": True}
    # Raw TGA file (or BMAP containing an uncompressed TGA payload).
    if _find_tga_offset(blob) == 0:
        return "TGA", blob, {"container": False, "wrapper_version": None, "crc_ok": True}
    raw, container_info = vhcl_format.decompress_bag_container(blob)
    marker = raw.find(b"DDS ")
    if marker >= 0:
        end = len(raw)
        if marker >= 4:
            embedded_size = struct.unpack_from("<I", raw, marker - 4)[0]
            if 128 <= embedded_size <= len(raw) - marker:
                end = marker + embedded_size
        dds = raw[marker:end]
        if len(dds) < 128:
            raise TextureError("Embedded DDS data is incomplete")
        return "DDS", dds, {"container": True, **container_info}
    tga_offset = _find_tga_offset(raw)
    if tga_offset is not None:
        return "TGA", raw, {"container": True, **container_info, "tga_offset": tga_offset}
    raise TextureError("BMAP payload contains neither a DDS nor a supported TGA image")


def extract_dds_from_bmap(blob: bytes):
    """Backward-compatible DDS-only extractor."""
    kind, payload, info = extract_image_from_bmap(blob)
    if kind != "DDS":
        raise TextureError("BMAP contains TGA data, not DDS")
    return payload, info


def _rgb565(value):
    r = (value >> 11) & 31
    g = (value >> 5) & 63
    b = value & 31
    return ((r * 255 + 15) // 31, (g * 255 + 31) // 63, (b * 255 + 15) // 31, 255)


def _lerp_color(a, b, wa, wb, div):
    return tuple((a[i] * wa + b[i] * wb + div // 2) // div for i in range(3)) + (255,)


def _decode_color_block(block: bytes, force_four=False):
    c0, c1, bits = struct.unpack("<HHI", block)
    c0c, c1c = _rgb565(c0), _rgb565(c1)
    colors = [c0c, c1c]
    if c0 > c1 or force_four:
        colors.append(_lerp_color(c0c, c1c, 2, 1, 3))
        colors.append(_lerp_color(c0c, c1c, 1, 2, 3))
    else:
        colors.append(_lerp_color(c0c, c1c, 1, 1, 2))
        colors.append((0, 0, 0, 0))
    return [colors[(bits >> (2 * i)) & 3] for i in range(16)]


def _decode_alpha_block(block: bytes, signed=False):
    a0, a1 = block[0], block[1]
    if signed:
        a0 = a0 if a0 < 128 else a0 - 256
        a1 = a1 if a1 < 128 else a1 - 256
    values = [a0, a1]
    if a0 > a1:
        for i in range(1, 7):
            values.append(((7 - i) * a0 + i * a1) // 7)
    else:
        for i in range(1, 5):
            values.append(((5 - i) * a0 + i * a1) // 5)
        values.extend((-127 if signed else 0, 127 if signed else 255))
    bits = int.from_bytes(block[2:8], "little")
    out = []
    for i in range(16):
        value = values[(bits >> (3 * i)) & 7]
        if signed:
            value = max(0, min(255, int(round((value / 127.0 * 0.5 + 0.5) * 255))))
        out.append(value)
    return out


def _put_block(dst, width, height, bx, by, pixels):
    for py in range(4):
        y = by * 4 + py
        if y >= height:
            continue
        for px in range(4):
            x = bx * 4 + px
            if x >= width:
                continue
            src = pixels[py * 4 + px]
            p = (y * width + x) * 4
            dst[p:p + 4] = bytes(src)


def _decode_bc_fast(data, width, height, fmt):
    """Decode BCn using native/array backends before the slow pure-Python path."""
    try:
        import texture2ddecoder
        names = {"BC1": "decode_bc1", "BC2": "decode_bc2", "BC3": "decode_bc3",
                 "BC4": "decode_bc4", "BC5": "decode_bc5"}
        function = getattr(texture2ddecoder, names.get(fmt, ""), None)
        if function is not None:
            decoded = function(data, width, height)
            if isinstance(decoded, (bytes, bytearray, memoryview)) and len(decoded) == width * height * 4:
                # texture2ddecoder returns BGRA.
                src = memoryview(decoded)
                rgba = bytearray(len(decoded))
                rgba[0::4] = src[2::4]
                rgba[1::4] = src[1::4]
                rgba[2::4] = src[0::4]
                rgba[3::4] = src[3::4]
                return bytes(rgba)
    except Exception:
        pass
    # Blender commonly bundles NumPy. This vectorized implementation is much
    # faster than iterating over every 4x4 block and pixel in Python.
    return _decode_bc_numpy(data, width, height, fmt)


def _decode_bc_numpy(data, width, height, fmt):
    """Vectorized BC1-BC5 decoder. Returns None if NumPy is unavailable."""
    if fmt not in ("BC1", "BC2", "BC3", "BC4", "BC4S", "BC5", "BC5S"):
        return None
    try:
        import numpy as np
    except Exception:
        return None

    block_bytes = 8 if fmt in ("BC1", "BC4", "BC4S") else 16
    blocks_x = (width + 3) // 4
    blocks_y = (height + 3) // 4
    count = blocks_x * blocks_y
    needed = count * block_bytes
    if len(data) < needed:
        raise TextureError("DDS block data truncated for %s: expected %d bytes, have %d" % (fmt, needed, len(data)))
    blocks = np.frombuffer(memoryview(data)[:needed], dtype=np.uint8).reshape((count, block_bytes))
    rows = np.arange(count, dtype=np.int64)[:, None]
    pixel_ids = np.arange(16, dtype=np.uint64)[None, :]

    def expand565(values):
        values = values.astype(np.uint16, copy=False)
        red = (values >> 11) & 31
        green = (values >> 5) & 63
        blue = values & 31
        return np.stack(((red * 255 + 15) // 31,
                         (green * 255 + 31) // 63,
                         (blue * 255 + 15) // 31), axis=-1).astype(np.uint8)

    def decode_color(block_data, force_four=False):
        c0 = block_data[:, 0].astype(np.uint16) | (block_data[:, 1].astype(np.uint16) << 8)
        c1 = block_data[:, 2].astype(np.uint16) | (block_data[:, 3].astype(np.uint16) << 8)
        rgb0, rgb1 = expand565(c0), expand565(c1)
        palette = np.empty((count, 4, 4), dtype=np.uint8)
        palette[:, 0, :3], palette[:, 1, :3] = rgb0, rgb1
        palette[:, 0, 3] = 255
        palette[:, 1, 3] = 255
        four = (c0 > c1) | force_four
        c2_four = ((rgb0.astype(np.uint16) * 2 + rgb1.astype(np.uint16) + 1) // 3).astype(np.uint8)
        c3_four = ((rgb0.astype(np.uint16) + rgb1.astype(np.uint16) * 2 + 1) // 3).astype(np.uint8)
        c2_three = ((rgb0.astype(np.uint16) + rgb1.astype(np.uint16) + 1) // 2).astype(np.uint8)
        palette[:, 2, :3] = np.where(four[:, None], c2_four, c2_three)
        palette[:, 3, :3] = np.where(four[:, None], c3_four, 0)
        palette[:, 2, 3] = 255
        palette[:, 3, 3] = np.where(four, 255, 0)
        bits = (block_data[:, 4].astype(np.uint32) |
                (block_data[:, 5].astype(np.uint32) << 8) |
                (block_data[:, 6].astype(np.uint32) << 16) |
                (block_data[:, 7].astype(np.uint32) << 24))
        indices = ((bits[:, None] >> (2 * np.arange(16, dtype=np.uint32)[None, :])) & 3).astype(np.int64)
        return palette[rows, indices]

    def decode_alpha(block_data, signed=False):
        a0_raw = block_data[:, 0].astype(np.int16)
        a1_raw = block_data[:, 1].astype(np.int16)
        if signed:
            a0 = np.where(a0_raw >= 128, a0_raw - 256, a0_raw)
            a1 = np.where(a1_raw >= 128, a1_raw - 256, a1_raw)
        else:
            a0, a1 = a0_raw, a1_raw
        palette = np.empty((count, 8), dtype=np.int16)
        palette[:, 0], palette[:, 1] = a0, a1
        greater = a0 > a1
        for step in range(1, 7):
            value = ((7 - step) * a0 + step * a1) // 7
            palette[:, step + 1] = value
        for step in range(1, 5):
            value = ((5 - step) * a0 + step * a1) // 5
            palette[:, step + 1] = np.where(greater, palette[:, step + 1], value)
        palette[:, 6] = np.where(greater, palette[:, 6], 0 if not signed else -127)
        palette[:, 7] = np.where(greater, palette[:, 7], 255 if not signed else 127)
        bits = np.zeros(count, dtype=np.uint64)
        for byte_index in range(6):
            bits |= block_data[:, byte_index + 2].astype(np.uint64) << (8 * byte_index)
        indices = ((bits[:, None] >> (3 * pixel_ids)) & 7).astype(np.int64)
        values = palette[rows, indices].astype(np.float32)
        if signed:
            values = np.clip(np.rint((values / 127.0 * 0.5 + 0.5) * 255.0), 0, 255)
        return values.astype(np.uint8)

    if fmt == "BC1":
        pixels = decode_color(blocks)
    elif fmt == "BC2":
        pixels = decode_color(blocks[:, 8:16], force_four=True)
        alpha_bits = np.zeros(count, dtype=np.uint64)
        for byte_index in range(8):
            alpha_bits |= blocks[:, byte_index].astype(np.uint64) << (8 * byte_index)
        alpha = (((alpha_bits[:, None] >> (4 * pixel_ids)) & 15) * 17).astype(np.uint8)
        pixels[:, :, 3] = alpha
    elif fmt == "BC3":
        pixels = decode_color(blocks[:, 8:16], force_four=True)
        pixels[:, :, 3] = decode_alpha(blocks[:, :8])
    elif fmt in ("BC4", "BC4S"):
        red = decode_alpha(blocks, signed=(fmt == "BC4S"))
        pixels = np.empty((count, 16, 4), dtype=np.uint8)
        pixels[:, :, 0] = red
        pixels[:, :, 1] = red
        pixels[:, :, 2] = red
        pixels[:, :, 3] = 255
    elif fmt in ("BC5", "BC5S"):
        red = decode_alpha(blocks[:, :8], signed=(fmt == "BC5S")).astype(np.float32)
        green = decode_alpha(blocks[:, 8:16], signed=(fmt == "BC5S")).astype(np.float32)
        nx, ny = red / 127.5 - 1.0, green / 127.5 - 1.0
        blue = np.rint((np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny)) * 0.5 + 0.5) * 255.0)
        pixels = np.empty((count, 16, 4), dtype=np.uint8)
        pixels[:, :, 0] = red.astype(np.uint8)
        pixels[:, :, 1] = green.astype(np.uint8)
        pixels[:, :, 2] = np.clip(blue, 0, 255).astype(np.uint8)
        pixels[:, :, 3] = 255
    else:
        return None

    tiled = pixels.reshape((blocks_y, blocks_x, 4, 4, 4)).transpose((0, 2, 1, 3, 4))
    image = tiled.reshape((blocks_y * 4, blocks_x * 4, 4))[:height, :width, :].copy()
    return image.tobytes()


def _decode_bc(data, width, height, fmt):
    block_bytes = 8 if fmt in ("BC1", "BC4", "BC4S") else 16
    needed = ((width + 3) // 4) * ((height + 3) // 4) * block_bytes
    if len(data) < needed:
        raise TextureError("DDS block data truncated for %s: expected %d bytes, have %d" % (fmt, needed, len(data)))
    out = bytearray(width * height * 4)
    blocks_x, blocks_y = (width + 3) // 4, (height + 3) // 4
    pos = 0
    for by in range(blocks_y):
        for bx in range(blocks_x):
            block = data[pos:pos + block_bytes]
            pos += block_bytes
            if fmt == "BC1":
                pixels = _decode_color_block(block)
            elif fmt == "BC2":
                alpha_bits = int.from_bytes(block[:8], "little")
                colors = _decode_color_block(block[8:16], force_four=True)
                pixels = []
                for i, color in enumerate(colors):
                    a = ((alpha_bits >> (4 * i)) & 15) * 17
                    pixels.append((color[0], color[1], color[2], a))
            elif fmt == "BC3":
                alphas = _decode_alpha_block(block[:8])
                colors = _decode_color_block(block[8:16], force_four=True)
                pixels = [(colors[i][0], colors[i][1], colors[i][2], alphas[i]) for i in range(16)]
            elif fmt in ("BC4", "BC4S"):
                reds = _decode_alpha_block(block, signed=(fmt == "BC4S"))
                pixels = [(v, v, v, 255) for v in reds]
            elif fmt in ("BC5", "BC5S"):
                reds = _decode_alpha_block(block[:8], signed=(fmt == "BC5S"))
                greens = _decode_alpha_block(block[8:16], signed=(fmt == "BC5S"))
                pixels = []
                for r, g in zip(reds, greens):
                    nx, ny = r / 127.5 - 1.0, g / 127.5 - 1.0
                    nz = (max(0.0, 1.0 - nx * nx - ny * ny)) ** 0.5
                    b = int(max(0, min(255, round((nz * 0.5 + 0.5) * 255))))
                    pixels.append((r, g, b, 255))
            else:
                raise TextureError("Unsupported BC format: " + fmt)
            _put_block(out, width, height, bx, by, pixels)
    return bytes(out)


def _mask_channel(value, mask, default):
    if not mask:
        return default
    shift = (mask & -mask).bit_length() - 1
    bits = mask >> shift
    raw = (value & mask) >> shift
    return int((raw * 255 + bits // 2) // bits) if bits else default


def _decode_uncompressed(data, width, height, bpp, masks, byte_order="little"):
    bytes_per_pixel = bpp // 8
    if bytes_per_pixel not in (1, 2, 3, 4):
        raise TextureError("Unsupported uncompressed DDS bit depth: %d" % bpp)
    needed = width * height * bytes_per_pixel
    if len(data) < needed:
        raise TextureError("Uncompressed DDS pixel data is truncated")
    rm, gm, bm, am = masks
    out = bytearray(width * height * 4)
    for i in range(width * height):
        p = i * bytes_per_pixel
        value = int.from_bytes(data[p:p + bytes_per_pixel], byte_order)
        o = i * 4
        if bpp == 8 and not gm and not bm:
            r = g = b = data[p]
        else:
            r = _mask_channel(value, rm, 0)
            g = _mask_channel(value, gm, 0)
            b = _mask_channel(value, bm, 0)
        a = _mask_channel(value, am, 255)
        out[o:o + 4] = bytes((r, g, b, a))
    return bytes(out)


def _downscale_nearest(rgba, width, height, max_side):
    if not max_side or max(width, height) <= max_side:
        return rgba, width, height
    scale = max(width / max_side, height / max_side)
    nw, nh = max(1, int(round(width / scale))), max(1, int(round(height / scale)))
    # Blender normally ships NumPy; use its vectorized indexing when available.
    try:
        import numpy as np
        src = np.frombuffer(rgba, dtype=np.uint8).reshape((height, width, 4))
        xs = np.minimum(width - 1, ((np.arange(nw, dtype=np.float64) + 0.5) * width / nw).astype(np.int64))
        ys = np.minimum(height - 1, ((np.arange(nh, dtype=np.float64) + 0.5) * height / nh).astype(np.int64))
        out = src[ys[:, None], xs[None, :], :].copy()
        return out.tobytes(), nw, nh
    except Exception:
        pass
    out = bytearray(nw * nh * 4)
    x_offsets = [min(width - 1, int((x + 0.5) * width / nw)) * 4 for x in range(nw)]
    for y in range(nh):
        sy = min(height - 1, int((y + 0.5) * height / nh))
        src_row = memoryview(rgba)[sy * width * 4:(sy + 1) * width * 4]
        dst_start = y * nw * 4
        for x, sx in enumerate(x_offsets):
            di = dst_start + x * 4
            out[di:di + 4] = src_row[sx:sx + 4]
    return bytes(out), nw, nh


def decode_dds(dds: bytes, max_side=2048):
    if len(dds) < 128 or dds[:4] != b"DDS ":
        raise TextureError("Invalid DDS header")
    if _u32(dds, 4) != 124:
        raise TextureError("Unsupported DDS header size")
    height, width = _u32(dds, 12), _u32(dds, 16)
    if width <= 0 or height <= 0 or width > 32768 or height > 32768 or width * height > 268_435_456:
        raise TextureError("Invalid DDS dimensions %dx%d" % (width, height))
    pf_flags, fourcc, bits = _u32(dds, 80), dds[84:88], _u32(dds, 88)
    masks = (_u32(dds, 92), _u32(dds, 96), _u32(dds, 100), _u32(dds, 104))
    mip_count = max(1, min(16, _u32(dds, 28) or 1))
    offset = 128
    dxgi = None
    if (pf_flags & 0x4) and fourcc == b"DX10":
        if len(dds) < 148:
            raise TextureError("Truncated DDS DX10 header")
        dxgi = _u32(dds, 128)
        offset = 148

    dxgi_map = {
        70: "BC1", 71: "BC1", 72: "BC1",
        73: "BC2", 74: "BC2", 75: "BC2",
        76: "BC3", 77: "BC3", 78: "BC3",
        79: "BC4", 80: "BC4", 81: "BC4S",
        82: "BC5", 83: "BC5", 84: "BC5S",
        97: "BC7", 98: "BC7", 99: "BC7",
    }
    fourcc_map = {b"DXT1": "BC1", b"DXT2": "BC2", b"DXT3": "BC2", b"DXT4": "BC3",
                  b"DXT5": "BC3", b"ATI1": "BC4", b"BC4U": "BC4", b"BC4S": "BC4S",
                  b"ATI2": "BC5", b"BC5U": "BC5", b"BC5S": "BC5S"}
    if dxgi is not None:
        fmt = dxgi_map.get(dxgi)
        if dxgi in (94, 95, 96): fmt = "BC6H"
        if dxgi in (28, 29, 27, 87, 88, 61, 49, 10, 2):
            fmt = "RGBA16F" if dxgi == 10 else "RGBA32F" if dxgi == 2 else "UNCOMPRESSED"
    elif pf_flags & 0x4:
        fmt = fourcc_map.get(fourcc)
        if fmt is None:
            legacy_code = struct.unpack("<I", fourcc)[0]
            if legacy_code == 113: fmt = "RGBA16F"
            elif legacy_code == 116: fmt = "RGBA32F"
            else: raise TextureError("Unsupported DDS FourCC: %r" % fourcc)
    else:
        fmt = "UNCOMPRESSED"

    def level_size(w, h):
        if fmt in ("BC1", "BC4", "BC4S"):
            return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8
        if fmt in ("BC2", "BC3", "BC5", "BC5S", "BC6H", "BC7"):
            return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
        if fmt == "RGBA16F": return w * h * 8
        if fmt == "RGBA32F": return w * h * 16
        return w * h * max(1, bits // 8)

    # Select an existing mip instead of decoding a huge top level when possible.
    selected = 0
    w, h, mip_offset = width, height, offset
    for level in range(mip_count):
        size = level_size(w, h)
        if mip_offset + size > len(dds):
            break
        selected = level
        if not max_side or max(w, h) <= max_side:
            break
        mip_offset += size
        w, h = max(1, w // 2), max(1, h // 2)
    if selected == 0:
        w, h, mip_offset = width, height, offset
    else:
        w, h = max(1, width >> selected), max(1, height >> selected)
        mip_offset = offset
        for level in range(selected):
            mip_offset += level_size(max(1, width >> level), max(1, height >> level))
    size = level_size(w, h)
    if mip_offset + size > len(dds):
        raise TextureError("DDS level data is truncated (%s, %dx%d)" % (fmt, w, h))
    payload = dds[mip_offset:mip_offset + size]

    if fmt in ("BC1", "BC2", "BC3", "BC4", "BC4S", "BC5", "BC5S"):
        rgba = _decode_bc_fast(payload, w, h, fmt)
        if rgba is None:
            rgba = _decode_bc(payload, w, h, fmt)
    elif fmt == "BC7" or fmt == "BC6H":
        try:
            import texture2ddecoder
        except Exception as exc:
            raise TextureError("DDS %s needs optional package 'texture2ddecoder' in Blender Python (%s)" % (fmt, exc))
        if fmt == "BC7": decoded = texture2ddecoder.decode_bc7(payload, w, h)
        else: decoded = texture2ddecoder.decode_bc6(payload, w, h)
        # texture2ddecoder returns BGRA bytes.
        rgba_buf = bytearray(len(decoded))
        for i in range(0, len(decoded), 4):
            rgba_buf[i:i+4] = bytes((decoded[i+2], decoded[i+1], decoded[i], decoded[i+3]))
        rgba = bytes(rgba_buf)
    elif fmt in ("RGBA16F", "RGBA32F"):
        # Convert HDR float channels to displayable 8-bit for Blender's standard image datablock.
        channels = 4
        step = 2 if fmt == "RGBA16F" else 4
        rgba_buf = bytearray(w * h * 4)
        for i in range(w * h * 4):
            if fmt == "RGBA16F":
                import struct as _struct
                v = _struct.unpack_from("<e", payload, i * 2)[0]
            else:
                v = struct.unpack_from("<f", payload, i * 4)[0]
            if i % 4 == 3:
                rgba_buf[i] = int(max(0, min(255, round(v * 255))))
            else:
                v = max(0.0, v)
                v = v / (1.0 + v)
                v = 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1 / 2.4)) - 0.055
                rgba_buf[i] = int(max(0, min(255, round(v * 255))))
        rgba = bytes(rgba_buf)
    elif fmt == "UNCOMPRESSED":
        if dxgi is not None:
            if dxgi in (87, 88):
                masks, bits = (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000 if dxgi == 87 else 0), 32
            elif dxgi in (28, 29, 27):
                masks, bits = (0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000), 32
            elif dxgi == 61: masks, bits = (0xFF, 0, 0, 0), 8
            elif dxgi == 49: masks, bits = (0x00FF, 0xFF00, 0, 0), 16
        rgba = _decode_uncompressed(payload, w, h, bits, masks)
    else:
        raise TextureError("Unsupported DDS format %s" % fmt)

    rgba, w, h = _downscale_nearest(rgba, w, h, max_side)
    return {"width": w, "height": h, "rgba": rgba, "format": fmt,
            "source_width": width, "source_height": height, "mip_level": selected}


def decode_bmap_file(path, max_side=2048):
    with open(path, "rb") as handle:
        blob = handle.read()
    kind, payload, container_info = extract_image_from_bmap(blob)
    if kind == "DDS":
        result = decode_dds(payload, max_side=max_side)
    else:
        result = decode_tga(payload, max_side=max_side, offset=container_info.get("tga_offset", 0))
    result["container"] = container_info
    result["source_path"] = path
    return result


def texture_role(path):
    """Infer Wreckfest texture roles from canonical suffixes."""
    stem = os.path.splitext(os.path.basename(str(path).replace("\\", "/")))[0].casefold()
    if "glow" in stem and re.search(r"_c\d*$", stem): return "emission"
    if re.search(r"_ao_c$|_ao$", stem): return "ao"
    # WF1 NS maps: RG tangent normal, B AO, A roughness.
    if stem.endswith(("_nr", "_ns")): return "normal_rough_ao"
    if stem.endswith("_n"): return "normal"
    if stem.endswith("_dp"): return "height"
    if stem.endswith("_s"): return "specular"
    if re.search(r"_c\d*$", stem) or "livery" in stem: return "color"
    return "unknown"


def discover_game_asset_roots(vehicle_folder, configured_root=""):
    """Return only useful texture roots; never scan an entire game install recursively."""
    roots = []

    def add(path):
        if not path:
            return
        path = os.path.abspath(os.path.expanduser(path))
        if os.path.isdir(path):
            key = os.path.normcase(os.path.realpath(path))
            if all(os.path.normcase(os.path.realpath(item)) != key for item in roots):
                roots.append(path)

    configured = os.path.abspath(os.path.expanduser(configured_root)) if configured_root else ""
    if configured:
        add(configured)
        if os.path.basename(configured).casefold() == "data":
            add(os.path.dirname(configured))
        elif os.path.isdir(os.path.join(configured, "data")):
            add(os.path.join(configured, "data"))
    current = os.path.abspath(vehicle_folder) if vehicle_folder else ""
    for _ in range(16):
        if not current:
            break
        if os.path.basename(current).casefold() == "data":
            add(os.path.dirname(current))
            add(current)
        elif os.path.isdir(os.path.join(current, "data")):
            add(current)
            add(os.path.join(current, "data"))
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    add(vehicle_folder)
    return roots


class TextureResolver:
    """Fast case-insensitive resolver with bounded indexing and persistent PNG cache."""
    def __init__(self, root, max_side=2048, pack=True, search_roots=None):
        self.root = os.path.abspath(root) if root else ""
        ordered = [self.root] + list(search_roots or ())
        self.roots = []
        seen = set()
        for path in ordered:
            if path and os.path.isdir(path):
                normalized = os.path.normcase(os.path.realpath(path))
                if normalized not in seen:
                    self.roots.append(os.path.abspath(path))
                    seen.add(normalized)
        self.max_side = int(max_side or 0)
        self.pack = bool(pack)
        self._index = None
        self._resolve_cache = {}
        self._images = {}
        self.loaded = 0
        self.cache_hits = 0
        self.disk_cache_hits = 0
        self.indexed_files = 0
        self.loaded_paths = []
        self.missing = []
        self.errors = []
        self._search_dirs = self._build_search_dirs()
        self.png_cache_dir = os.path.join(tempfile.gettempdir(), "WreckfestVHCL_TextureCache")
        try:
            os.makedirs(self.png_cache_dir, exist_ok=True)
        except OSError:
            self.png_cache_dir = tempfile.gettempdir()

    @staticmethod
    def _relative_internal(raw):
        return str(raw).replace("\\", "/").lstrip("/")

    def _direct_candidates(self, raw):
        parts = self._relative_internal(raw).split("/")
        for root in self.roots:
            yield os.path.join(root, *parts)
            if parts and parts[0].casefold() == "data":
                yield os.path.join(root, *parts[1:])

    def _build_search_dirs(self):
        """Index the model folder and known shared texture folders only."""
        dirs = []

        def add(path):
            if path and os.path.isdir(path):
                real = os.path.normcase(os.path.realpath(path))
                if all(os.path.normcase(os.path.realpath(x)) != real for x in dirs):
                    dirs.append(os.path.abspath(path))

        # The selected vehicle art folder is typically small and contains its local BMAPs.
        add(self.root)
        for root in self.roots:
            base = root
            data_dir = base if os.path.basename(base).casefold() == "data" else os.path.join(base, "data")
            if os.path.isdir(data_dir):
                add(os.path.join(data_dir, "art", "textures"))
                add(os.path.join(data_dir, "vehicle", "shared", "art"))
            # A user may set Game asset root directly to a data/art/textures folder.
            if os.path.basename(base).casefold() in ("textures", "art"):
                add(base)
        # If selected root is one level above an art directory, include that art directory.
        if self.root:
            for candidate in (os.path.join(self.root, "art"), os.path.join(self.root, "textures")):
                add(candidate)
        return dirs

    def _build_index(self):
        """Build a small, shallow fallback index; never walk the full game tree."""
        index = {}
        ignored = {".git", "__pycache__", "cache", "shadercache", "temp", "packed", "shader_cache"}
        max_files = 50000
        indexed = 0

        def scan_one(root_index, base, relative_root, depth):
            nonlocal indexed
            try:
                with os.scandir(base) as entries:
                    subdirs = []
                    for entry in entries:
                        if indexed >= max_files:
                            return subdirs
                        try:
                            if entry.is_file(follow_symlinks=False) and entry.name.casefold().endswith(".bmap"):
                                full = os.path.abspath(entry.path)
                                index.setdefault(entry.name.casefold(), []).append((root_index, relative_root, full))
                                indexed += 1
                            elif depth > 0 and entry.is_dir(follow_symlinks=False) and entry.name.casefold() not in ignored:
                                subdirs.append(entry.path)
                        except OSError:
                            continue
                    return subdirs
            except OSError:
                return []

        for root_index, root in enumerate(self._search_dirs):
            # Standard Wreckfest art folders are flat. A single child level is
            # enough for common mod layouts and avoids recursive scans of data/.
            children = scan_one(root_index, root, root, 1)
            for child in children:
                scan_one(root_index, child, root, 0)
                if indexed >= max_files:
                    break
            if indexed >= max_files:
                break
        for values in index.values():
            values.sort(key=lambda item: (item[0], len(os.path.relpath(item[2], item[1])), item[2].casefold()))
        self._index = index
        self.indexed_files = indexed

    def resolve(self, internal_path):
        raw = str(internal_path or "").strip().replace("\\", "/")
        if not raw:
            return None
        if not raw.casefold().endswith(".bmap"):
            raw += ".bmap"
        if os.path.isabs(raw):
            return os.path.abspath(raw) if os.path.isfile(raw) else None
        cache_key = raw.casefold()
        if cache_key in self._resolve_cache:
            return self._resolve_cache[cache_key]
        for candidate in self._direct_candidates(raw):
            if os.path.isfile(candidate):
                found = os.path.abspath(candidate)
                self._resolve_cache[cache_key] = found
                return found
        # Fallback is bounded to model-local + standard shared texture directories.
        if self._index is None:
            self._build_index()
        matches = self._index.get(os.path.basename(raw).casefold(), [])
        if not matches:
            self._resolve_cache[cache_key] = None
            return None
        rel_internal = self._relative_internal(raw).casefold()
        def score(item):
            root_index, root, full = item
            rel = os.path.relpath(full, root).replace("\\", "/").casefold()
            exact = 0 if rel == rel_internal or rel.endswith("/" + rel_internal) else 1
            if os.path.basename(root).casefold() == "data" and rel_internal.startswith("data/"):
                exact = 0 if rel == rel_internal[5:] else exact
            return (exact, root_index, len(rel), full.casefold())
        found = sorted(matches, key=score)[0][2]
        self._resolve_cache[cache_key] = found
        return found

    def companion_paths(self, color_reference):
        raw = str(color_reference or "").strip().replace("\\", "/")
        leaf = os.path.basename(raw)
        stem = os.path.splitext(leaf)[0]
        if not re.search(r"_c\d*$", stem, re.IGNORECASE):
            return []
        base = re.sub(r"_c\d*$", "", stem, flags=re.IGNORECASE)
        directory = os.path.dirname(raw)
        suffixes = ("_nr", "_ns", "_ao_c", "_ao", "_n", "_s", "_dp", "_glow_c", "_glowlit_c")
        found, seen = [], set()
        for suffix in suffixes:
            candidate = os.path.join(directory, base + suffix + ".bmap").replace("\\", "/")
            resolved = self.resolve(candidate)
            if resolved and os.path.normcase(resolved) not in seen:
                found.append((suffix, resolved))
                seen.add(os.path.normcase(resolved))
        return found

    def vehicle_skin_paths(self):
        """Find the default skin set for #car_body in the selected vehicle art folder."""
        candidates = ("skin01_c5.bmap", "skin01_n.bmap", "skin01_s.bmap", "skin_ao_c.bmap")
        result = []
        for name in candidates:
            resolved = self.resolve(name)
            if resolved:
                result.append(resolved)
        return result

    def _png_cache_path(self, resolved, stat, role_key):
        source_key = "|".join(("bmap-cache-v3", os.path.normcase(os.path.realpath(resolved)), str(stat.st_size),
                               str(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9))),
                               str(self.max_side), role_key))
        digest = hashlib.sha1(source_key.encode("utf-8", "replace")).hexdigest()
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(resolved))[0])[:48]
        return os.path.join(self.png_cache_dir, "{}_{}.png".format(stem, digest))

    def load(self, internal_path, semantic=None, bpy_module=None):
        if bpy_module is None:
            import bpy as bpy_module
        resolved = self.resolve(internal_path)
        if not resolved:
            key = str(internal_path)
            if key not in self.missing:
                self.missing.append(key)
            return None
        try:
            stat = os.stat(resolved)
        except OSError as exc:
            self.errors.append("{}: {}".format(resolved, exc))
            return None
        role_key = semantic or texture_role(internal_path)
        image_key = (os.path.normcase(resolved), stat.st_size,
                     getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)), self.max_side, role_key)
        image = self._images.get(image_key)
        if image is not None:
            self.cache_hits += 1
            self._set_colorspace(image, role_key)
            return image
        try:
            png_path = self._png_cache_path(resolved, stat, role_key)
            meta_path = png_path + ".json"
            metadata = None
            if os.path.isfile(png_path) and os.path.getsize(png_path) > 64 and os.path.isfile(meta_path):
                try:
                    import json
                    with open(meta_path, "r", encoding="utf-8") as handle:
                        metadata = json.load(handle)
                    self.disk_cache_hits += 1
                except Exception:
                    metadata = None
            if metadata is None:
                decoded = decode_bmap_file(resolved, self.max_side)
                container_meta = decoded.get("container", {})
                if container_meta.get("crc_checked") and not container_meta.get("crc_ok", True):
                    self.errors.append("{}: BMAP CRC32C mismatch in {} block(s)".format(
                        resolved, container_meta.get("crc_failures", [])))
                write_rgba_png(png_path, decoded["width"], decoded["height"], decoded["rgba"])
                alpha_bytes = decoded["rgba"][3::4]
                metadata = {
                    "format": decoded.get("format", "unknown"),
                    "width": int(decoded["width"]), "height": int(decoded["height"]),
                    "source_width": int(decoded.get("source_width", decoded["width"])),
                    "source_height": int(decoded.get("source_height", decoded["height"])),
                    "mip_level": int(decoded.get("mip_level", 0)),
                    "has_alpha": alpha_bytes != (b"\xff" * len(alpha_bytes)),
                    "wrapper_version": int(container_meta.get("wrapper_version") or 0),
                    "crc_ok": bool(container_meta.get("crc_ok", True)),
                    "crc_checked": bool(container_meta.get("crc_checked", False)),
                }
                import json
                with open(meta_path, "w", encoding="utf-8") as handle:
                    json.dump(metadata, handle, ensure_ascii=False)
            image = bpy_module.data.images.load(png_path, check_existing=True)
            image.name = "WF_TEX_{}".format(os.path.splitext(os.path.basename(resolved))[0])
            image.alpha_mode = "STRAIGHT"
            self._set_colorspace(image, role_key)
            image["wreckfest_source_bmap"] = resolved
            image["wreckfest_cached_png"] = png_path
            image["wreckfest_texture_role"] = role_key
            image["wreckfest_dds_format"] = metadata.get("format", "unknown")
            image["wreckfest_source_dimensions"] = [metadata.get("source_width", image.size[0]),
                                                       metadata.get("source_height", image.size[1])]
            image["wreckfest_mip_level"] = int(metadata.get("mip_level", 0))
            image["wreckfest_has_alpha"] = bool(metadata.get("has_alpha", False))
            image["wreckfest_bmap_wrapper"] = int(metadata.get("wrapper_version", 0))
            image["wreckfest_bmap_crc_ok"] = bool(metadata.get("crc_ok", True))
            if self.pack:
                try:
                    image.pack()
                except Exception as exc:
                    self.errors.append("{}: could not pack image: {}".format(resolved, exc))
            self._images[image_key] = image
            self.loaded += 1
            self.loaded_paths.append({"source": resolved, "role": role_key, "image": image.name})
            return image
        except Exception as exc:
            message = "{}: {}".format(resolved, exc)
            if message not in self.errors:
                self.errors.append(message)
            return None

    @staticmethod
    def _set_colorspace(image, role):
        try:
            image.colorspace_settings.name = "Non-Color" if role in (
                "normal", "normal_rough_ao", "ao", "specular", "height", "misc") else "sRGB"
        except Exception:
            pass


def decoder_backend():
    """Describe the fastest BCn backend available in this Python environment."""
    try:
        import texture2ddecoder  # noqa: F401
        return "texture2ddecoder (native C)"
    except Exception:
        pass
    try:
        import numpy  # noqa: F401
        return "NumPy vectorized"
    except Exception:
        return "pure Python fallback (slow; install NumPy or texture2ddecoder)"


def self_test():
    """Small format self-test independent of Blender."""
    # 4x4 BC1 block, opaque red endpoint repeated across the whole block.
    block = struct.pack("<HHI", 0xF800, 0x07E0, 0)
    rgba = _decode_bc(block, 4, 4, "BC1")
    assert len(rgba) == 64 and rgba[:3] == bytes((255, 0, 0))
    # CRC known vector is tested in vhcl_format.
    return True
