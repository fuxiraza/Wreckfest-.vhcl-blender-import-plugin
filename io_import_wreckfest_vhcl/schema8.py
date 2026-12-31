# -*- coding: utf-8 -*-
"""Schema 8: AES-GCM (IV de 20 bytes) sobre blocos [tamanho][CRC32C][LZ4].

AES-CTR + GHASH em Python puro (o Python do Blender não traz 'cryptography').
Chave e IV derivam dos 20 bytes do cabeçalho (rotina 0xF9F7D0 do
Wreckfest.exe x86). A tag GCM gravada é a tag real XOR uma máscara fixa.
"""
import struct

def _xt(a): return ((a << 1) ^ (0x1B if a & 0x80 else 0)) & 0xFF

def _tables():
    exp, log = [0] * 256, [0] * 256
    x = 1
    for i in range(255):
        exp[i], log[x] = x, i
        x ^= _xt(x)
    sbox = []
    for i in range(256):
        q = exp[(255 - log[i]) % 255] if i else 0
        s = q
        for r in range(1, 5):
            s ^= ((q << r) | (q >> (8 - r))) & 0xFF
        sbox.append(s ^ 0x63)
    t0 = [(_xt(s) << 24) | (s << 16) | (s << 8) | (_xt(s) ^ s) for s in sbox]
    rot = lambda t: [((v >> 8) | (v << 24)) & 0xFFFFFFFF for v in t]
    t1 = rot(t0); t2 = rot(t1); t3 = rot(t2)
    return sbox, t0, t1, t2, t3

_S, _T0, _T1, _T2, _T3 = _tables()

def _expand(key):
    nk = len(key) // 4
    rounds = nk + 6
    w = list(struct.unpack(">%dI" % nk, key))
    rcon = 1
    sub = lambda v: (_S[v >> 24] << 24) | (_S[(v >> 16) & 255] << 16) | (_S[(v >> 8) & 255] << 8) | _S[v & 255]
    for i in range(nk, 4 * (rounds + 1)):
        t = w[-1]
        if i % nk == 0:
            t = sub(((t << 8) | (t >> 24)) & 0xFFFFFFFF) ^ (rcon << 24)
            rcon = _xt(rcon)
        elif nk > 6 and i % nk == 4:
            t = sub(t)
        w.append(w[i - nk] ^ t)
    return w, rounds

def _encrypt(block, w, rounds):
    T0, T1, T2, T3, S = _T0, _T1, _T2, _T3, _S
    a, b, c, d = (v ^ k for v, k in zip(struct.unpack(">4I", block), w[:4]))
    k = 4
    for _ in range(rounds - 1):
        a, b, c, d = (
            T0[a >> 24] ^ T1[(b >> 16) & 255] ^ T2[(c >> 8) & 255] ^ T3[d & 255] ^ w[k],
            T0[b >> 24] ^ T1[(c >> 16) & 255] ^ T2[(d >> 8) & 255] ^ T3[a & 255] ^ w[k + 1],
            T0[c >> 24] ^ T1[(d >> 16) & 255] ^ T2[(a >> 8) & 255] ^ T3[b & 255] ^ w[k + 2],
            T0[d >> 24] ^ T1[(a >> 16) & 255] ^ T2[(b >> 8) & 255] ^ T3[c & 255] ^ w[k + 3])
        k += 4
    f = lambda p, q, r, s: (S[p >> 24] << 24) | (S[(q >> 16) & 255] << 16) | (S[(r >> 8) & 255] << 8) | S[s & 255]
    return struct.pack(">4I", f(a, b, c, d) ^ w[k], f(b, c, d, a) ^ w[k + 1],
                       f(c, d, a, b) ^ w[k + 2], f(d, a, b, c) ^ w[k + 3])

def _gmul(x, y):
    z, v = 0, y
    for i in range(127, -1, -1):
        if (x >> i) & 1:
            z ^= v
        v = (v >> 1) ^ (0xE1 << 120) if v & 1 else v >> 1
    return z

def _j0(iv, h):
    if len(iv) == 12:
        return int.from_bytes(iv + b"\0\0\0\1", "big")
    data = iv + b"\0" * (-len(iv) % 16) + struct.pack(">QQ", 0, len(iv) * 8)
    y = 0
    for i in range(0, len(data), 16):
        y = _gmul(y ^ int.from_bytes(data[i:i + 16], "big"), h)
    return y

_IV_XOR = bytes.fromhex("2c9af23308a1a74d03463a49357746141f5c25f5")
_KEY_XOR = bytes.fromhex("16ec64d11f9c90bcf78cea3f11d714f3")
_TAG_XOR = bytes.fromhex("68e1ffd58e7985534d47e54c6e48ab41")


def _xor(a, b):
    return bytes(i ^ j for i, j in zip(a, b))


def derive(header_hash):
    return _xor(header_hash, _KEY_XOR), _xor(header_hash, _IV_XOR)


def _ghash(data, h):
    table = []
    for pos in range(16):
        row = [0] * 256
        for bit in range(8):
            row[1 << bit] = _gmul((1 << bit) << (8 * (15 - pos)), h)
        for i in range(1, 256):
            row[i] = row[i & -i] ^ row[i & (i - 1)]
        table.append(row)
    y = 0
    for off in range(0, len(data), 16):
        block = data[off:off + 16].ljust(16, b"\0")
        v = (y ^ int.from_bytes(block, "big")).to_bytes(16, "big")
        y = 0
        for row, byte in zip(table, v):
            y ^= row[byte]
    y ^= len(data) * 8
    return _gmul(y, h)


def decrypt(header_hash, data, stored_tag):
    """Descriptografa e autentica; levanta ValueError se a tag não bater."""
    key, iv = derive(header_hash)
    w, rounds = _expand(key)
    h = int.from_bytes(_encrypt(bytes(16), w, rounds), "big")
    j0 = _j0(iv, h)
    ek0 = int.from_bytes(_encrypt(j0.to_bytes(16, "big"), w, rounds), "big")
    if (_ghash(data, h) ^ ek0).to_bytes(16, "big") != _xor(stored_tag, _TAG_XOR):
        raise ValueError("tag GCM não confere (arquivo corrompido ou de outro formato)")
    prefix, counter = (j0 >> 32).to_bytes(12, "big"), j0 & 0xFFFFFFFF
    stream = bytearray()
    for i in range(1, (len(data) + 15) // 16 + 1):
        stream += _encrypt(prefix + ((counter + i) & 0xFFFFFFFF).to_bytes(4, "big"), w, rounds)
    n = len(data)
    return (int.from_bytes(data, "big") ^ int.from_bytes(stream[:n], "big")).to_bytes(n, "big")
