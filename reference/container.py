"""Reader and writer for the EMBT tensor container (documented in docs/FORMAT.md).

One simple binary layout holds model weights, tokenizer test vectors and the
per-layer reference outputs, so the C++ side needs a single loader.
All integers are little-endian. Tensor data starts on a 64-byte boundary.
"""
import numbers
import struct
import numpy as np

MAGIC = b"EMBTENS1"
ALIGN = 64
DTYPES = {0: np.dtype("<f4"), 1: np.dtype("<i4"), 2: np.dtype("u1")}
DTYPE_CODE = {np.dtype("<f4"): 0, np.dtype("<i4"): 1, np.dtype("u1"): 2}


def _norm(a):
    a = np.ascontiguousarray(a)
    if a.dtype == np.float32: a = a.astype("<f4")
    elif a.dtype == np.int32: a = a.astype("<i4")
    if a.dtype not in DTYPE_CODE:
        raise ValueError(f"unsupported dtype {a.dtype}")
    return a


def write(path, tensors, meta=None):
    """tensors: dict name -> array (float32, int32 or uint8). meta: dict name -> int or float."""
    meta = meta or {}
    tensors = {k: _norm(v) for k, v in tensors.items()}
    head = bytearray(MAGIC)
    head += struct.pack("<I", len(meta))
    for k, v in meta.items():
        kb = k.encode()
        head += struct.pack("<I", len(kb)) + kb
        head += struct.pack("<Bq", 0, v) if isinstance(v, numbers.Integral) else struct.pack("<Bd", 1, v)
    head += struct.pack("<I", len(tensors))
    # The table's size depends only on names and ranks, so compute offsets first.
    table_size = sum(4 + len(k.encode()) + 4 + 4 + 8 * a.ndim + 8 for k, a in tensors.items())
    pos = -(-(len(head) + table_size) // ALIGN) * ALIGN
    offsets = {}
    for k, a in tensors.items():
        offsets[k] = pos
        pos = -(-(pos + a.nbytes) // ALIGN) * ALIGN
    for k, a in tensors.items():
        kb = k.encode()
        head += struct.pack("<I", len(kb)) + kb + struct.pack("<II", DTYPE_CODE[a.dtype], a.ndim)
        head += struct.pack(f"<{a.ndim}Q", *a.shape) + struct.pack("<Q", offsets[k])
    with open(path, "wb") as f:
        f.write(head)
        for k, a in tensors.items():
            f.write(b"\0" * (offsets[k] - f.tell()))
            f.write(a.tobytes())
        f.write(b"\0" * (pos - f.tell()))


def read(path):
    """Returns (tensors, meta). Raises ValueError on a malformed file."""
    buf = open(path, "rb").read()
    if buf[:8] != MAGIC: raise ValueError("bad magic")
    p = 8
    def take(fmt):
        nonlocal p
        n = struct.calcsize(fmt)
        if p + n > len(buf): raise ValueError("truncated header")
        r = struct.unpack_from(fmt, buf, p); p += n
        return r
    def name():
        n, = take("<I")
        if p + n > len(buf): raise ValueError("truncated header")
        s = buf[p:p + n].decode(); return s, n
    meta = {}
    n_meta, = take("<I")
    for _ in range(n_meta):
        s, n = name(); p += n
        t, = take("<B")
        if t not in (0, 1): raise ValueError("bad metadata type")
        v, = take("<q" if t == 0 else "<d")
        meta[s] = v
    out, tensors_at = {}, []
    n_t, = take("<I")
    for _ in range(n_t):
        s, n = name(); p += n
        code, nd = take("<II")
        if code not in DTYPES: raise ValueError("bad dtype")
        shape = take(f"<{nd}Q")
        off, = take("<Q")
        dt = DTYPES[code]
        count = 1
        for d in shape: count *= d  # Python ints: no overflow
        if s in out: raise ValueError(f"duplicate tensor {s}")
        if off % ALIGN or off + count * dt.itemsize > len(buf): raise ValueError(f"bad tensor {s}")
        tensors_at.append(off)
        out[s] = np.frombuffer(buf, dt, count, off).reshape(shape)
    if tensors_at and min(tensors_at) < p: raise ValueError("tensor data overlaps the header")
    return out, meta
