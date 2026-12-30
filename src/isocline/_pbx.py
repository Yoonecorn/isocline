"""Zero-dependency reader and loader for PBX v1 (.pbx) single-cell files.

Implements the PBX1 v1 binary specification using only Python's standard library
(`zlib`, `struct`, `json`, `base64`, `urllib.request`, `urllib.parse`, `tempfile`)
plus `numpy`, `scipy.sparse`, `pandas`, and `anndata`.

Delegates to `panbiota_atlas.PbxFile` when installed; otherwise reads directly
via `PbxReader`, supporting Zstandard cell chunks when `compression.zstd` or
`zstandard` is available and automatically falling back to deflate-raw gene
shards (pure stdlib `zlib`) for bit-identical sparse counts.
"""
from __future__ import annotations

import base64
import gzip
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import urllib.parse
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy import sparse

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")


_LEGACY_TRAJECTORY_COLS = frozenset({
    "pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate",
})


def _is_pbx_manifest_path(path_str: str) -> bool:
    low = path_str.lower()
    if not (low.endswith(".json") or low.endswith(".json.gz")):
        return False
    p = Path(path_str)
    if not p.is_file():
        return False
    try:
        raw = gzip.open(p, "rt", encoding="utf-8").read(512) if low.endswith(".gz") else p.read_text(encoding="utf-8")[:512]
        return '"pbx-manifest/v1"' in raw
    except Exception:
        return False


def _is_legacy_trajectory_key(k: str) -> bool:
    s = str(k)
    if s in _LEGACY_TRAJECTORY_COLS:
        return True
    if s.startswith("cell/") and s[5:] in _LEGACY_TRAJECTORY_COLS:
        return True
    if s.startswith("X_") and s[2:] in _LEGACY_TRAJECTORY_COLS:
        return True
    return False


def _strip_legacy_trajectory(adata):
    drop = [c for c in adata.obs.columns if _is_legacy_trajectory_key(c)]
    if drop:
        adata.obs.drop(columns=drop, inplace=True)
    if hasattr(adata, "obsm") and adata.obsm is not None:
        for k in [k for k in list(adata.obsm.keys()) if _is_legacy_trajectory_key(k)]:
            del adata.obsm[k]
    if hasattr(adata, "uns") and adata.uns is not None:
        for k in [k for k in list(adata.uns.keys()) if _is_legacy_trajectory_key(k)]:
            del adata.uns[k]
        for mk in ("pbx", "pbx_meta"):
            md = adata.uns.get(mk)
            if isinstance(md, dict) and isinstance(md.get("tools"), dict):
                md["tools"].pop("rheon", None)
    return adata


class _PbxTable:
    """Zero-dependency lightweight container matching AnnData's read-only surface for `.pbx` without requiring `anndata`."""
    def __init__(self, X: sparse.csr_matrix, obs: pd.DataFrame, var: pd.DataFrame, obsm: dict[str, np.ndarray] | None = None, uns: dict[str, Any] | None = None):
        self.X = X
        self.obs = obs
        self.var = var
        self.obsm = {} if obsm is None else obsm
        self.uns = {} if uns is None else uns
        self.isbacked = False

    @property
    def n_obs(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_vars(self) -> int:
        return int(self.X.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_obs, self.n_vars)

    @property
    def obs_names(self) -> pd.Index:
        return self.obs.index

    @property
    def var_names(self) -> pd.Index:
        return self.var.index

    def subset_obs(self, mask: np.ndarray) -> "_PbxTable":
        return _PbxTable(
            X=self.X[mask].tocsr(),
            obs=self.obs.iloc[mask].copy(),
            var=self.var.copy(),
            obsm={k: v[mask] for k, v in self.obsm.items()},
            uns=dict(self.uns),
        )


def safe_round_em_counts(X: sparse.csr_matrix, max_loss: float = 0.01) -> sparse.csr_matrix:
    """Round near-integer EM counts with np.rint ONLY if sub-0.5 fractional mass <= max_loss (never floor/astype(int))."""
    X = sparse.csr_matrix(X)
    if X.nnz == 0:
        return X
    d = np.asarray(X.data, dtype=np.float64)
    if np.all(d == np.rint(d)):
        return X
    total = float(np.nansum(d))
    if total <= 0.0:
        return X
    small = float(np.nansum(d[d <= 0.5])) / total
    if small > max_loss:
        return X
    out = X.copy()
    out.data = np.rint(out.data)
    out.eliminate_zeros()
    return out


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def _normalize_source(obj: Any) -> tuple[str, bool]:
    """Return `(resolved_path_or_url, is_http)`. Converts `file://` URLs to local paths."""
    s = os.fspath(obj)
    low = s.lower()
    if low.startswith("file://"):
        parsed = urllib.parse.urlparse(s)
        local = urllib.request.url2pathname(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            local = f"//{parsed.netloc}{local}"
        return local, False
    if low.startswith(("http://", "https://")):
        return s, True
    return s, False


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `.pbx` file path, `file://` or `http(s)://` `.pbx` URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s, is_http = _normalize_source(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not is_http and _is_pbx_manifest_path(s):
            return True
        if not is_http and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def is_pbx_input(obj: Any) -> bool:
    """Return True when `obj` is a single `.pbx` source or a non-empty list/tuple of `.pbx` sources."""
    if is_pbx_source(obj):
        return True
    if isinstance(obj, (list, tuple)) and len(obj) > 0:
        return all(is_pbx_source(item) for item in obj)
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


# RFC 1951 exact theoretical maximum deflate compression ratio: 258 bytes / 2 bits = 1032x.
_RFC1951_MAX_RATIO = 1032


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Negative PBX raw_size {raw_size}")
    if codec == CODEC_NONE:
        if raw_size != len(data):
            raise PbxError(f"Uncompressed PBX block raw_size {raw_size} != packed size {len(data)}")
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        if raw_size > _RFC1951_MAX_RATIO * len(data):
            raise PbxError(
                f"PBX deflate raw_size {raw_size} exceeds RFC-1951 1032x physical limit for {len(data)}-byte payload"
            )
        try:
            dobj = zlib.decompressobj(-15)
            out = dobj.decompress(data, raw_size + 1)
            if len(out) > raw_size or dobj.unconsumed_tail:
                raise PbxError(f"PBX deflate payload exceeds declared raw_size {raw_size}")
            tail = dobj.flush(max(raw_size - len(out) + 1, 1))
            if tail:
                out += tail
            if not dobj.eof:
                raise PbxError("Truncated or incomplete PBX deflate stream")
        except zlib.error as exc:
            raise PbxError(f"Corrupt PBX deflate payload: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            out = _py_zstd.decompress(data)
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', '?')}: array slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    raw_shape = spec.get("shape")
    if not isinstance(raw_shape, (list, tuple)):
        raise PbxError(f"{spec.get('name', '?')}: invalid shape {raw_shape!r}")
    shape: list[int] = []
    for d in raw_shape:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0 or d > 0x7FFFFFFF:
            raise PbxError(f"{spec.get('name', '?')}: dimension {d!r} out of int32 range in shape {raw_shape!r}")
        shape.append(d)
    if spec["dtype"] == "utf8":
        n = shape[0] if shape else 0
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    if spec["dtype"] not in DTYPES:
        raise PbxError(f"{spec.get('name', '?')}: unsupported dtype {spec['dtype']!r}")
    dt = np.dtype(DTYPES[spec["dtype"]])
    n_elem = math.prod(shape) if shape else 1
    if size != n_elem * dt.itemsize:
        raise PbxError(f"{spec.get('name', '?')}: byte size {size} != math.prod({shape}) * {dt.itemsize}")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, max_index: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if width not in (2, 4):
        raise PbxError(f"Unsupported PBX shard index_width {width}; expected 2 or 4")
    if rows < 0 or nnz < 0:
        raise PbxError(f"Negative PBX shard dimensions: rows={rows}, nnz={nnz}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    if b.size < p + (width + 1) * nnz:
        raise PbxError(f'Truncated PBX shard payload: {b.size} bytes for rows={rows}, nnz={nnz}')
    sizes = _unshuffle(b[:p], np.dtype("<u4")) if rows else np.empty(0, dtype=np.uint32)
    if int(np.sum(sizes, dtype=np.uint64)) != nnz:
        raise PbxError(f'PBX shard row size sum {int(np.sum(sizes, dtype=np.uint64))} != directory nnz {nnz}')
    q = p + width * nnz
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt) if nnz else np.empty(0, dtype=dt)
    index = np.cumsum(gaps, dtype=dt)
    if index.size:
        limit = min(0x7FFFFFFF if max_index is None else min(int(max_index), 0x7FFFFFFF), 1 << (8 * width))
        if int(index.max()) >= limit:
            raise PbxError(f'PBX shard index out of bounds: max={int(index.max())} >= limit={limit}')
        if rows > 0:
            indptr = np.empty(rows + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            nz_rows = sizes > 0
            if np.any(nz_rows):
                starts = indptr[:-1][nz_rows]
                ends = indptr[1:][nz_rows]
                cs64 = np.empty(nnz + 1, dtype=np.int64)
                cs64[0] = 0
                np.cumsum(gaps.astype(np.int64, copy=False), dtype=np.int64, out=cs64[1:])
                row_end_val = index[starts].astype(np.int64) + (cs64[ends] - cs64[starts + 1])
                if int(row_end_val.max()) >= limit:
                    raise PbxError(f'PBX shard within-row index overflow/wraparound: {int(row_end_val.max())} >= limit={limit}')
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.sum(codes == ESCAPE))
    if n_esc:
        if q + nnz + 4 * n_esc > b.size:
            raise PbxError('Truncated PBX shard escape float32 payload')
        values[codes == ESCAPE] = _unshuffle(b[q + nnz : q + nnz + 4 * n_esc], np.dtype("<f4"))
    return sizes, index.astype(np.int32, copy=False), values


class _FileSource:
    def __init__(self, path: str, *, cleanup: bool = False):
        self.path = path
        self._cleanup = cleanup
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
        if self._cleanup:
            try:
                os.unlink(self.path)
            except OSError:
                pass


class _HttpSource:
    """HTTP(S) source using Range requests, falling back to a cleaned temp file if Range is unsupported."""

    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self._fallback: _FileSource | None = None

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if self._fallback is not None:
            return self._fallback.read(offset, length)
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            status = getattr(resp, "status", 200)
            data = resp.read()
            if status == 206:
                return data[:length]
            if offset == 0 and len(data) <= length:
                return data
            # Server ignored Range header and sent the full payload: cache to a cleaned temp file.
            fd, tmp_path = tempfile.mkstemp(prefix="isocline_pbx_", suffix=".pbx")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            self._fallback = _FileSource(tmp_path, cleanup=True)
            return self._fallback.read(offset, length)

    def close(self) -> None:
        if self._fallback is not None:
            self._fallback.close()
            self._fallback = None


class PbxReader:
    """Zero-dependency reader for PBX v1 (.pbx) files and file:// / http(s):// URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        resolved, is_http = _normalize_source(source)
        self.path = resolved
        self._source: Any = _HttpSource(resolved) if is_http else _FileSource(resolved)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {resolved}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if self.n_cells < 0 or self.n_genes < 0 or self.n_cells > 0x7FFFFFFF or self.n_genes > 0x7FFFFFFF:
                raise PbxError(f"PBX header dimensions out of int32 range: n_cells={self.n_cells}, n_genes={self.n_genes}")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if not is_http and os.path.getsize(resolved) < self.file_length:
                raise PbxError(f'Truncated PBX file: size {os.path.getsize(resolved)} < header file_length {self.file_length}')
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            if isinstance(self.meta.get("flow"), dict):
                self.meta.pop("flow", None)
            if isinstance(self.meta.get("tools"), dict):
                self.meta["tools"] = {tk: tv for tk, tv in self.meta["tools"].items() if tk != "rheon"}
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
                and not _is_legacy_trajectory_key(str(b.get("name", "")))
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                d = np.frombuffer(base64.b64decode(c["dictionary"]), "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0:
            raise PbxError(f"Negative PBX fetch span: offset={offset}, size={size}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    @staticmethod
    def _validate_shard_table(t: dict[str, Any], total_rows: int, label: str) -> tuple[list[int], int, int]:
        starts = [int(x) for x in t.get("start", [])]
        n_sh = len(starts) - 1
        if n_sh < 1 or starts[0] != 0 or starts[-1] != total_rows:
            raise PbxError(f"Invalid PBX {label} shard starts: expected [0, ..., {total_rows}], got {starts[:4]}...{starts[-2:]}")
        for i in range(n_sh):
            if starts[i + 1] < starts[i]:
                raise PbxError(f"Non-monotonic PBX {label} shard starts at {i}: {starts[i]} > {starts[i + 1]}")
        for fld in ("offset", "size", "crc", "raw", "values"):
            if len(t.get(fld, [])) != n_sh:
                raise PbxError(f"PBX {label} shard table field {fld!r} length {len(t.get(fld, []))} != {n_sh}")
        width = int(t["index_width"])
        if width not in (2, 4):
            raise PbxError(f"Unsupported PBX {label} index_width {width}")
        codec = int(t["codec"])
        for i in range(n_sh):
            off_i = int(t["offset"][i])
            sz_i  = int(t["size"][i])
            raw_i = int(t["raw"][i])
            nnz_i = int(t["values"][i])
            rows_i = starts[i + 1] - starts[i]
            if off_i < 0 or sz_i < 0 or raw_i < 0 or nnz_i < 0:
                raise PbxError(f"Negative PBX {label} shard {i} header field")
            if codec == CODEC_NONE and raw_i != sz_i:
                raise PbxError(f"Uncompressed PBX {label} shard {i} raw_size {raw_i} != packed size {sz_i}")
            if codec == CODEC_DEFLATE and raw_i > _RFC1951_MAX_RATIO * sz_i:
                raise PbxError(
                    f"PBX {label} shard {i} raw_size {raw_i} exceeds RFC-1951 1032x physical limit for {sz_i}-byte payload"
                )
            if 4 * rows_i + nnz_i * (width + 1) > raw_i:
                raise PbxError(
                    f"PBX {label} shard {i} declared nnz={nnz_i} (rows={rows_i}, width={width}) impossible for raw_size={raw_i}"
                )
        return starts, width, codec

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts, width, codec = self._validate_shard_table(t, self.n_cells, "cell")
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut, max_index=self.n_genes)
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False) -> sparse.csr_matrix:
        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            self._validate_shard_table(t_cells, self.n_cells, "cell")
            total_nnz = int(sum(int(v) for v in t_cells["values"]))
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        t_genes = c["genes"]
        starts, width, codec = self._validate_shard_table(t_genes, self.n_genes, "gene")
        total_nnz = int(sum(int(v) for v in t_genes["values"]))
        g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
        g_indptr[0] = 0
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut, max_index=self.n_cells)
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
            g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_table(self) -> _PbxTable:
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode" or _is_legacy_trajectory_key(col):
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = pd.Categorical.from_codes(arr, b["categories"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr()
        g_names = self.gene_names()
        g_ids = self.gene_ids()
        if len(set(g_names)) == len(g_names):
            var = pd.DataFrame({"gene_id": g_ids, "gene_name": g_names}, index=pd.Index(g_names, name="gene_name"))
        else:
            var = pd.DataFrame({"gene_name": g_names}, index=pd.Index(g_ids, name="gene_id"))
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            var["svg_category"] = (
                pd.Categorical.from_codes(svg["category"], cats) if cats else pd.Categorical(svg["category"])
            )
        pbx_uns: dict[str, Any] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        if isinstance(self.meta.get("tools"), dict):
            tools_clean = {tk: tv for tk, tv in self.meta["tools"].items() if tk != "rheon"}
            if tools_clean:
                pbx_uns["tools"] = tools_clean
        tbl = _PbxTable(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=var,
            obsm=obsm,
            uns={"pbx": pbx_uns},
        )
        return _strip_legacy_trajectory(tbl)

    def to_anndata(self):
        tbl = self.to_table()
        try:
            import anndata as ad
        except ImportError:
            return tbl
        a = ad.AnnData(X=tbl.X, obs=tbl.obs, var=tbl.var, obsm=tbl.obsm, uns=tbl.uns)
        return _strip_legacy_trajectory(a)


def _apply_manifest_mask(adata, cm: dict[str, Any], manifest_dir: Path):
    uri = cm["uri"]
    mp = Path(uri) if os.path.isabs(uri) else (manifest_dir / uri)
    raw = mp.read_bytes()
    off = int(cm.get("offset", 0))
    n_bytes = (adata.n_obs + 7) // 8
    if off < 0 or off + n_bytes > len(raw):
        raise PbxError(f"Manifest cell_mask out of bounds for {mp}: offset={off}, need={n_bytes}, size={len(raw)}")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8, count=n_bytes, offset=off), bitorder="big")[: adata.n_obs]
    mask = bits.astype(bool)
    kept = cm.get("kept")
    if kept is not None and int(mask.sum()) != int(kept):
        raise PbxError(f"Manifest cell_mask kept={kept} mismatches bit count {int(mask.sum())}")
    return adata.subset_obs(mask) if isinstance(adata, _PbxTable) else adata[mask].copy()


def _read_pbx_manifest(manifest_path: str):
    p = Path(manifest_path)
    raw_txt = gzip.open(p, "rt", encoding="utf-8").read() if manifest_path.lower().endswith(".gz") else p.read_text(encoding="utf-8")
    doc = json.loads(raw_txt)
    if doc.get("schema") != "pbx-manifest/v1":
        raise PbxError(f"Unsupported PBX manifest schema: {doc.get('schema')!r}")
    runs = doc.get("runs") or []
    if not runs:
        raise PbxError("Empty runs list in pbx-manifest/v1.")
    parts = []
    for run in runs:
        uri = run["uri"]
        if not uri.lower().startswith(("http://", "https://", "file://", "gs://")) and not os.path.isabs(uri):
            uri = str((p.parent / uri).resolve())
        a = _read_one_pbx_anndata(uri)
        if "n_cells" in run and a.n_obs != int(run["n_cells"]):
            raise PbxError(f"Manifest n_cells={run['n_cells']} mismatches file n_cells={a.n_obs} for {uri}")
        if "n_genes" in run and a.n_vars != int(run["n_genes"]):
            raise PbxError(f"Manifest n_genes={run['n_genes']} mismatches file n_genes={a.n_vars} for {uri}")
        if run.get("cell_mask") is not None:
            a = _apply_manifest_mask(a, run["cell_mask"], p.parent)
        for field in ("acc", "study_id", "species", "modality"):
            if field in run and field not in a.obs.columns:
                a.obs[field] = str(run[field])
        parts.append(a)
    return _concat_pbx_parts(parts)


def _read_one_pbx_anndata(source: Any):
    """Read a single `.pbx` source (or `pbx-manifest/v1`) as `AnnData`, delegating to `panbiota_pbx`/`panbiota_atlas` if installed."""
    if isinstance(source, PbxReader):
        return _strip_legacy_trajectory(source.to_anndata())
    resolved, is_http = _normalize_source(source)
    if not is_http and _is_pbx_manifest_path(resolved):
        return _read_pbx_manifest(resolved)
    try:
        from panbiota_pbx import open_pbx  # type: ignore
        with open_pbx(resolved) as pf:
            a = pf.to_anndata()
            if "gene_name" in a.var.columns:
                gn = [str(g) for g in a.var["gene_name"]]
                if len(set(gn)) == len(gn):
                    a.var["gene_id"] = [str(g) for g in a.var_names]
                    a.var_names = pd.Index(gn, name="gene_name")
            return _strip_legacy_trajectory(a)
    except ImportError:
        pass
    if not is_http:
        try:
            from panbiota_atlas import PbxFile  # type: ignore
            opener = PbxFile.open if hasattr(PbxFile, "open") else PbxFile
            with opener(resolved) as pf:
                a = pf.to_anndata()
                if "gene_name" in a.var.columns:
                    gn = [str(g) for g in a.var["gene_name"]]
                    if len(set(gn)) == len(gn):
                        a.var["gene_id"] = [str(g) for g in a.var_names]
                        a.var_names = pd.Index(gn, name="gene_name")
                return _strip_legacy_trajectory(a)
        except (ImportError, TypeError):
            pass
    with PbxReader(source) as reader:
        return _strip_legacy_trajectory(reader.to_anndata())


def _gene_keys(adata) -> list[str]:
    if "gene_name" in adata.var.columns:
        gn = [str(g) for g in adata.var["gene_name"]]
        if len(set(gn)) == len(gn):
            return gn
    return [str(g) for g in adata.var_names]


def load_pbx_as_anndata(source: Any):
    """Load a single `.pbx` source or concatenate a list/tuple of `.pbx` sources into one `AnnData`.

    For multiple `.pbx` files:
    - If `gene/name` lists match identically in order, stacks CSR matrices directly.
    - If gene panels differ, aligns cleanly on the deterministic common `gene/name`
      intersection in first-file gene order (preserving exact counts with zero artificial dropout)
      and concatenates `cell/*` metadata columns cleanly (missing columns filled with NaN).
    """
    if not isinstance(source, (list, tuple)):
        return _read_one_pbx_anndata(source)
    if len(source) == 0:
        raise ValueError("Empty list of .pbx sources provided.")
    if len(source) == 1:
        return _read_one_pbx_anndata(source[0])

    parts = [_read_one_pbx_anndata(s) for s in source]
    return _concat_pbx_parts(parts)


def _concat_pbx_parts(parts: list[Any], *, as_table: bool = False):
    if len(parts) == 1:
        return parts[0]
    gene_lists = [_gene_keys(a) for a in parts]

    # Check if all gene lists are identical in exact order
    same_order = all(gl == gene_lists[0] for gl in gene_lists[1:])
    if same_order:
        Xs = [sparse.csr_matrix(a.X) for a in parts]
        common_genes = gene_lists[0]
        var_out = parts[0].var.copy()
        var_out.index = pd.Index(common_genes, name="gene_name")
    else:
        # Guard against ambiguous duplicate gene_ids / gene_names across differing panels (TD-370)
        for fi, gl in enumerate(gene_lists):
            if len(set(gl)) < len(gl):
                seen_g: set[str] = set()
                dups_g = [g for g in gl if (g in seen_g or seen_g.add(g))]
                raise PbxError(f"Duplicate gene identifiers in .pbx source #{fi}: {dups_g[:5]}; deduplicate gene IDs before aligning differing panels.")
        # Deterministic common gene intersection in first-file gene order
        common_set = set(gene_lists[0])
        for gl in gene_lists[1:]:
            common_set &= set(gl)
        common_genes = [g for g in gene_lists[0] if g in common_set]
        if not common_genes:
            raise ValueError("Multiple .pbx files share zero common gene/name entries.")
        Xs = []
        for a, gl in zip(parts, gene_lists):
            pos = {g: i for i, g in enumerate(gl)}
            idx = np.fromiter((pos[g] for g in common_genes), dtype=np.int64, count=len(common_genes))
            X_csr = sparse.csr_matrix(a.X)
            Xs.append(X_csr[:, idx].tocsr())
        pos0 = {g: i for i, g in enumerate(gene_lists[0])}
        idx0 = [pos0[g] for g in common_genes]
        var_out = parts[0].var.iloc[idx0].copy()
        var_out.index = pd.Index(common_genes, name="gene_name")

    X_all = sparse.vstack(Xs, format="csr")

    # Concatenate obs DataFrames cleanly (making barcodes unique only if duplicates exist across files)
    obs_list = []
    seen_barcodes: set[str] = set()
    has_dup_bc = False
    for a in parts:
        bcs = [str(x) for x in a.obs_names]
        if len(set(bcs)) < len(bcs) or any(bc in seen_barcodes for bc in bcs):
            has_dup_bc = True
            break
        seen_barcodes.update(bcs)

    for i, a in enumerate(parts):
        df = a.obs.copy()
        # Convert categoricals to object before concat so disjoint categories merge without NaN coercion
        for col in df.columns:
            if isinstance(df[col].dtype, pd.CategoricalDtype):
                df[col] = df[col].astype(object)
        if has_dup_bc:
            df.index = pd.Index([f"{i}:{bc}" for bc in df.index], name="barcode")
        obs_list.append(df)
    obs_all = pd.concat(obs_list, axis=0, sort=False)
    if not same_order:
        row_sums = np.asarray(X_all.sum(axis=1)).ravel()
        for sum_col in ("n_umis", "total_counts"):
            if sum_col in obs_all.columns:
                obs_all[sum_col] = row_sums.astype(np.float32)

    # Keep shared obsm keys whose column dimensions match across all files
    shared_obsm = set(parts[0].obsm.keys())
    for a in parts[1:]:
        shared_obsm &= set(a.obsm.keys())
    obsm_all: dict[str, np.ndarray] = {}
    for k in sorted(shared_obsm):
        arrs = [np.asarray(a.obsm[k]) for a in parts]
        if all(ar.ndim == 2 and ar.shape[1] == arrs[0].shape[1] for ar in arrs):
            obsm_all[k] = np.vstack(arrs)

    if as_table:
        return _PbxTable(X=X_all, obs=obs_all, var=var_out, obsm=obsm_all)
    try:
        import anndata as ad
    except ImportError:
        return _PbxTable(X=X_all, obs=obs_all, var=var_out, obsm=obsm_all)
    return ad.AnnData(X=X_all, obs=obs_all, var=var_out, obsm=obsm_all)


def _read_one_pbx_table(source: Any) -> _PbxTable:
    if isinstance(source, PbxReader):
        return source.to_table()
    resolved, is_http = _normalize_source(source)
    if not is_http and _is_pbx_manifest_path(resolved):
        p = Path(resolved)
        raw_txt = gzip.open(p, "rt", encoding="utf-8").read() if resolved.lower().endswith(".gz") else p.read_text(encoding="utf-8")
        doc = json.loads(raw_txt)
        if doc.get("schema") != "pbx-manifest/v1":
            raise PbxError(f"Unsupported PBX manifest schema: {doc.get('schema')!r}")
        runs = doc.get("runs") or []
        if not runs:
            raise PbxError("Empty runs list in pbx-manifest/v1.")
        parts = []
        for run in runs:
            uri = run["uri"]
            if not uri.lower().startswith(("http://", "https://", "file://", "gs://")) and not os.path.isabs(uri):
                uri = str((p.parent / uri).resolve())
            t = _read_one_pbx_table(uri)
            if "n_cells" in run and t.n_obs != int(run["n_cells"]):
                raise PbxError(f"Manifest n_cells={run['n_cells']} mismatches file n_cells={t.n_obs} for {uri}")
            if "n_genes" in run and t.n_vars != int(run["n_genes"]):
                raise PbxError(f"Manifest n_genes={run['n_genes']} mismatches file n_genes={t.n_vars} for {uri}")
            if run.get("cell_mask") is not None:
                t = _apply_manifest_mask(t, run["cell_mask"], p.parent)
            for field in ("acc", "study_id", "species", "modality"):
                if field in run and field not in t.obs.columns:
                    t.obs[field] = str(run[field])
            parts.append(t)
        return _concat_pbx_parts(parts, as_table=True)
    with PbxReader(source) as reader:
        return reader.to_table()


def load_pbx_matrix(source: Any) -> tuple[sparse.csr_matrix, pd.DataFrame, list[str]]:
    """Load one or more `.pbx` sources as `(counts_csr, obs_df, gene_names)` for `isocline.bulk()` with zero optional dependencies."""
    if not isinstance(source, (list, tuple)):
        tbl = _read_one_pbx_table(source)
    else:
        if len(source) == 0:
            raise ValueError("Empty list of .pbx sources provided.")
        tbl = _read_one_pbx_table(source[0]) if len(source) == 1 else _concat_pbx_parts([_read_one_pbx_table(s) for s in source], as_table=True)
    return sparse.csr_matrix(tbl.X), tbl.obs.copy(), [str(g) for g in tbl.var_names]


read_pbx = load_pbx_as_anndata
