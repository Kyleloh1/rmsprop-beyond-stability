"""SHA-256 helpers and output manifests."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path):
    """Return the SHA-256 of a file's bytes as a hex string."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array):
    """Return the SHA-256 of an array's little-endian bytes in C order, without dtype or shape, as a hex string.

    Computed arrays are compared by this hash, because the hash of an .npz file changes at every
    write with the time stamps of its zip container.
    """
    array = np.ascontiguousarray(array)
    if array.dtype.byteorder == ">":
        array = array.byteswap().view(array.dtype.newbyteorder("<"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_manifest(folder):
    """Write MANIFEST.sha256 in ``folder``, one line 'sha256  relative/path' for every other file; return its path."""
    folder = Path(folder)
    lines = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256"):
        lines.append(f"{sha256_file(path)}  {path.relative_to(folder).as_posix()}")
    manifest = folder / "MANIFEST.sha256"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def save_npz(path, **arrays):
    """Save the named arrays with np.savez_compressed and return {name: {sha256, shape, dtype}} of their contents."""
    np.savez_compressed(path, **arrays)
    return {name: dict(sha256=sha256_array(np.asarray(value)), shape=list(np.shape(value)),
                       dtype=str(np.asarray(value).dtype)) for name, value in arrays.items()}


def write_json(path, payload):
    """Write ``payload`` as indented JSON, converting NumPy values, paths and dataclasses; return the path."""
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    return Path(path)


def _json_default(value):
    """Convert a value that the json module cannot write: arrays, NumPy numbers, paths, dataclasses, else its string."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(value)
    return str(value)
