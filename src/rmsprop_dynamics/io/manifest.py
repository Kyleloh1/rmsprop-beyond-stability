"""SHA-256 helpers and output manifests."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path):
    """SHA-256 hex digest of a file's bytes.

    Inputs
    ------
    path : path-like

    Outputs
    -------
    str, 64 hex characters.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array):
    """SHA-256 of an array's raw little-endian C-order bytes (dtype and shape excluded).

    Inputs
    ------
    array : array-like

    Outputs
    -------
    str, 64 hex characters. This "content hash" is used instead of file
    hashes for ``.npz`` files, whose zip timestamps change on every write.
    """
    array = np.ascontiguousarray(array)
    if array.dtype.byteorder == ">":
        array = array.byteswap().view(array.dtype.newbyteorder("<"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_manifest(folder):
    """Write ``MANIFEST.sha256`` (``sha256  relative/path`` lines) for all files under ``folder``.

    Inputs
    ------
    folder : path-like

    Outputs
    -------
    Path of the manifest. The manifest itself is excluded from the listing.
    """
    folder = Path(folder)
    lines = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256"):
        lines.append(f"{sha256_file(path)}  {path.relative_to(folder).as_posix()}")
    manifest = folder / "MANIFEST.sha256"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def save_npz(path, **arrays):
    """Save arrays with ``np.savez_compressed`` and return their content hashes.

    Inputs
    ------
    path   : destination (.npz)
    arrays : name=array keyword arguments

    Outputs
    -------
    dict name -> dict(sha256=<content hash>, shape=[...], dtype=str)
    """
    np.savez_compressed(path, **arrays)
    return {name: dict(sha256=sha256_array(np.asarray(value)), shape=list(np.shape(value)),
                       dtype=str(np.asarray(value).dtype)) for name, value in arrays.items()}


def write_json(path, payload):
    """Write ``payload`` as indented JSON (NumPy scalars/arrays converted).

    Inputs
    ------
    path    : destination
    payload : JSON-friendly object (NumPy arrays, scalars, Paths and
              dataclasses are converted)

    Outputs
    -------
    Path of the written file.
    """
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    return Path(path)


def _json_default(value):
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
