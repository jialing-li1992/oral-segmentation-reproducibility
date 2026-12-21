"""Read-only helpers for the historical C3 audit."""
import csv
import hashlib

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def checked_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Asset checksum failed")
    return raw


def unique(rows, field):
    index = {row[field]: row for row in rows}
    if len(index) != len(rows) or "" in index:
        raise ValueError(f"Duplicate or empty {field}")
    return index


def dataset_key(path, dataset):
    return path.replace("\\", "/").rsplit(dataset + "/", 1)[-1]


def identity(row):
    return row.get("image_identity_sha256") or row["original_sha256"]


