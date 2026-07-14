"""
person_fs.py  --  the `registry/` filesystem layout: one folder per person.

    registry/
      person_0001/
        metadata.json     {"person_id", "name", "employee_id", "crops": [...]}
        crop_001.jpg
        crop_002.jpg
        ...

The filesystem is the SOURCE OF TRUTH for "which people exist" (list_people
reads metadata.json files, not Qdrant) -- Qdrant only stores the searchable
vectors. This keeps "who is registered" answerable even if the vector store
is wiped/rebuilt, and keeps the CLI's "pick an existing person" flow simple
(no network round-trip needed just to list names).
============================================================================
"""

import json
import os
import re
from datetime import datetime

_PERSON_DIR_RE = re.compile(r"^person_(\d+)$")


def person_dir_name(person_id: int) -> str:
    return f"person_{person_id:04d}"


def person_dir(registry_dir: str, person_id: int) -> str:
    return os.path.join(registry_dir, person_dir_name(person_id))


def metadata_path(registry_dir: str, person_id: int) -> str:
    return os.path.join(person_dir(registry_dir, person_id), "metadata.json")


def next_person_id(registry_dir: str) -> int:
    """Scan existing person_NNNN folders and return the next free id."""
    if not os.path.isdir(registry_dir):
        return 1
    ids = []
    for name in os.listdir(registry_dir):
        m = _PERSON_DIR_RE.match(name)
        if m:
            ids.append(int(m.group(1)))
    return (max(ids) + 1) if ids else 1


def create_person(registry_dir: str, name: str, employee_id: str = None) -> dict:
    """Allocate a new person id/folder and write its initial metadata.json."""
    person_id = next_person_id(registry_dir)
    d = person_dir(registry_dir, person_id)
    os.makedirs(d, exist_ok=True)
    metadata = {
        "person_id": person_id,
        "name": name,
        "employee_id": employee_id or None,
        "created_at": datetime.now().isoformat(),
        "crops": [],
    }
    save_metadata(registry_dir, person_id, metadata)
    return metadata


def load_metadata(registry_dir: str, person_id: int) -> dict:
    with open(metadata_path(registry_dir, person_id), "r") as f:
        return json.load(f)


def save_metadata(registry_dir: str, person_id: int, metadata: dict) -> None:
    with open(metadata_path(registry_dir, person_id), "w") as f:
        json.dump(metadata, f, indent=2)


def list_people(registry_dir: str) -> list:
    """Return [{"person_id", "name", "employee_id", "num_crops"}, ...], sorted by id."""
    if not os.path.isdir(registry_dir):
        return []
    people = []
    for name in sorted(os.listdir(registry_dir)):
        m = _PERSON_DIR_RE.match(name)
        if not m:
            continue
        person_id = int(m.group(1))
        meta_file = os.path.join(registry_dir, name, "metadata.json")
        if not os.path.exists(meta_file):
            continue
        with open(meta_file, "r") as f:
            meta = json.load(f)
        people.append({
            "person_id": person_id,
            "name": meta.get("name"),
            "employee_id": meta.get("employee_id"),
            "num_crops": len(meta.get("crops", [])),
        })
    return people
