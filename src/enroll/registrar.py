"""
registrar.py  --  the core "approve crops -> registry + Qdrant" operation.

============================ THE BIG PICTURE ================================
Both front-ends the Register service ships (the terminal CLI in
enroll/cli.py, and the Streamlit UI in registry_app.py) drive the exact same
underlying operation, so it lives here ONCE instead of being copy-pasted:

    given a track's candidate crops + which indices the operator approved +
    which person to file them under -> embed ONLY those crops, copy them
    into registry/person_XXXX/, upsert into Qdrant, update metadata.json,
    and resolve (delete) the track's pending_review folder.

Neither front-end talks to person_fs, the extractor, or the store directly
for this operation -- they just collect operator input and call
register_crops()/skip_track() here. This is what makes it safe to add a
second UI without the two ever drifting out of sync.
============================================================================
"""

import json
import os
import shutil
from datetime import datetime

import cv2


def find_track_dirs(pending_dir):
    """pending_dir/<camera>/track_*/ for every camera that was captured --
    one or many, from one run or several separate --capture-only runs."""
    if not os.path.isdir(pending_dir):
        return []
    track_dirs = []
    for camera_name in sorted(os.listdir(pending_dir)):
        camera_dir = os.path.join(pending_dir, camera_name)
        if not os.path.isdir(camera_dir):
            continue
        for track_name in sorted(os.listdir(camera_dir)):
            track_dir = os.path.join(camera_dir, track_name)
            if os.path.isdir(track_dir) and os.path.exists(
                    os.path.join(track_dir, "manifest.json")):
                track_dirs.append(track_dir)
    return track_dirs


def load_manifest(track_dir):
    with open(os.path.join(track_dir, "manifest.json"), "r") as f:
        return json.load(f)


def register_crops(track_dir, manifest, person_id, indices, registry_dir,
                    store, extractor):
    """
    Embed the approved crops (1-based `indices` into manifest["candidates"]),
    copy them into registry/person_XXXX/, upsert into Qdrant, update
    metadata.json, and resolve the track (delete track_dir) regardless of
    whether any crop was approved. Returns the number of crops registered.
    """
    # Local import: person_fs is register-package-internal and this keeps
    # the module importable standalone (e.g. from tests) without src/ on
    # the path yet.
    from enroll import person_fs

    candidates = manifest["candidates"]
    approved = [candidates[i - 1] for i in indices]

    if approved:
        crops = [cv2.imread(os.path.join(track_dir, c["file"])) for c in approved]
        embeddings = extractor.extract_batch(crops)

        meta = person_fs.load_metadata(registry_dir, person_id)
        payloads = []
        created_at = datetime.now().isoformat()
        next_index = len(meta["crops"]) + 1
        for c, emb in zip(approved, embeddings):
            crop_filename = f"crop_{next_index:03d}.jpg"
            next_index += 1
            dest = os.path.join(person_fs.person_dir(registry_dir, person_id), crop_filename)
            shutil.copy2(os.path.join(track_dir, c["file"]), dest)

            record = {
                "image_path": dest,
                "quality": c["quality"]["score"],
                "created_at": created_at,
                "camera": manifest.get("camera"),
                "track_id": manifest["track_id"],
                "frame": c["frame"],
            }
            meta["crops"].append(record)
            payloads.append({
                "person_id": person_id,
                "name": meta["name"],
                "employee_id": meta["employee_id"],
                **record,
            })

        store.add_many(embeddings, payloads)
        person_fs.save_metadata(registry_dir, person_id, meta)

    skip_track(track_dir)
    return len(approved)


def skip_track(track_dir):
    """Discard a track (no person chosen, or operator chose not to keep any crop)."""
    shutil.rmtree(track_dir, ignore_errors=True)


def cleanup_empty_camera_dirs(pending_dir):
    """Remove camera folders left empty once all their tracks are resolved."""
    if not os.path.isdir(pending_dir):
        return
    for camera_name in os.listdir(pending_dir):
        camera_dir = os.path.join(pending_dir, camera_name)
        if os.path.isdir(camera_dir) and not os.listdir(camera_dir):
            os.rmdir(camera_dir)
