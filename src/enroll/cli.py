"""
cli.py  --  the human-in-the-loop Registration UI (terminal).

============================ THE BIG PICTURE ================================
Batch review, run once capture has produced `pending_review/<camera>/track_*/`
folders (see gallery.py). One or more cameras may have been captured (in one
run, or across several separate `--capture-only` runs) before a single review
pass; the camera name for each track comes from its own manifest.json, not a
single argument, precisely so reviewing several cameras together works. For
each track:

    1. show the candidate crops (file paths + quality info)
    2. operator: new person / existing person / skip track
    3. operator: which crop indices to approve
    4. embed ONLY the approved crops (this is the one place the ReID
       extractor runs in the whole register service) and upsert them into
       the shared Qdrant `registry_gallery` collection
    5. copy the approved crop files into registry/person_XXXX/ and update
       its metadata.json
    6. delete the track's pending_review folder -- it's resolved either way

`input`/`print` are injectable (default to the builtins) so this can be
driven by scripted stdin in tests without editing the function.
============================================================================
"""

import json
import os
import shutil
from datetime import datetime

import cv2

from enroll import person_fs


def _load_manifest(track_dir):
    with open(os.path.join(track_dir, "manifest.json"), "r") as f:
        return json.load(f)


def _print_candidates(manifest, track_dir, print_func):
    print_func(f"\n=== {manifest.get('camera') or 'unknown camera'} / "
               f"Track {manifest['track_id']:04d} "
               f"({len(manifest['candidates'])} candidate crop(s)) ===")
    for i, c in enumerate(manifest["candidates"], start=1):
        q = c["quality"]
        print_func(
            f"  [{i}] {os.path.join(track_dir, c['file'])}  "
            f"frame={c['frame']}  blur={q['blur']:.1f}  "
            f"brightness={q['brightness']:.1f}  aspect={q['aspect']:.2f}  "
            f"occlusion={q['occlusion']:.2f}  confidence={q['confidence']:.2f}  "
            f"score={q['score']:.2f}"
        )


def _prompt_person(registry_dir, input_func, print_func):
    """Returns a person_id, or None if the operator backed out."""
    while True:
        choice = input_func("  [n]ew person / [e]xisting person / [s]kip track > ").strip().lower()
        if choice == "s":
            return None
        if choice == "n":
            name = ""
            while not name:
                name = input_func("  Name: ").strip()
            employee_id = input_func("  Employee id (optional): ").strip() or None
            meta = person_fs.create_person(registry_dir, name, employee_id)
            print_func(f"  Created {person_fs.person_dir_name(meta['person_id'])} "
                       f"({name}).")
            return meta["person_id"]
        if choice == "e":
            people = person_fs.list_people(registry_dir)
            if not people:
                print_func("  No existing people registered yet.")
                continue
            for p in people:
                print_func(f"    {p['person_id']:>4}: {p['name']} "
                           f"(emp={p['employee_id']}, crops={p['num_crops']})")
            pick = input_func("  Person id: ").strip()
            ids = {p["person_id"] for p in people}
            if pick.isdigit() and int(pick) in ids:
                return int(pick)
            print_func("  Unknown person id, try again.")
            continue
        print_func("  Please enter 'n', 'e', or 's'.")


def _prompt_crop_selection(num_candidates, input_func, print_func):
    """Returns a sorted list of 1-based indices to approve (possibly empty)."""
    raw = input_func(
        f"  Approve crops 1-{num_candidates} (e.g. '1,3,5', 'all', or blank for none): "
    ).strip().lower()
    if not raw:
        return []
    if raw == "all":
        return list(range(1, num_candidates + 1))
    indices = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit() and 1 <= int(part) <= num_candidates:
            indices.append(int(part))
        else:
            print_func(f"  Ignoring invalid selection '{part}'.")
    return sorted(set(indices))


def _find_track_dirs(pending_dir):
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


def run_review(pending_dir, registry_dir, store, extractor, collection_dim=512,
               input_func=input, print_func=print):
    """
    Walk every pending_dir/<camera>/track_*/ folder and drive the operator
    through registering it. Returns a summary dict for logging/tests.
    """
    os.makedirs(registry_dir, exist_ok=True)
    track_dirs = _find_track_dirs(pending_dir)
    if not track_dirs:
        print_func(f"[cli] No pending tracks under '{pending_dir}'.")
        return {"tracks_reviewed": 0, "crops_approved": 0}

    tracks_reviewed = 0
    crops_approved = 0

    for track_dir in track_dirs:
        manifest = _load_manifest(track_dir)
        _print_candidates(manifest, track_dir, print_func)

        person_id = _prompt_person(registry_dir, input_func, print_func)
        tracks_reviewed += 1
        if person_id is None:
            print_func(f"  Skipped track {manifest['track_id']:04d}.")
            shutil.rmtree(track_dir, ignore_errors=True)
            continue

        candidates = manifest["candidates"]
        indices = _prompt_crop_selection(len(candidates), input_func, print_func)
        if not indices:
            print_func("  No crops approved; track discarded.")
            shutil.rmtree(track_dir, ignore_errors=True)
            continue

        approved = [candidates[i - 1] for i in indices]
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
        crops_approved += len(approved)
        print_func(f"  Approved {len(approved)} crop(s) for "
                   f"{meta['name']} (person_id={person_id}).")

        shutil.rmtree(track_dir, ignore_errors=True)

    # Tidy up: remove any camera folders left empty now that all their tracks
    # are resolved (each track_dir was already removed above).
    if os.path.isdir(pending_dir):
        for camera_name in os.listdir(pending_dir):
            camera_dir = os.path.join(pending_dir, camera_name)
            if os.path.isdir(camera_dir) and not os.listdir(camera_dir):
                os.rmdir(camera_dir)

    print_func(f"\n[cli] Review complete: {tracks_reviewed} track(s) reviewed, "
               f"{crops_approved} crop(s) registered.")
    return {"tracks_reviewed": tracks_reviewed, "crops_approved": crops_approved}
