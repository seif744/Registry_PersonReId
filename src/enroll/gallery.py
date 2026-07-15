"""
gallery.py  --  per-track candidate gallery: accumulates Candidates and
persists them to `pending_review/<source>/track_<id>/` for the operator to
review.

============================ THE BIG PICTURE ================================
TrackSampler decides WHICH crops are good enough to consider; TrackGallery
decides HOW MANY to keep per track (bounded memory/disk: a track that stays
on screen for minutes could otherwise contribute hundreds of candidates) and
OWNS the on-disk layout the CLI review step reads from:

    pending_review/
      cam_219/
        track_0007/
          manifest.json          <- list of {file, frame, bbox, quality}
          frame_000045.jpg
          frame_000060.jpg
          ...

Candidates are namespaced by SOURCE NAME, not just track_id: ByteTrack
restarts track ids from 1 for every video/stream, so capturing two cameras
(one after another, or in separate runs) into the same pending_review/ would
otherwise collide -- cam_219's track 1 and cam_224's track 1 would land in
the same folder and silently merge two different people's crops.

Writing to disk as we go (rather than only at the end) means a capture run
that's interrupted (Ctrl-C, crash) doesn't lose already-sampled candidates --
whatever made it to pending_review/ is still there to review.
============================================================================
"""

import json
import os

import cv2


class TrackGallery:
    def __init__(self, source_name, pending_dir="pending_review", max_per_track=12):
        self.source_name = source_name
        self.pending_dir = pending_dir
        self.max_per_track = max(1, int(max_per_track))
        # track_id -> list of {"file": str, "frame": int, "bbox": [..], "quality": {...}}
        # kept in memory so we can enforce the cap (drop the worst-scoring
        # entry) without re-reading manifest.json on every add.
        self._entries = {}
        os.makedirs(self.pending_dir, exist_ok=True)

    def add(self, candidate):
        """Persist one candidate, evicting the lowest-quality one if the track is over cap."""
        track_dir = self._track_dir(candidate.track_id)
        os.makedirs(track_dir, exist_ok=True)

        filename = f"frame_{candidate.frame_index:06d}.jpg"
        entry = {
            "file": filename,
            "frame": candidate.frame_index,
            "bbox": list(candidate.bbox),
            "quality": {
                "accepted": candidate.quality.accepted,
                "reason": candidate.quality.reason,
                "width": candidate.quality.width,
                "height": candidate.quality.height,
                "blur": round(candidate.quality.blur, 2),
                "brightness": round(candidate.quality.brightness, 2),
                "aspect": round(candidate.quality.aspect, 3),
                "occlusion": round(candidate.quality.occlusion, 3),
                "confidence": round(candidate.quality.confidence, 3),
                "score": round(candidate.quality.score, 4),
            },
        }

        ok = cv2.imwrite(os.path.join(track_dir, filename), candidate.crop)
        if not ok:
            # Never let the manifest claim a crop exists when the write
            # itself failed -- that's exactly what makes the review UI
            # crash later trying to open a file that was never written.
            print(f"[gallery] WARNING: failed to write {filename} for "
                  f"track {candidate.track_id}; skipping this candidate.")
            return

        entries = self._entries.setdefault(candidate.track_id, [])
        entries.append(entry)

        if len(entries) > self.max_per_track:
            worst = min(entries, key=lambda e: e["quality"]["score"])
            entries.remove(worst)
            worst_path = os.path.join(track_dir, worst["file"])
            if os.path.exists(worst_path):
                os.remove(worst_path)

        self._write_manifest(candidate.track_id)

    def finalize(self):
        """Flush all manifests (a no-op today since we write on every add; kept
        as an explicit end-of-capture hook for register_main.py's pipeline)."""
        for track_id in self._entries:
            self._write_manifest(track_id)

    def _write_manifest(self, track_id):
        manifest_path = os.path.join(self._track_dir(track_id), "manifest.json")
        entries = sorted(self._entries[track_id], key=lambda e: e["frame"])
        with open(manifest_path, "w") as f:
            json.dump({
                "camera": self.source_name,
                "track_id": track_id,
                "candidates": entries,
            }, f, indent=2)

    def _track_dir(self, track_id):
        return os.path.join(self.pending_dir, self.source_name, f"track_{track_id:04d}")
