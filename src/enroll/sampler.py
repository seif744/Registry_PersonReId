"""
sampler.py  --  temporal sampling + quality gate: frame+detections -> Candidate crops.

============================ THE BIG PICTURE ================================
Every frame has the same tracked people in it as the last one -- embedding
(or even just looking at) every single frame of a track is redundant and
would flood the operator with near-identical crops. TrackSampler enforces
two gates before a crop is even considered a registration candidate:

  1. TEMPORAL: only look at a given track again after `interval` frames have
     passed since we last sampled it (skip near-duplicate poses).
  2. QUALITY: run the sampled crop through QualityGate; only accepted crops
     become Candidates.

This module does NOT decide how many candidates to keep per track (that is
TrackGallery's job, since it also owns disk persistence) and does NOT embed
anything (only approved crops get embedded, in enroll/cli.py).
============================================================================
"""

from dataclasses import dataclass

import numpy as np

from detector import crop_person
from enroll.quality import QualityGate, QualityReport


@dataclass
class Candidate:
    track_id: int
    frame_index: int
    crop: np.ndarray
    bbox: tuple  # (x1, y1, x2, y2)
    quality: QualityReport


class TrackSampler:
    def __init__(self, interval=15, quality_cfg=None):
        self.interval = max(1, int(interval))
        self.gate = QualityGate(quality_cfg)
        # track_id -> last frame_index we SAMPLED (attempted), regardless of
        # whether the crop passed quality. This is what enforces "skip every
        # N frames" independent of how strict the quality gate is.
        self._last_sampled = {}

    def sample(self, frame, detections, frame_index):
        """Return the list[Candidate] accepted from THIS frame (usually 0-1 per track)."""
        candidates = []
        for det in detections:
            if det.track_id is None:
                continue

            last = self._last_sampled.get(det.track_id)
            if last is not None and (frame_index - last) < self.interval:
                continue
            self._last_sampled[det.track_id] = frame_index

            crop = crop_person(frame, det)
            if crop is None:
                continue

            report = self.gate.assess(crop, det, frame.shape, detections)
            if not report.accepted:
                continue

            candidates.append(Candidate(
                track_id=det.track_id,
                frame_index=frame_index,
                crop=crop,
                bbox=(det.x1, det.y1, det.x2, det.y2),
                quality=report,
            ))
        return candidates
