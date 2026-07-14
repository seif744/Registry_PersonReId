"""
quality.py  --  crop quality gate for registration candidates.

============================ THE BIG PICTURE ================================
Registration is picky on purpose: every approved crop becomes a permanent
gallery vector for a real person, so a blurry, tiny, or multi-body crop here
does lasting damage (Inference will match against it forever). This module
answers one question per crop: "is this good enough to even SHOW the
operator as a candidate?" It does not decide identity or embed anything.

The checks mirror Inference's `reid/service.py` TrackEmbedder quality gate
(blur via Laplacian variance, size/aspect/brightness, box-area-ratio) plus a
detector-confidence floor and an occlusion ratio against other detections in
the same frame -- the "basic occlusion rejection ... or equivalent" the spec
calls for, using bbox overlap instead of a pose model (no pose dependency
needed for v1).
============================================================================
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2


@dataclass
class QualityReport:
    accepted: bool
    reason: str
    width: int
    height: int
    area: int
    box_area_ratio: float
    aspect: float
    blur: float
    brightness: float
    occlusion: float
    confidence: float
    score: float = 0.0  # composite 0..1, higher = better (used to rank candidates)


class QualityGate:
    """Stateless-per-frame quality assessment for one candidate crop."""

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        self.enabled = cfg.get("enabled", True)
        self.min_confidence = cfg.get("min_confidence", 0.5)
        self.min_width = cfg.get("min_width", 40)
        self.min_height = cfg.get("min_height", 100)
        self.min_area = cfg.get("min_area", 4000)
        self.min_box_area_ratio = cfg.get("min_box_area_ratio", 0.01)
        self.min_blur = cfg.get("min_blur", 30.0)
        self.min_brightness = cfg.get("min_brightness", 20.0)
        self.max_brightness = cfg.get("max_brightness", 235.0)
        self.min_aspect = cfg.get("min_aspect", 0.20)
        self.max_aspect = cfg.get("max_aspect", 1.20)
        self.max_occlusion_ratio = cfg.get("max_occlusion_ratio", 0.3)

    def assess(self, crop, det, frame_shape, detections) -> QualityReport:
        """
        crop        : BGR ndarray already cut from the frame (crop_person()).
        det         : the Detection this crop came from (needs .confidence,
                      .x1/.y1/.x2/.y2).
        frame_shape : the source frame's .shape, for box-area-ratio.
        detections  : ALL detections in this frame, for the occlusion check.
        """
        h, w = crop.shape[:2]
        area = h * w
        frame_h, frame_w = frame_shape[:2]
        frame_area = max(1, frame_h * frame_w)
        aspect = w / max(1, h)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        occlusion = self._occlusion_ratio(det, detections)

        report = QualityReport(
            accepted=True, reason="ok",
            width=w, height=h, area=area,
            box_area_ratio=area / frame_area, aspect=aspect,
            blur=blur, brightness=brightness, occlusion=occlusion,
            confidence=float(det.confidence),
        )

        if self.enabled:
            checks = [
                (det.confidence >= self.min_confidence, "low_confidence"),
                (w >= self.min_width, "too_narrow"),
                (h >= self.min_height, "too_short"),
                (area >= self.min_area, "too_small"),
                (report.box_area_ratio >= self.min_box_area_ratio, "too_tiny_in_frame"),
                (self.min_aspect <= aspect <= self.max_aspect, "bad_aspect"),
                (blur >= self.min_blur, "blurry"),
                (self.min_brightness <= brightness <= self.max_brightness, "bad_brightness"),
                (occlusion <= self.max_occlusion_ratio, "occluded"),
            ]
            for ok, reason in checks:
                if not ok:
                    report.accepted = False
                    report.reason = reason
                    break

        report.score = self._composite_score(report)
        return report

    @staticmethod
    def _occlusion_ratio(det, detections):
        """
        Largest fraction of this detection's box covered by ANOTHER person's
        box in the same frame. Same math as Inference's TrackEmbedder, kept
        as a free function here since register has no need for the rest of
        that class (throttling/caching/embedding).
        """
        area = max(1, (det.x2 - det.x1) * (det.y2 - det.y1))
        worst = 0.0
        for other in detections:
            if other is det:
                continue
            ix1 = max(det.x1, other.x1)
            iy1 = max(det.y1, other.y1)
            ix2 = min(det.x2, other.x2)
            iy2 = min(det.y2, other.y2)
            iw, ih = ix2 - ix1, iy2 - iy1
            if iw <= 0 or ih <= 0:
                continue
            worst = max(worst, (iw * ih) / area)
        return worst

    @staticmethod
    def _composite_score(report: QualityReport) -> float:
        """
        A single 0..1 ranking number used only to pick which candidates to
        KEEP when a track's gallery is over capacity (see gallery.py). Not
        used for accept/reject -- that's the discrete checks above. Blur and
        confidence dominate since they are the strongest visual-quality
        signals; occlusion is subtracted as a penalty.
        """
        blur_component = min(1.0, report.blur / 200.0)
        conf_component = max(0.0, min(1.0, report.confidence))
        occlusion_penalty = report.occlusion
        score = 0.5 * blur_component + 0.4 * conf_component - 0.3 * occlusion_penalty
        return max(0.0, min(1.0, score))
