"""
register_main.py  --  the CAPTURE entry point for the Register service.

    python register_main.py --source clip.mp4

This is the "conductor" for the capture side of enrollment ONLY. It reads
config.yaml and runs, for ONE video/stream source:

    STAGE 1-2   VideoSource        video/stream -> frame
    STAGE 3-4   PersonDetector     frame        -> [Detection + track_id]  (YOLO11n + ByteTrack)
    STAGE 5     TrackSampler       frame+dets   -> Candidate crops (temporal sampling + quality gate)
    STAGE 6     TrackGallery       Candidate    -> pending_review/<camera>/track_<id>/ (crops + manifest.json)

Reviewing what capture produced (new/existing person, which crops to
approve) is the Streamlit app's job -- run `streamlit run registry_app.py`
once you have candidates on disk. This file never prompts for that; it's a
non-interactive capture step you can run repeatedly (once per camera) before
reviewing everything together.

Unlike Inference's main.py, this is single-threaded and single-source on
purpose: registration is a deliberate, supervised enrollment session (one
operator watching one camera), not an always-on multi-camera pipeline. It
reuses Inference's video_source.py, detector.py, drawing.py, reid/extractor.py
and database/store.py UNCHANGED -- only the registration-specific stages
(enroll/*) are new.

Both this service and Inference point at the SAME local Qdrant server
(config.yaml -> store.url); this service is the ONLY writer to the
`registry_gallery` collection Inference will (separately, out of scope here)
read from. Inference's own repo/collection is never touched by this file.
"""

import argparse
import os
import shutil
import sys

import cv2
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from video_source import VideoSource
from detector import PersonDetector
from drawing import draw_detections, draw_hud
from enroll.sampler import TrackSampler
from enroll.gallery import TrackGallery
from enroll import person_fs


def load_dotenv(path=".env"):
    """Minimal .env loader -- see Inference/main.py for the same pattern."""
    if not os.path.exists(path):
        return
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_source(args, cfg):
    """--source overrides config.yaml's source.video. Returns (name, path)."""
    src_cfg = cfg.get("source", {})
    path = args.source or src_cfg.get("video")
    if not path:
        raise SystemExit(
            "[register] No video source given. Pass --source <path-or-url> "
            "or set source.video in config.yaml."
        )
    name = src_cfg.get("name") or os.path.splitext(os.path.basename(str(path)))[0]
    is_url = isinstance(path, str) and "://" in path
    if not is_url and not os.path.exists(path):
        raise SystemExit(f"[register] Video file not found: {path}")
    return name, path


def build_store(cfg):
    from database.store import PersonVectorStore
    store_cfg = cfg.get("store", {})
    registry_cfg = cfg.get("registry", {})
    url = os.environ.get("QDRANT_URL") or store_cfg.get("url") or None
    api_key = os.environ.get("QDRANT_API_KEY") or None
    path = store_cfg.get("path", "qdrant_data")
    return PersonVectorStore(
        path=path, url=url, api_key=api_key,
        collection=registry_cfg.get("collection", "registry_gallery"),
    )


def run_capture(name, path, cfg):
    """STAGE 1-6: decode, detect+track, sample, quality-gate, and persist
    candidate crops to pending_review/. Returns nothing -- everything useful
    is on disk for the review step."""
    det_cfg = cfg["detector"]
    trk_cfg = cfg["tracker"]
    src_cfg = cfg.get("source", {})
    sampling_cfg = cfg.get("sampling", {})
    gallery_cfg = cfg.get("gallery", {})
    disp_cfg = cfg.get("display", {})

    max_frames = src_cfg.get("max_frames", 0)
    resize_width = src_cfg.get("resize_width", 0)

    # Start this camera's pending_review/<name>/ folder clean. Without this,
    # re-running capture for the same source (e.g. after a crash, or just
    # re-testing) would let a fresh in-memory TrackGallery accumulate NEW
    # candidates in a directory that still has an OLD run's leftover files
    # and manifest -- the two views of "what's in this track" disagree, and
    # a stale manifest entry pointing at a file that no longer matches
    # reality is exactly what crashes the review UI later.
    camera_pending_dir = os.path.join(
        gallery_cfg.get("pending_dir", "pending_review"), name)
    if os.path.isdir(camera_pending_dir):
        shutil.rmtree(camera_pending_dir)

    detector = PersonDetector(
        model_path=det_cfg["model"],
        confidence_threshold=det_cfg["confidence_threshold"],
        person_class_id=det_cfg["person_class_id"],
        tracker_config=trk_cfg["config"],
        pose_ensemble=det_cfg.get("pose_ensemble"),
    )
    sampler = TrackSampler(
        interval=sampling_cfg.get("interval", 15),
        quality_cfg=cfg.get("quality"),
    )
    gallery = TrackGallery(
        source_name=name,
        pending_dir=gallery_cfg.get("pending_dir", "pending_review"),
        max_per_track=gallery_cfg.get("max_candidates_per_track", 12),
    )

    show_window = disp_cfg.get("show_window", True)
    if show_window and not os.environ.get("DISPLAY"):
        # No X server reachable (headless box, plain WSL without WSLg/an X
        # server forwarded in) -- cv2.imshow's bundled Qt/xcb plugin doesn't
        # just fail gracefully here, it can abort the whole process. Fail
        # SAFE instead: skip the preview rather than crash the capture.
        print("[register] display.show_window is on but no DISPLAY is set "
              "-> running headless instead.")
        show_window = False

    frame_index = 0
    tracks_seen = set()

    print(f"[register] Capturing from '{path}' (source name: {name}).")
    with VideoSource(path=path) as cam:
        for frame in cam.frames():
            if resize_width and frame.shape[1] > resize_width:
                scale = resize_width / frame.shape[1]
                frame = cv2.resize(
                    frame, (resize_width, int(round(frame.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA)

            detections = (detector.track(frame) if trk_cfg["enabled"]
                          else detector.detect(frame))

            for candidate in sampler.sample(frame, detections, frame_index):
                gallery.add(candidate)
                tracks_seen.add(candidate.track_id)

            if show_window:
                try:
                    annotated = draw_detections(frame.copy(), detections)
                    annotated = draw_hud(annotated, person_count=len(detections))
                    cv2.imshow(name, annotated)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        print("[register] 'q' pressed -> stopping capture.")
                        break
                except cv2.error as e:
                    print(f"[register] Live preview failed ({e}); "
                          f"continuing headless.")
                    show_window = False

            frame_index += 1
            if frame_index % 30 == 0:
                print(f"[register] frame {frame_index}: "
                      f"{len(tracks_seen)} track(s) sampled so far")

            if max_frames and frame_index >= max_frames:
                print(f"[register] Reached max_frames={max_frames}, stopping.")
                break

    gallery.finalize()
    if show_window:
        cv2.destroyAllWindows()
    print(f"[register] Capture done: {frame_index} frame(s), "
          f"{len(tracks_seen)} track(s) with candidate crops in "
          f"'{gallery.pending_dir}/'.")


def run_list(cfg):
    people = person_fs.list_people(cfg["registry"]["dir"])
    if not people:
        print("[register] No people registered yet.")
        return
    print(f"{'ID':>6}  {'Name':<24}  {'Employee ID':<14}  Crops")
    for p in people:
        print(f"{p['person_id']:>6}  {str(p['name']):<24}  "
              f"{str(p['employee_id']):<14}  {p['num_crops']}")


def run_reset_registry(cfg):
    store = build_store(cfg)
    confirm = input(
        f"This will DELETE every vector in the '{cfg['registry']['collection']}' "
        f"Qdrant collection. Type 'yes' to confirm: "
    ).strip().lower()
    if confirm != "yes":
        print("[register] Aborted.")
        return
    store.reset()
    print(f"[register] Cleared '{cfg['registry']['collection']}' "
          f"(now {store.count()} points).")


def parse_args():
    p = argparse.ArgumentParser(
        description="Capture step for the Register service. Review pending "
                    "candidates afterward with: streamlit run registry_app.py")
    p.add_argument("--source", metavar="PATH_OR_URL", default=None,
                    help="Video file or RTSP/HTTP stream URL. Overrides "
                         "config.yaml's source.video.")
    p.add_argument("--list", action="store_true",
                    help="List registered people and exit.")
    p.add_argument("--reset-registry", action="store_true",
                    help="DESTRUCTIVE: wipe the registry_gallery Qdrant "
                         "collection (crops on disk under registry/ are kept).")
    return p.parse_args()


def main():
    args = parse_args()
    load_dotenv()
    cfg = load_config()

    if args.list:
        run_list(cfg)
        return
    if args.reset_registry:
        run_reset_registry(cfg)
        return

    name, path = resolve_source(args, cfg)
    run_capture(name, path, cfg)
    print("[register] Capture done. Review candidates with: "
          "streamlit run registry_app.py")


if __name__ == "__main__":
    main()
