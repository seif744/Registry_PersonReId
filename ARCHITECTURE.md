# Architecture

The Register service builds and maintains the permanent person **identity
registry** that Inference's real-time pipeline searches against. It runs as
an independent process/repo from Inference; the two share nothing but a
Qdrant server and the ReID model's weights file.

---

## 1. Relationship to Inference

```
                Camera Streams
                     │
      ┌──────────────┴──────────────┐
      │                             │
      ▼                             ▼
 Register Service           Inference Service
 (this repo)                (../Inference, frozen)
      │                             │
      │  writes                     │  reads
      └──────────────┬──────────────┘
                     ▼
            shared local Qdrant
      "registry_gallery"   "persons"
       (this repo writes)   (Inference writes)
```

- **Register is the only writer** to `registry_gallery`. It never touches
  Inference's own `persons` collection (live observations + cross-camera
  identity, owned entirely by Inference's `identity/` package).
- **Inference is frozen and out of scope for this repo.** The "Inference
  reads registry_gallery for known-identity lookups" arrow in the product
  spec is an integration *contract* this repo satisfies (a stable
  collection name, payload schema, and shared embedding space) -- wiring
  Inference's `IdentityService` to actually query it is a separate change
  to the Inference repo, not something this repo implements or requires.
- Both services load the **same OSNet checkpoint**
  (`src/reid/weights/osnet_x1_0_market1501.pth`) so a vector written by
  Register and a vector produced by Inference's live embedder are directly
  comparable by cosine similarity -- this is what makes "identify
  immediately, no restart" possible once Inference is wired up to search
  `registry_gallery`.

---

## 2. Pipeline

```
                        config.yaml
                            │
                            ▼
                    register_main.py
                            │
   ┌─────────────────────────────────────────────────────────────┐
   │ 1. VideoSource          video/stream  → frame                │  (reused, unchanged)
   │ 2. (optional) resize    frame         → frame (downscaled)   │
   │ 3. PersonDetector       frame         → [Detection+track_id] │  (reused, unchanged;
   │                                                                YOLO11n + ByteTrack)
   │ 4. TrackSampler         frame+dets    → Candidate crops      │  NEW
   │      └─ temporal throttle (skip every `sampling.interval` frames per track)
   │      └─ quality gate (blur / size / aspect / brightness / confidence / occlusion)
   │ 5. TrackGallery         Candidate     → pending_review/track_<id>/  │  NEW
   │      └─ keeps the best `gallery.max_candidates_per_track` crops per track
   │      └─ writes crop jpgs + manifest.json as it goes (crash-safe)
   │ 6. live preview window (optional, reuses drawing.py)          │
   └─────────────────────────────────────────────────────────────┘
                            │  (video ends / register_main.py exits)
                            ▼
   ┌─────────────────────────────────────────────────────────────┐
   │ 7. Registration UI — registry_app.py (Streamlit)                │
   │      thin front-end over enroll/registrar.py:                   │
   │      for each track in pending_review/<camera>/:                │
   │        show candidate crops + quality info                      │
   │        operator: new person / existing person / skip             │
   │        operator: which crop indices to approve                   │
   │      registrar.register_crops(), ONLY for approved crops:         │
   │        ReIDExtractor.extract_batch  → 512-d embeddings          │  (reused, unchanged)
   │        PersonVectorStore.add_many   → upsert into registry_gallery │ (reused, unchanged)
   │        update metadata.json only, no permanent crop files       │  NEW
   │      delete the track's pending_review folder (resolved)        │
   └─────────────────────────────────────────────────────────────┘
```

---

## 3. Components

### Reused verbatim from Inference (`src/`)
- **`video_source.py`** -- decode a video file/stream into frames.
- **`detector.py`** -- `PersonDetector` (YOLO11n + ByteTrack, optional pose
  ensemble for split boxes) and the shared `crop_person()` primitive.
- **`drawing.py`** -- live-preview box/HUD overlay.
- **`reid/extractor.py`** -- `ReIDExtractor` (OSNet x1_0, 512-d,
  L2-normalized). Same checkpoint as Inference; MUST stay pinned so vectors
  from both services are comparable.
- **`database/store.py`** -- `PersonVectorStore`, a generic Qdrant wrapper.
  Collection name is a constructor argument, so it's reused unchanged for
  `registry_gallery` (Inference instantiates the same class pointed at
  `persons`).

### New (`src/enroll/`)
- **`quality.py`** -- `QualityGate`: the discrete accept/reject checks
  (blur via Laplacian variance, min width/height/area/box-area-ratio,
  aspect, brightness, detector-confidence floor, and an occlusion-ratio
  check against other detections in the same frame -- bbox overlap, the
  "or equivalent" the product spec allows in place of pose-visibility) plus
  a composite 0..1 score used only to rank candidates within a track.
- **`sampler.py`** -- `TrackSampler`: per-track temporal throttle (only
  looks at a track again after `sampling.interval` frames) feeding into
  the quality gate; emits `Candidate` objects.
- **`gallery.py`** -- `TrackGallery`: bounds candidates per track (evicts
  the lowest-scoring one over cap) and persists them to
  `pending_review/<camera>/track_<id>/` (crop jpgs + `manifest.json`) as
  capture runs, so an interrupted run doesn't lose already-sampled
  candidates. Namespaced by camera/source name because ByteTrack restarts
  track ids from 1 per video -- without this, two cameras' `track_0001`
  would collide and merge two different people's crops.
- **`person_fs.py`** -- the `registry/person_XXXX/` filesystem layout:
  person id allocation, `metadata.json` read/write, `list_people()`. The
  filesystem, not Qdrant, is the source of truth for "who is registered" --
  Qdrant only holds the searchable vectors and payload metadata.
- **`registrar.py`** -- the one place that actually does the registration
  operation (embed only approved crops, upsert Qdrant, update `metadata.json`,
  resolve the track). `registry_app.py` calls this rather than doing it
  inline, so the UI file stays pure input-collection and the operation
  itself is unit-testable on its own.

### `registry_app.py` (Streamlit, the Registration UI)
Run with `streamlit run registry_app.py`. Loads the pending-review queue
into `st.session_state`, shows one track at a time as an image grid
(checkbox per crop, default-checked), lets the operator assign it to a new
or existing person, and calls `registrar.py` on submit. A second tab lists
everyone registered so far with a crop-history table. The ReID model and Qdrant
client are loaded once via `st.cache_resource` (both are expensive: model
weights + a network/disk handle) and reused across reruns -- Streamlit
reruns the whole script on every widget interaction, so anything that
shouldn't reload every click must be cached explicitly.

### `register_main.py` (capture only)
Single-threaded, single-source conductor (unlike Inference's
thread-per-camera `main.py`): registration is a deliberate, supervised
enrollment session, not an always-on multi-camera service. It ONLY captures
-- it never prompts for a person or crop approval. `--source` points it at
one video/stream; run it again per camera to add more before reviewing.
`--list` / `--reset-registry` are the only other subcommands (the latter
destructive, guarded by a confirmation prompt).

---

## 4. Registry storage

`registry_gallery` collection, dim 512, distance COSINE (identical schema
choice to Inference's `persons` collection, via the same `PersonVectorStore`
class). Each point is **one approved crop**, payload:

```json
{
  "person_id": 17,
  "name": "John Doe",
  "employee_id": "EMP001",
  "created_at": "2026-07-14T10:32:00",
  "quality": 0.91,
  "camera": "cam_219",
  "track_id": 42,
  "frame": 1234
}
```

(`camera`/`track_id`/`frame` are additive traceability fields beyond the
product spec's example payload -- harmless for any future Inference read
path, useful for debugging which capture session produced a given vector.)

Approved crops are embedded into Qdrant and recorded in that person's
`metadata.json`. The crop images remain in `pending_review/` only until
the operator submits the review action, after which the track is purged.

---

## 5. Why batch review, not live

The operator reviews a track only after it's fully captured (video ends or
`q`/Ctrl-C), not interleaved with the live feed. This keeps the terminal UI
simple (no threading between the capture loop and an interactive prompt) and
matches how registration is actually used: an operator runs a short,
supervised capture, then works through the resulting tracks at their own
pace -- optionally on a different machine, since `--review-only` needs
nothing but `pending_review/` on disk.
