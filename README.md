# Register

Register is the supervised enrollment side of the person ReID system. It is
the only writer to the permanent identity registry and it runs separately from
`Inference`.

This repository has one job:

1. Capture people from a video or stream.
2. Filter and organize the best candidate crops per track.
3. Let an operator review those crops.
4. Save approved embeddings into the shared Qdrant registry and update the
   person metadata on disk.

Full pipeline details live in [ARCHITECTURE.md](ARCHITECTURE.md).

```mermaid
graph TD
    A[📹 Video / Stream] --> B[Decode Frames]
    B --> C[Detect + Track<br/><sub>YOLO11n + ByteTrack</sub>]
    C --> D[Temporal Sample<br/><sub>skip near-duplicate frames</sub>]
    D --> E[Quality Gate<br/><sub>blur · size · aspect · occlusion</sub>]
    E --> F[(pending_review/<br/>camera/track_*)]
    F --> G{Operator Review<br/><sub>Streamlit UI</sub>}
    G -->|new person| H[Create Person]
    G -->|existing person| I[Pick Person]
    G -->|skip| J[Discard Track]
    H --> K[Approve Crops]
    I --> K
    K --> L[Embed Approved Only<br/><sub>OSNet · 512-d</sub>]
    L --> M[(Qdrant<br/>registry_gallery)]
    L --> N[(registry/person_XXXX/<br/>metadata.json only)]

    style F fill:#2d2d2d,color:#fff
    style M fill:#1b4332,color:#fff
    style N fill:#1b4332,color:#fff
    style J fill:#4a1f1f,color:#fff
```

## End-To-End Flow

### 1. Capture

Run `register_main.py` with a video file or stream URL. This stage:

- opens the source with `src/video_source.py`
- runs person detection and tracking with `src/detector.py`
- samples tracks at intervals with `src/enroll/sampler.py`
- rejects low-quality crops with `src/enroll/quality.py`
- writes accepted candidates to `pending_review/<camera>/track_####/` with
  `src/enroll/gallery.py`

Nothing is registered yet. This stage only produces reviewable candidate
tracks on disk.

### 2. Review

Open `registry_app.py` with Streamlit. The review UI:

- reads the queue of pending tracks
- shows candidate crops for one track at a time
- lets the operator create a new person or choose an existing one
- lets the operator approve or reject individual crops
- calls `src/enroll/registrar.py` to finish the registration

### 3. Persist

When the operator submits a track:

- approved crops are embedded with `src/reid/extractor.py`
- embeddings are written to Qdrant in `registry_gallery`
- person metadata is updated in `registry/person_XXXX/metadata.json`
- the reviewed `pending_review/<camera>/track_####/` folder is deleted

Important: this repo does **not** keep permanent crop images under `registry/`.
The permanent record is the metadata file plus the Qdrant vectors. The crop
files live only in `pending_review/` until review is finished.

## Repository Map

| File | Purpose |
|---|---|
| `register_main.py` | Capture entry point. Reads config, processes one source, and writes review candidates. |
| `registry_app.py` | Streamlit review UI. Lets an operator approve crops and register people. |
| `config.yaml` | Main configuration for capture, quality, storage, and UI settings. |
| `src/video_source.py` | Opens a video file and yields decoded frames. |
| `src/detector.py` | Person detection and tracking with YOLO + ByteTrack. |
| `src/drawing.py` | Optional live preview overlay during capture. |
| `src/reid/extractor.py` | ReID embedding model. Produces 512-d vectors. |
| `src/database/store.py` | Qdrant wrapper used to store searchable vectors. |
| `src/enroll/sampler.py` | Decides when a track should produce a candidate crop. |
| `src/enroll/quality.py` | Rejects blurry, tiny, or occluded crops. |
| `src/enroll/gallery.py` | Stores candidate crops and manifests under `pending_review/`. |
| `src/enroll/person_fs.py` | Manages `registry/person_XXXX/` folders and metadata. |
| `src/enroll/registrar.py` | Executes the final registration step. |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d
```

The Qdrant server is shared with `Inference`. Start only the shared local
server, not a second one from another stack.

## Run Capture

Capture one source at a time:

```bash
python register_main.py --source clip.mp4
```

Useful options:

- `--source <path-or-url>` overrides `config.yaml`
- `--list` prints registered people and exits
- `--reset-registry` clears the Qdrant `registry_gallery` collection

If you want to process a different camera, run capture again with a different
source before opening the review UI. Each source gets its own subdirectory
under `pending_review/`, so tracks do not collide.

## Run Review

Once candidate crops exist on disk:

```bash
streamlit run registry_app.py
```

From the UI:

- review one track at a time
- uncheck any crops you do not want to keep
- create a new person or select an existing one
- submit to write the approved embeddings and clean up the reviewed track

The second tab shows everyone already registered and their crop history stored
in `metadata.json`.

## Configuration Guide

`config.yaml` is the main control surface.

| Section | What it controls |
|---|---|
| `source` | Input video/stream, source name, optional frame limit, and resize width. |
| `detector` | YOLO model, confidence threshold, and optional pose ensemble. |
| `tracker` | ByteTrack enablement and tracker config. |
| `sampling` | How often the same track can be sampled again. |
| `quality` | Blur, size, aspect, brightness, confidence, and occlusion gates. |
| `gallery` | How many candidate crops to keep per track and where to store them. |
| `reid` | OSNet checkpoint and device used for embeddings. |
| `registry` | Permanent registry folder and Qdrant collection name. |
| `store` | Qdrant path or server URL. |
| `display` | Optional live preview window during capture. |

## Storage Layout

```text
registry/
  person_0001/
    metadata.json
pending_review/
  camera_name/
    track_0007/
      manifest.json
      frame_000045.jpg
      frame_000060.jpg
```

What lives where:

- `pending_review/` is temporary working storage for unreviewed crops
- `registry/person_XXXX/metadata.json` is the permanent on-disk record for a
  person
- Qdrant `registry_gallery` stores the searchable embeddings and payload data

## How The Code Fits Together

The practical execution order is:

1. `register_main.py` loads `config.yaml`.
2. `src/video_source.py` decodes one frame at a time.
3. `src/detector.py` detects people and assigns track IDs.
4. `src/enroll/sampler.py` throttles duplicate samples from the same track.
5. `src/enroll/quality.py` rejects crops that are not good enough to review.
6. `src/enroll/gallery.py` writes accepted crops to `pending_review/`.
7. `registry_app.py` loads the queue in Streamlit.
8. `src/enroll/registrar.py` embeds only approved crops and updates storage.

That separation is intentional:

- capture is non-interactive
- review is interactive
- registration is centralized in one function so the UI and any future CLI
  stay consistent

## Notes

- This service and `Inference` use the same OSNet weights so embeddings are
  comparable.
- `registry/` is source-of-truth metadata, not a photo archive.
- `pending_review/` can be safely deleted after tracks are reviewed.
- See [ARCHITECTURE.md](ARCHITECTURE.md) for the deeper component-level design.
