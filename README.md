# Register

Real-time **Register service** for the person-ReID system — the only writer
to the permanent identity registry (Qdrant `registry_gallery` +
`registry/person_XXXX/` folders). Runs alongside, never inside, `Inference`.
Full pipeline details: [ARCHITECTURE.md](ARCHITECTURE.md).

```mermaid
graph TD
    A[📹 Video / Stream] --> B[Detect + Track<br/><sub>YOLO11n + ByteTrack</sub>]
    B --> C[Temporal Sample<br/><sub>skip near-duplicate frames</sub>]
    C --> D[Quality Gate<br/><sub>blur · size · aspect · occlusion</sub>]
    D --> E[(pending_review/<br/>cam/track_*)]
    E --> F{Operator Review<br/><sub>Streamlit UI</sub>}
    F -->|new person| G[Create Person]
    F -->|existing person| H[Pick Person]
    F -->|skip| X[Discard Track]
    G --> I[Approve Crops]
    H --> I
    I --> J[Embed Approved Only<br/><sub>OSNet · 512-d</sub>]
    J --> K[(Qdrant<br/>registry_gallery)]
    J --> L[(registry/person_XXXX/)]

    style E fill:#2d2d2d,color:#fff
    style K fill:#1b4332,color:#fff
    style L fill:#1b4332,color:#fff
    style X fill:#4a1f1f,color:#fff
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d   # shared local Qdrant -- do NOT also start Inference's compose stack
```

`reid.weights` in `config.yaml` points at the same OSNet checkpoint Inference
uses, so registered vectors live in the space Inference searches.

## Usage

**1. Capture** — build `pending_review/` from a video/stream (one camera at a time):

```bash
python register_main.py --source clip.mp4
```

Run it again with a different `--source` to add more cameras before
reviewing — each is namespaced under its own `pending_review/<camera>/`, so
nothing collides. This step is capture-only; it never prompts you.

**2. Review** — the browser UI, once capture has produced candidates:

```bash
streamlit run registry_app.py
```

Browse each pending track's crops as an image grid, uncheck any you don't
want, assign to a new or existing person, and submit — only approved crops
get embedded and upserted into `registry_gallery`. A second tab lists
everyone already registered.

| Other commands | Does |
|---|---|
| `python register_main.py --list` | Print registered people and exit |
| `python register_main.py --reset-registry` | ⚠️ Wipe `registry_gallery` |

`--source` accepts a file path or RTSP/HTTP URL, and overrides
`config.yaml`'s `source.video`.

## Layout

```
registry/
  person_0001/
    metadata.json
    crop_001.jpg
    ...
pending_review/            # scratch, cleared as tracks are reviewed
  cam_219/
    track_0007/
      manifest.json
      frame_000045.jpg
      ...
```
