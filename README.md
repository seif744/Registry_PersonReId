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
    D --> E[(pending_review/<br/>track_*)]
    E --> F{Operator Review}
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

| Command | Does |
|---|---|
| `python register_main.py --source clip.mp4` | Capture **and** review, end to end |
| `... --source clip.mp4 --capture-only` | Just build `pending_review/` |
| `python register_main.py --review-only` | Resume/redo review, no camera needed |
| `python register_main.py --list` | Show registered people |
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
pending_review/           # scratch, cleared as tracks are reviewed
  track_0007/
    manifest.json
    frame_000045.jpg
    ...
```
