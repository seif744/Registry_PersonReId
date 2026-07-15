"""
registry_app.py  --  the Streamlit Registration UI.

    streamlit run registry_app.py

Browser front-end for the same registration step enroll/cli.py drives from
a terminal: browse pending_review/<camera>/track_*/ candidate crops, pick a
new or existing person, choose which crops to approve, submit. Both this
app and the CLI call registrar.py for the actual work (embed only approved
crops, upsert Qdrant, update metadata.json) -- this file is only concerned
with collecting operator input in a browser instead of a terminal.

Capture (running the camera/video pipeline) is NOT done here -- run
`python register_main.py --source ... --capture-only` first, then open this
app to review what it found. See README.md.
"""

import os
import sys

import cv2
import streamlit as st
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from enroll import person_fs, registrar


def load_dotenv(path=".env"):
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


@st.cache_resource(show_spinner=False)
def load_config(path="config.yaml"):
    load_dotenv()
    with open(path, "r") as f:
        return yaml.safe_load(f)


@st.cache_resource(show_spinner="Connecting to Qdrant...")
def get_store(_cfg):
    from database.store import PersonVectorStore
    store_cfg = _cfg.get("store", {})
    registry_cfg = _cfg.get("registry", {})
    url = os.environ.get("QDRANT_URL") or store_cfg.get("url") or None
    api_key = os.environ.get("QDRANT_API_KEY") or None
    return PersonVectorStore(
        path=store_cfg.get("path", "qdrant_data"), url=url, api_key=api_key,
        collection=registry_cfg.get("collection", "registry_gallery"),
    )


@st.cache_resource(show_spinner="Loading ReID model (same checkpoint Inference uses)...")
def get_extractor(_cfg):
    from reid.extractor import ReIDExtractor
    reid_cfg = _cfg.get("reid", {})
    return ReIDExtractor(weights=reid_cfg["weights"], device=reid_cfg.get("device"))


def refresh_queue():
    st.session_state.queue = registrar.find_track_dirs(
        st.session_state.pending_dir)
    st.session_state.pos = 0


def render_review_tab(cfg, store, extractor):
    pending_dir = cfg["gallery"].get("pending_dir", "pending_review")
    registry_dir = cfg["registry"]["dir"]
    st.session_state.pending_dir = pending_dir

    if "queue" not in st.session_state:
        refresh_queue()

    col_a, col_b = st.columns([1, 5])
    with col_a:
        if st.button("Refresh queue"):
            refresh_queue()
            st.rerun()
    with col_b:
        st.caption(f"{len(st.session_state.queue)} track(s) pending review "
                   f"under `{pending_dir}/`")

    queue = st.session_state.queue
    pos = st.session_state.pos
    if pos >= len(queue):
        st.success("All caught up -- no pending tracks left to review.")
        return

    track_dir = queue[pos]
    manifest = registrar.load_manifest(track_dir)
    candidates = manifest["candidates"]
    camera = manifest.get("camera") or "unknown camera"

    st.subheader(f"{camera}  /  Track {manifest['track_id']:04d}")
    st.caption(f"Track {pos + 1} of {len(queue)}  --  "
               f"{len(candidates)} candidate crop(s)")

    approve_flags = []
    cols = st.columns(4)
    for i, c in enumerate(candidates):
        q = c["quality"]
        image_path = os.path.join(track_dir, c["file"])
        with cols[i % 4]:
            if not os.path.exists(image_path):
                # Never let a missing/corrupt file crash the whole review
                # page -- surface it and just exclude this one crop instead.
                st.warning(f"Missing file: {c['file']}")
                approve_flags.append(False)
                continue
            st.image(image_path, width='stretch')
            st.caption(
                f"frame {c['frame']}  \n"
                f"blur {q['blur']:.0f} · bright {q['brightness']:.0f}  \n"
                f"occl {q['occlusion']:.2f} · conf {q['confidence']:.2f}  \n"
                f"score {q['score']:.2f}"
            )
            checked = st.checkbox(
                "Approve", value=True, key=f"{track_dir}::crop::{i}")
            approve_flags.append(checked)

    st.divider()

    people = person_fs.list_people(registry_dir)
    person_options = ["New person", "Skip track"] + [
        f"{p['person_id']}: {p['name']} (emp={p['employee_id']}, "
        f"crops={p['num_crops']})" for p in people
    ]
    decision = st.radio(
        "Assign to", person_options, key=f"{track_dir}::decision")

    person_id = None
    name = employee_id = None
    if decision == "New person":
        name = st.text_input("Name", key=f"{track_dir}::name")
        employee_id = st.text_input(
            "Employee id (optional)", key=f"{track_dir}::empid") or None
    elif decision != "Skip track":
        person_id = int(decision.split(":", 1)[0])

    if st.button("Submit", type="primary", key=f"{track_dir}::submit"):
        if decision == "Skip track":
            registrar.skip_track(track_dir)
            registrar.cleanup_empty_camera_dirs(pending_dir)
            st.session_state.pos += 1
            st.rerun()
        else:
            if decision == "New person":
                if not name or not name.strip():
                    st.error("Name is required for a new person.")
                    st.stop()
                meta = person_fs.create_person(registry_dir, name.strip(), employee_id)
                person_id = meta["person_id"]

            indices = [i + 1 for i, ok in enumerate(approve_flags) if ok]
            if not indices:
                st.warning("No crops selected -- nothing was registered; "
                           "track discarded.")
            n = registrar.register_crops(
                track_dir, manifest, person_id, indices, registry_dir,
                store, extractor)
            registrar.cleanup_empty_camera_dirs(pending_dir)
            if n:
                st.toast(f"Registered {n} crop(s) for person_id={person_id}.")
            st.session_state.pos += 1
            st.rerun()


def render_people_tab(cfg):
    registry_dir = cfg["registry"]["dir"]
    people = person_fs.list_people(registry_dir)
    if not people:
        st.info("No people registered yet.")
        return
    st.dataframe(people, width='stretch', hide_index=True)

    picked = st.selectbox(
        "Preview a person's crops",
        [p["person_id"] for p in people],
        format_func=lambda pid: next(p["name"] for p in people if p["person_id"] == pid),
    )
    meta = person_fs.load_metadata(registry_dir, picked)
    if not meta.get("crops"):
        st.info("No approved crops stored for this person yet.")
        return

    st.dataframe(meta["crops"], width='stretch', hide_index=True)


def main():
    st.set_page_config(page_title="Register", layout="wide")
    st.title("Register")

    cfg = load_config()
    store = get_store(cfg)
    extractor = get_extractor(cfg)

    review_tab, people_tab = st.tabs(["Review pending tracks", "Registered people"])
    with review_tab:
        render_review_tab(cfg, store, extractor)
    with people_tab:
        render_people_tab(cfg)


if __name__ == "__main__":
    main()
