"""Web inspection interface:  streamlit run app.py
Upload 1-6 images -> detection -> Grad-CAM -> chatbot -> corrections that retrain the model."""
import glob, os, re
import pandas as pd
import streamlit as st
from PIL import Image
from config import MODELS_DIR, CLASSES
from models import LAST_CONV
from predict import load_model, predict, preprocess
from gradcam import make_gradcam, overlay
from chatbot import MaintenanceChatbot
from panel_detect import find_panel, draw_box
from feedback import (embed, lookup, save_correction, parse_text,
                      read_status, start_retrain, is_running, LIVE_MODEL)

MAX_FILES = 6

st.set_page_config(page_title="Solar Panel Inspector", layout="wide")
st.title("AI Based Visual Inspection System for Solar Panels")

files = sorted(glob.glob(os.path.join(MODELS_DIR, "*.keras")))
if not files:
    st.error("No trained model in models/. Run `python multilabel_cnn.py` first."); st.stop()

# when a retraining job finishes, switch to the improved model once
status = read_status()
if status.get("state") == "done" and status.get("finished") != st.session_state.get("seen_finish"):
    st.session_state["seen_finish"] = status.get("finished")
    if LIVE_MODEL in files:
        st.session_state["model_sel"] = LIVE_MODEL

default = (files.index(LIVE_MODEL) if LIVE_MODEL in files
           else next((i for i, f in enumerate(files) if "mobilenet_ft_multilabel" in f), 0))
model_path = st.sidebar.selectbox("Model", files, index=default, key="model_sel")
auto_retrain = st.sidebar.checkbox("Retrain automatically after each correction", value=True)
panel_mode = st.sidebar.checkbox("Panel focus mode", value=False,
                                 help="Detect the panel, crop away the background, then classify the crop.")
if st.sidebar.button("Retrain now"):
    if not os.path.exists("feedback/feedback.csv"):
        st.sidebar.error("No corrections saved yet.")
    elif start_retrain(model_path):
        st.sidebar.info("Retraining started in the background.")


@st.fragment(run_every=5)
def retrain_status():
    running = is_running()
    if st.session_state.get("was_running") and not running:
        st.session_state["was_running"] = False
        st.rerun()                                    # job just finished: refresh the whole app
    st.session_state["was_running"] = running
    s = read_status()
    st.markdown("**Learning from corrections**")
    if running:
        st.info("Retraining in the background... the app stays usable.")
    elif s.get("state") == "done":
        st.success(s["message"])
    elif s.get("state") in ("rejected", "error"):
        st.warning(s["message"])
    else:
        st.caption("No retraining yet. Corrections you save will appear here.")


with st.sidebar:
    retrain_status()

name = os.path.basename(model_path).split("_")[0]
tag = os.path.splitext(os.path.basename(model_path))[0]
mtime = os.path.getmtime(model_path)
multilabel = "multilabel" in model_path


@st.cache_resource
def get_model(p, mtime):                              # mtime in the key reloads a retrained file
    return load_model(p)


model = get_model(model_path, mtime)

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

uploads = st.file_uploader(f"Upload 1 to {MAX_FILES} solar panel images",
                           type=["jpg", "jpeg", "png"], accept_multiple_files=True)
if len(uploads) > MAX_FILES:
    st.warning(f"Maximum {MAX_FILES} images allowed. Only the first {MAX_FILES} will be evaluated.")
    uploads = uploads[:MAX_FILES]


def analyze(upload, idx):
    key = (idx, upload.name, upload.size, model_path, mtime, panel_mode)
    cache = st.session_state.setdefault("results", {})
    if key in cache:
        return cache[key]
    orig = Image.open(upload).convert("RGB")
    img, box = find_panel(orig) if panel_mode else (orig, None)
    x = preprocess(img)
    out = predict(model, img, multilabel)
    emb = embed(model, LAST_CONV[name], x)
    hit = lookup(tag, emb)
    sim = None
    if hit:
        labels, sim = hit
        out = {"scores": out["scores"], "detected": labels, "unknown": False}
    res = {"key": key, "name": upload.name, "img": img, "orig": orig, "box": box,
           "out": out, "emb": emb, "sim": sim, "top": None, "cam_img": None}
    if not out["unknown"]:
        top = max(out["detected"], key=lambda c: out["scores"][c])
        cam, _ = make_gradcam(model, x, LAST_CONV[name], CLASSES.index(top))
        res["top"], res["cam_img"] = top, overlay(img, cam)
    cache[key] = res
    return res


def feedback_box(r, i):
    with st.expander("Wrong result? Teach the app"):
        with st.form(f"fb_{i}_{r['name']}", clear_on_submit=True):
            note = st.text_area("What is wrong?",
                                placeholder="e.g. This is dust on the panel, not electrical damage")
            picked = st.multiselect("Correct class(es)", CLASSES,
                                    help="Leave empty and the app reads the class from your text.")
            if st.form_submit_button("Save correction"):
                labels = picked or parse_text(note)
                if not labels:
                    st.error("Pick the correct class or mention it in the text (e.g. 'dust').")
                else:
                    if "Clean" in labels and len(labels) > 1:
                        labels = [c for c in labels if c != "Clean"]
                    save_correction(r["img"], labels, note, r["emb"], tag)
                    msg = f"Saved. Similar images are now treated as: {', '.join(labels)}."
                    if auto_retrain:
                        if start_retrain(model_path):
                            msg += " Retraining started in the background."
                        else:
                            msg += " Retraining is already running; this correction is included in its next round."
                    st.session_state["results"].pop(r["key"], None)
                    st.session_state.get("bots", {}).pop(r["key"], None)
                    st.session_state.get("chats", {}).pop(r["key"], None)
                    st.session_state["flash"] = msg
                    st.rerun()


if uploads:
    with st.spinner(f"Evaluating {len(uploads)} image(s)..."):
        results = [analyze(u, i) for i, u in enumerate(uploads)]

    current = {r["key"] for r in results}
    st.session_state["results"] = {k: v for k, v in st.session_state["results"].items() if k in current}
    bots = st.session_state.setdefault("bots", {})
    chats = st.session_state.setdefault("chats", {})
    for k in list(bots):
        if k not in current:
            bots.pop(k); chats.pop(k, None)

    rows = []
    for i, r in enumerate(results, 1):
        out = r["out"]
        if out["unknown"]:
            rows.append({"#": i, "Image": r["name"], "Detected class": "Unknown / not sure",
                         "Confidence": "-", "Status": "Low confidence"})
        else:
            top_score = out["scores"][r["top"]]
            rows.append({"#": i, "Image": r["name"], "Detected class": ", ".join(out["detected"]),
                         "Confidence": "Corrected" if r["sim"] else f"{top_score:.0%}",
                         "Status": (f"From your earlier correction (sim {r['sim']:.2f})" if r["sim"]
                                    else "Verify manually" if top_score < 0.60 else "OK")})
    st.subheader("Summary")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    tabs = st.tabs([f"{i}. {r['name']}" for i, r in enumerate(results, 1)])
    for i, (tab, r) in enumerate(zip(tabs, results), 1):
        with tab:
            out = r["out"]
            c1, c2 = st.columns(2)
            if panel_mode and r["box"]:
                c1.image(draw_box(r["orig"], r["box"]), caption="Panel found (green box)",
                         use_container_width=True)
            else:
                c1.image(r["orig"], caption="Input", use_container_width=True)
                if panel_mode:
                    st.warning("No panel found - the full image was used.")
            if out["unknown"]:
                st.warning("Low confidence - the model is not sure about this image. "
                           "Try a clearer, closer photo of the panel.")
                bots.pop(r["key"], None); chats.pop(r["key"], None)
            else:
                c2.image(r["cam_img"], caption=f"Grad-CAM for '{r['top']}'", use_container_width=True)
                if r["sim"]:
                    st.subheader("Detected: " + ", ".join(out["detected"]) + " (from your correction)")
                    st.success(f"Result taken from your earlier correction (similarity {r['sim']:.2f}).")
                else:
                    st.subheader("Detected: " + ", ".join(f"{c} ({out['scores'][c]:.0%})" for c in out["detected"]))
                possible = [c for c in CLASSES if c not in out["detected"] and out["scores"][c] >= 0.25]
                if possible:
                    st.info("Possible (below the detection threshold): " +
                            ", ".join(f"{c} ({out['scores'][c]:.0%})" for c in possible))
                if out["scores"][r["top"]] < 0.60 and not r["sim"]:
                    st.warning("Low confidence - please verify this panel manually.")
                st.bar_chart(out["scores"])
                if r["key"] not in bots:
                    bots[r["key"]] = MaintenanceChatbot({c: out["scores"][c] for c in out["detected"]})
                    chats[r["key"]] = [("assistant", bots[r["key"]].summary())]
            feedback_box(r, i)

    if bots:
        st.divider(); st.subheader("Maintenance assistant")
        eligible = [i for i, r in enumerate(results) if r["key"] in bots]

        def norm(s):
            return re.sub(r"[^a-z0-9]", "", s.lower())

        ORD = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
               "fourth": 3, "4th": 3, "fifth": 4, "5th": 4, "sixth": 5, "6th": 5}

        def targets(q, default_i):
            """Which images does the question refer to? name > number/ordinal > 'all' > dropdown."""
            ql, qn = q.lower(), norm(q)
            hit = set()
            for i in eligible:
                stem = norm(os.path.splitext(results[i]["name"])[0])
                if stem and stem in qn:
                    hit.add(i)
            hit |= {int(n) - 1 for n in re.findall(r"(?:image|photo|picture|panel|number|no\.?|#)\s*(\d)", ql)}
            hit |= {v for w, v in ORD.items() if re.search(rf"\b{w}\s+(image|photo|picture|panel|one)\b", ql)}
            hit = {i for i in hit if i in eligible}
            if hit:
                return sorted(hit)
            if re.search(r"\b(all|both|every|each|compare|everything)\b", ql):
                return eligible
            return [default_i]

        sel = st.selectbox("Default image (used when your question does not name one)", eligible,
                           format_func=lambda i: f"{i + 1}. {results[i]['name']}")

        sig = tuple(r["key"] for r in results)
        if st.session_state.get("chat_sig") != sig:          # new set of images -> new chat
            st.session_state["chat_sig"] = sig
            st.session_state["shared_chat"] = [("assistant", "\n\n---\n\n".join(
                f"**Image {i + 1} - {results[i]['name']}**\n\n{bots[results[i]['key']].summary()}"
                for i in eligible))]

        for role, text in st.session_state["shared_chat"]:
            st.chat_message(role).markdown(text)

        if q := st.chat_input("Ask about causes, fixes, prevention, urgency... (name an image or say 'all')"):
            ids = targets(q, sel)
            parts = [f"**Image {i + 1} - {results[i]['name']}**\n\n{bots[results[i]['key']].ask(q)}" for i in ids]
            st.session_state["shared_chat"] += [("user", q), ("assistant", "\n\n---\n\n".join(parts))]
            st.rerun()
else:
    for k in ("results", "bots", "chats"):
        st.session_state.pop(k, None)
    st.info(f"Upload up to {MAX_FILES} images to start the inspection.")