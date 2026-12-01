from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from pipeline.common import ROOT, load_config, load_image
from pipeline.ocr import draw_overlay
from pipeline.run import Pipeline

st.set_page_config(page_title="Receipt pipeline", layout="wide")

SAMPLES = ROOT / "data" / "samples"
STATUS = {
    "ok": ("success", "Valid – all checks passed"),
    "warnings": ("warning", "Valid, with warnings"),
    "invalid": ("error", "Invalid – validation errors remain"),
    "not_a_document": ("info", "Not a receipt or invoice – pipeline stopped after classification"),
    "error": ("error", "Pipeline error"),
}


@st.cache_resource(show_spinner="Loading models…")
def get_pipeline() -> Pipeline:
    return Pipeline(load_config())


def show_issues(issues) -> None:
    if not issues:
        st.success("No issues")
    for i in issues:
        box = st.error if i.severity == "error" else st.warning
        box(f"**{i.code}** · `{i.field}`  \n{i.message}")


def items_table(data: dict) -> pd.DataFrame:
    return pd.DataFrame(data.get("items") or [], columns=["name", "qty", "unit_price", "price"])


cfg = load_config()
pipe = get_pipeline()

with st.sidebar:
    st.header("Input")
    upload = st.file_uploader("Receipt or invoice image", type=["jpg", "jpeg", "png", "webp"])
    samples = sorted(p.name for p in SAMPLES.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    sample = st.selectbox("…or a sample", ["—"] + samples)

    st.header("Options")
    retry = st.checkbox("Self-correction retry", value=True)
    clahe = st.checkbox("CLAHE contrast", value=cfg["ocr"]["clahe"])
    deskew = st.checkbox("Deskew", value=cfg["ocr"]["deskew"])

    ex = cfg["extract"]
    st.caption(f"Classifier: `{cfg['classify']['model']}`  \nOCR: EasyOCR {'+'.join(cfg['ocr']['languages'])}  \n"
               f"LLM: `{ex[ex['backend']]['model']}` ({ex['backend']})")

st.title("Receipt / invoice pipeline")
st.caption("CLIP classification → OpenCV + EasyOCR → LLM extraction → validation with self-correction")

if upload is not None:
    image, name = load_image(Image.open(upload)), upload.name
elif sample != "—":
    image, name = load_image(SAMPLES / sample), sample
else:
    st.info("Upload an image or pick a sample in the sidebar.")
    st.stop()

col_img, col_run = st.columns([1, 2])
col_img.image(image, caption=name, width="stretch")

key = (name, retry, clahe, deskew)
if col_run.button("Run pipeline", type="primary") or st.session_state.get("key") == key:
    if st.session_state.get("key") != key:
        pipe.retry = retry
        with col_run, st.spinner("Running… (the first LLM call loads the model)"):
            try:
                st.session_state.result = pipe.process(image, ROOT / cfg["output_dir"] / "app" / Path(name).stem,
                                                       name=name, clahe=clahe, deskew=deskew)
                st.session_state.key = key
            except Exception as e:
                col_run.error(f"{type(e).__name__}: {e}")
                st.stop()
    r = st.session_state.result
else:
    st.stop()

kind, label = STATUS[r.status]
getattr(col_run, kind)(f"**{label}**")
t = r.timings
col_run.caption("  ·  ".join(f"{k.removesuffix('_s')}: {v:.2f}s" for k, v in t.items()))

if r.final:
    f = r.final
    fmt = lambda v: "—" if v is None else f"{v:g}" if isinstance(v, float) else str(v)
    labels = {"vendor": "Vendor", "date": "Date", "total": "Total", "vat": "VAT"}
    col_run.markdown("\n".join(f"- **{label}:** {fmt(f[k])}" for k, label in labels.items()))
    col_run.dataframe(items_table(f), hide_index=True, width="stretch")
if r.warnings:
    with col_run.expander(f"{len(r.warnings)} issues", expanded=r.status == "invalid"):
        for w in r.warnings:
            st.write(f"- {w}")

st.divider()
tabs = st.tabs(["1 · Classification", "2 · OCR", "3 · Extraction", "4 · Validation"])

with tabs[0]:
    c = r.classification
    st.write(f"Label: **{c.label}** (confidence {c.confidence:.2f}) – "
             + ("continue" if c.is_document else "stop: not a document"))
    st.bar_chart(pd.Series(c.scores, name="probability"), horizontal=True)
    for w in c.warnings:
        st.warning(w)

with tabs[1]:
    if r.ocr is None:
        st.info("Skipped.")
    else:
        o = r.ocr
        thr = cfg["ocr"]["low_conf_threshold"]
        m = st.columns(4)
        m[0].metric("Lines", len(o.lines))
        m[1].metric("Mean confidence", f"{o.mean_confidence:.2f}")
        m[2].metric("Low-confidence words", len(o.low_confidence_words))
        m[3].metric("Deskew angle", f"{o.deskew_angle:+.1f}°")
        a, b = st.columns(2)
        a.image(r.preprocessed, caption="Preprocessed (grayscale, CLAHE, deskew)", width="stretch")
        overlay = cv2.cvtColor(draw_overlay(r.preprocessed, o, thr), cv2.COLOR_BGR2RGB)
        b.image(overlay, caption=f"Detected text – red: confidence < {thr}", width="stretch")
        st.dataframe(pd.DataFrame([{"text": l.text, "confidence": l.confidence, "min word confidence": l.min_confidence}
                                   for l in o.lines]), hide_index=True, width="stretch")
        for w in o.warnings:
            st.warning(w)

with tabs[2]:
    e = r.extraction
    if e is None:
        st.info("Skipped.")
    else:
        llm = e.llm
        st.caption(f"{llm['backend']} / {llm['model']} · {llm['seconds']:.1f}s · "
                   f"{llm['prompt_tokens']} prompt + {llm['completion_tokens']} completion tokens")
        if e.error:
            st.error(f"Could not parse the answer: {e.error}")
        else:
            st.dataframe(items_table(e.data), hide_index=True, width="stretch")
            st.json({k: v for k, v in e.data.items() if k != "items"})
        with st.expander("Raw LLM answer"):
            st.code(e.raw, language="json")

with tabs[3]:
    v = r.validation
    if v is None:
        st.info("Skipped.")
    else:
        st.subheader("First answer")
        show_issues(v.issues_initial)
        if v.retried:
            st.subheader("After self-correction retry")
            if v.fixed_by_retry:
                st.success("The retry fixed all errors.")
            else:
                st.warning(f"The retry did not fix all errors – using the {v.used} answer.")
            show_issues(v.issues_retry)
            if v.retry and v.retry.data:
                st.dataframe(items_table(v.retry.data), hide_index=True, width="stretch")
                st.json({k: val for k, val in v.retry.data.items() if k != "items"})
        elif not v.valid_initial:
            st.info("Retry is turned off.")
