import html
import json

import pandas as pd
import streamlit as st

from src import config
from src.error_analysis import build_error_frame, sample_path
from src.explain import explain
from src.predict import SentimentPredictor
from src.hub import ensure_model

LABEL_ORDER = ["negative", "neutral", "positive"]
LOW_CONFIDENCE = 0.6
MAX_CHARS = 2000
MAX_SHOWN = 600
PAGE_SIZE = 5
SUPPORT_RGB = "33, 150, 243"
OPPOSE_RGB = "255, 152, 0"
MAX_ALPHA = 0.75
MIN_PEAK = 0.01

CASES = [
    {
        "title": "Sarcasm",
        "text": "يا سلام، كتاب رائع فعلا، نمت بعد عشر دقائق من بدايته!",
        "note": "A sarcastic complaint. The model reads the praise words and misses the joke. "
        "Sarcasm is probably rare in star-rated book reviews, and it was the clearest failure in our hand-written tests.",
    },
    {
        "title": "Plainly neutral, called negative",
        "text": "الكتاب متوسط المستوى، فيه فصول جيدة وأخرى ضعيفة.",
        "note": "A sentence that says 'average, some good chapters and some weak ones'. "
        "The model calls it negative with high confidence. Neutral is the weakest class (test F1 about 0.43).",
    },
    {
        "title": "Mixed review",
        "text": "الفكرة ممتازة لكن التنفيذ مخيب للآمال والنهاية ضعيفة.",
        "note": "One praise and two criticisms. Negative is arguable, and the low confidence shows the model is unsure.",
    },
    {
        "title": "Negation (works)",
        "text": "ليست رواية سيئة على الإطلاق، بل أعجبتني كثيرا.",
        "note": "'Not bad at all, I liked it a lot' is read correctly as positive, but with low confidence (about 0.5).",
    },
    {
        "title": "Label problem: neutral label (test set)",
        "text": "لغة عربية جيدة, حبكة ضعيفة, مملة لدرجة لم تدفعني لإنهائها عزازيل لا تقارن بها أبداً زيدان غير موفق فيها على الإطلاق ندمت على شرائها",
        "note": "A review from the test set labelled neutral (3 stars). The text says the reader regretted buying it. "
        "The model says negative; in our tagged error sample the label, not the model, was the problem in cases like this.",
    },
    {
        "title": "Label problem: positive label (test set)",
        "text": "مكملتهاش !",
        "note": "A test-set review labelled positive, but 'I did not finish it' reads as negative, which is what the model says.",
    },
]

STYLE = """
<style>
textarea { direction: rtl; text-align: right; font-size: 1.1rem; }
.rtl { direction: rtl; text-align: right; font-size: 1.15rem; line-height: 2.1; }
</style>
"""


@st.cache_resource(show_spinner="Loading model (the first start downloads about 600 MB)...")
def load_predictor():
    """Download the model if needed and load it once per server process."""
    ensure_model(config.BEST_MODEL)
    return SentimentPredictor("labr")


@st.cache_data
def load_test_scores():
    """Read the saved test macro-F1 of every model."""
    path = config.METRICS_DIR / "labr_test_results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    return {key: value["macro_f1"] for key, value in results.items()}


@st.cache_data(show_spinner=False)
def run_prediction(text, temperature):
    """Predict one text at a given temperature."""
    return load_predictor().predict(text, temperature)


@st.cache_data(show_spinner=False)
def run_explanation(text, temperature):
    """Score every word of one text at a given temperature."""
    return explain(load_predictor(), text, temperature)


@st.cache_data
def load_errors():
    """Load the test errors of the best model with the manual tags attached."""
    _, errors = build_error_frame("labr", config.BEST_MODEL)
    path = sample_path("labr", config.BEST_MODEL)
    if path.exists():
        tags = pd.read_csv(path, encoding="utf-8-sig")[["row_id", "error_type"]]
        errors = errors.merge(tags, on="row_id", how="left")
    else:
        errors["error_type"] = ""
    errors["error_type"] = errors["error_type"].fillna("").astype(str)
    return errors.reset_index(drop=True)


def rtl_block(text):
    """Return an escaped right-to-left HTML block."""
    return f'<div class="rtl">{html.escape(text)}</div>'


def highlight_html(words, scores):
    """Return HTML where each scored word is shaded by its occlusion score."""
    peak = max((abs(score) for score in scores), default=0.0)
    parts = []
    for index, word in enumerate(words):
        if index >= len(scores) or peak < MIN_PEAK:
            parts.append(html.escape(word))
            continue
        strength = min(1.0, abs(scores[index]) / peak) * MAX_ALPHA
        colour = SUPPORT_RGB if scores[index] > 0 else OPPOSE_RGB
        parts.append(
            f'<span style="background: rgba({colour}, {strength:.2f}); padding: 2px 5px; '
            f'border-radius: 4px;" title="{scores[index]:+.3f}">{html.escape(word)}</span>'
        )
    return f'<div class="rtl">{" ".join(parts)}</div>'


def submit():
    """Store the typed review as the one to analyze."""
    st.session_state["submitted"] = st.session_state["review_text"].strip()
    st.session_state["note"] = ""


def load_case(index):
    """Load a hard case into the text box and analyze it."""
    case = CASES[index]
    st.session_state["review_text"] = case["text"]
    st.session_state["submitted"] = case["text"]
    st.session_state["note"] = case["note"]


def next_page():
    """Draw a new random page of errors."""
    st.session_state["page_seed"] += 1


def render_analysis(predictor, text, calibrated):
    """Show the prediction, the confidence comparison and the word highlighting."""
    temperature = predictor.temperature if calibrated else 1.0
    alternate = 1.0 if calibrated else predictor.temperature

    with st.spinner("Scoring words..."):
        explanation = run_explanation(text, temperature)
    selected = explanation["confidence"]
    other = run_prediction(text, alternate)["confidence"]
    raw, tuned = (other, selected) if calibrated else (selected, other)

    st.subheader(explanation["label"].capitalize())
    mode = "Calibrated" if calibrated else "Raw"
    st.progress(selected, text=f"{mode} confidence: {selected:.0%}")
    st.caption(f"Raw confidence (T = 1.00): {raw:.0%}  |  Calibrated (T = {predictor.temperature:.2f}): {tuned:.0%}")
    if selected < LOW_CONFIDENCE:
        st.warning("Low confidence: the review may be mixed or borderline.")

    probabilities = pd.Series(run_prediction(text, temperature)["probabilities"]).reindex(LABEL_ORDER)
    st.bar_chart(probabilities)

    st.markdown("**Which words drove the prediction?**")
    st.markdown(highlight_html(explanation["words"], explanation["scores"]), unsafe_allow_html=True)
    st.caption(
        "Blue words support the predicted label and orange words work against it. Each word is removed in turn "
        "and the change in probability is measured. This is a rough guide, since Arabic attaches particles to words."
    )
    if explanation["truncated"]:
        st.caption(f"Only the first {len(explanation['scores'])} words were scored.")

    scored = pd.DataFrame(
        {"word": explanation["words"][: len(explanation["scores"])], "effect": explanation["scores"]}
    ).sort_values("effect", ascending=False)
    with st.expander("Word scores"):
        st.dataframe(scored.round(3), hide_index=True)


def render_analyze_tab(predictor):
    """Render the single-review tab with the hard-cases gallery."""
    st.session_state.setdefault("review_text", "")

    with st.expander("Try to fool it: hard cases", expanded=True):
        columns = st.columns(2)
        for index, case in enumerate(CASES):
            columns[index % 2].button(
                case["title"], key=f"case_{index}", on_click=load_case, args=(index,), use_container_width=True
            )

    st.text_area("Review", key="review_text", height=150, max_chars=MAX_CHARS)
    left, right = st.columns([1, 2])
    left.button("Analyze", type="primary", on_click=submit)
    calibrated = right.toggle(
        "Calibrated confidence",
        value=True,
        help="Divides the model's scores by a temperature fitted on the validation set.",
    )

    if "submitted" not in st.session_state:
        return
    text = st.session_state["submitted"]
    if not text:
        st.error("Please enter a review.")
        return
    if st.session_state.get("note"):
        st.info(st.session_state["note"])
    render_analysis(predictor, text, calibrated)


def render_explorer_tab():
    """Render the error explorer for the best model on the test set."""
    errors = load_errors()
    st.write(
        f"{len(errors):,} of 5,990 test reviews are misclassified by {config.BEST_MODEL.upper()}. "
        "In our 34 manually tagged errors, label problems were the largest group, "
        "so read the text and judge for yourself."
    )

    pairs = sorted(errors["error_pair"].unique())
    chosen = st.multiselect("Error type (label -> prediction)", pairs, default=pairs)
    minimum = st.slider("Minimum model confidence", 0.0, 1.0, 0.0, 0.05)
    tags = sorted(tag for tag in errors["error_type"].unique() if tag)
    tag_choice = st.selectbox("Manual tag", ["any", *tags]) if tags else "any"

    matching = errors[errors["error_pair"].isin(chosen) & (errors["confidence"] >= minimum)]
    if tag_choice != "any":
        matching = matching[matching["error_type"] == tag_choice]

    st.metric("Matching errors", f"{len(matching):,}", f"{len(matching) / len(errors):.0%} of all errors")
    if matching.empty:
        st.info("No errors match these filters.")
        return
    st.bar_chart(matching["error_pair"].value_counts())

    st.session_state.setdefault("page_seed", 0)
    page = matching.sample(min(PAGE_SIZE, len(matching)), random_state=st.session_state["page_seed"])
    for row in page.itertuples():
        tag = f"  |  tag: {row.error_type}" if row.error_type else ""
        st.markdown(f"**Label: {row.true_label}  |  Model: {row.predicted_label}**  |  confidence {row.confidence:.0%}{tag}")
        shown = row.text.replace("\n", " ")
        if len(shown) > MAX_SHOWN:
            shown = shown[:MAX_SHOWN] + "..."
        st.markdown(rtl_block(shown), unsafe_allow_html=True)
        st.divider()

    st.button("Show another sample", on_click=next_page)
    export = matching[["row_id", "text", "true_label", "predicted_label", "confidence", "error_type"]]
    st.download_button(
        "Download matching errors (CSV)",
        export.to_csv(index=False).encode("utf-8-sig"),
        file_name="matching_errors.csv",
        mime="text/csv",
    )


def main():
    """Build the Streamlit page."""
    st.set_page_config(page_title="Arabic Review Sentiment", page_icon="📚")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("Arabic Book-Review Sentiment")
    st.caption("Fine-tuned MARBERT on LABR: negative / neutral / positive")

    predictor = load_predictor()
    scores = load_test_scores()

    with st.sidebar:
        st.header("About")
        st.write(f"Test macro-F1: **{scores['marbert']:.3f}** (TF-IDF baseline: {scores['baseline']:.3f})")
        st.write(
            "Known limits: weak on the neutral class, misses sarcasm, and confidence is calibrated "
            "on average only. Many test labels disagree with their text."
        )

    analyze_tab, explorer_tab = st.tabs(["Analyze", "Error explorer"])
    with analyze_tab:
        render_analyze_tab(predictor)
    with explorer_tab:
        render_explorer_tab()


main()