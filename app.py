"""JobShield AI — NLP-centric fake job posting screening app.
Run: streamlit run app.py
Train: open notebook/Fake_Job_Detection.ipynb and run all cells.
"""

from __future__ import annotations
import hashlib, html, io, json, re, sqlite3, time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

# Must be the first Streamlit UI command in this script.
st.set_page_config(page_title="JobShield AI", page_icon="🛡️", layout="wide")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "fake_job_model.pkl"
HISTORY_PATH = ROOT / "model" / "jobshield_history.sqlite3"
MAX_BYTES = 15 * 1024 * 1024
APP_NAME = "JobShield AI"


# Keep this cleaning function aligned with the notebook's cleaning cell.
def clean_text(text: Any) -> str:
    text = html.unescape(str(text or ""))
    text = re.sub(r"<script\b[^>]*>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    # Preserve digits and URL/email-like evidence as tokens; normalize punctuation.
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " emailtoken ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def usable_text(text: str, minimum: int = 30) -> bool:
    return len(re.findall(r"[A-Za-z0-9]", str(text))) >= minimum


SIGNALS = [
    (
        "critical",
        "Upfront payment",
        r"\b(application|registration|processing|training|security|equipment)\s+(fee|charge|payment|deposit)\b|\bpay\s+(?:to|for)\s+(?:get|secure|receive)\s+(?:the\s+)?(?:job|offer|interview)\b",
    ),
    (
        "high",
        "Sensitive information request",
        r"\b(otp|one time password|bank account|card number|password|pin)\b",
    ),
    (
        "high",
        "Unrealistic earnings",
        r"\b(unlimited|guaranteed|earn.{0,25}(daily|weekly|monthly)|no experience.{0,20}(high|huge|massive).{0,15}(salary|income))\b",
    ),
    (
        "medium",
        "Urgency or pressure",
        r"\b(act now|urgent|limited vacancies|immediately|today only|hurry)\b",
    ),
    (
        "medium",
        "Unverified communication",
        r"\b(whatsapp|telegram|gmail\.com|yahoo\.com)\b",
    ),
    (
        "low",
        "Vague job details",
        r"\b(no interview|easy work|simple task|work from home)\b",
    ),
]


def analyze_signals(raw: str) -> list[dict]:
    found = []
    for severity, title, pattern in SIGNALS:
        matches = list(re.finditer(pattern, raw, re.I))
        if matches:
            phrases = []
            for m in matches[:3]:
                phrases.append(
                    raw[max(0, m.start() - 55) : min(len(raw), m.end() + 65)]
                    .replace("\n", " ")
                    .strip()
                )
            found.append(
                {
                    "severity": severity,
                    "title": title,
                    "description": f"{len(matches)} matching phrase(s)",
                    "matches": phrases,
                }
            )
    return found


def init_db():
    with sqlite3.connect(HISTORY_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS analyses(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL, source TEXT NOT NULL,
        prediction TEXT NOT NULL, probability REAL, text TEXT NOT NULL, result TEXT NOT NULL)""")


def save_history(source: str, text: str, result: dict):
    init_db()
    serialized = json.dumps(result, sort_keys=True)
    with sqlite3.connect(HISTORY_PATH) as con:
        # Streamlit reruns the script on interactions; avoid duplicating the same
        # completed analysis when its result card is rendered again.
        exists = con.execute(
            "SELECT 1 FROM analyses WHERE source=? AND text=? AND result=? LIMIT 1",
            (source, text, serialized),
        ).fetchone()
        if not exists:
            con.execute(
                "INSERT INTO analyses(created,source,prediction,probability,text,result) VALUES(?,?,?,?,?,?)",
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    source,
                    result["class_name"],
                    result["confidence"],
                    text,
                    serialized,
                ),
            )


def history_rows(limit=250):
    init_db()
    with sqlite3.connect(HISTORY_PATH) as con:
        return pd.read_sql_query(
            "SELECT id,created,source,prediction,probability FROM analyses ORDER BY id DESC LIMIT ?",
            con,
            params=(limit,),
        )


def get_history(id_):
    with sqlite3.connect(HISTORY_PATH) as con:
        row = con.execute(
            "SELECT source,text,result FROM analyses WHERE id=?", (int(id_),)
        ).fetchone()
    return row


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model missing: {MODEL_PATH}. Run the training notebook first."
        )
    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict) and "pipeline" in artifact:
        return artifact
    # Backward compatibility: original notebook saved a sklearn Pipeline.
    if hasattr(artifact, "predict"):
        return {
            "pipeline": artifact,
            "labels": {0: "Genuine", 1: "Fraudulent"},
            "artifact_format": "legacy pipeline",
        }
    raise ValueError(
        "Unsupported model artifact. Expected a dict containing 'pipeline' or a sklearn Pipeline."
    )


def predict(text: str, artifact: dict) -> dict:
    cleaned = clean_text(text)
    if not usable_text(cleaned, 8):
        raise ValueError("Please provide more readable job-description text.")
    pipe = artifact["pipeline"]
    pred = int(pipe.predict([cleaned])[0])
    labels = artifact.get("labels", {})
    class_name = labels.get(
        str(pred), labels.get(pred, "Fraudulent" if pred == 1 else "Genuine")
    )
    probability = None
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba([cleaned])[0]
        classes = list(pipe.classes_)
        probability = float(probs[classes.index(pred)]) * 100
    elif hasattr(pipe, "decision_function"):
        # Do not present SVM margins as probabilities.
        probability = None
    result = {
        "prediction": pred,
        "class_name": str(class_name),
        "is_fake": pred == 1,
        "confidence": probability,
        "words": len(text.split()),
        "characters": len(text),
        "signals": analyze_signals(text),
        "model_type": artifact.get("model_name", "Trained text classifier"),
    }
    return result


def extract_file(uploaded) -> tuple[str, str]:
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if len(data) > MAX_BYTES:
        raise ValueError("File exceeds 15 MB.")
    if name.endswith((".txt", ".md", ".csv", ".tsv", ".html", ".htm", ".json", ".xml")):
        return data.decode("utf-8", errors="replace"), "Text decoding"
    if name.endswith(".pdf"):
        import fitz

        doc = fitz.open(stream=data, filetype="pdf")
        return "\n".join(page.get_text() for page in doc), "PyMuPDF"
    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs), "python-docx"
    if name.endswith(".pptx"):
        from pptx import Presentation

        prs = Presentation(io.BytesIO(data))
        return "\n".join(
            shape.text
            for slide in prs.slides
            for shape in slide.shapes
            if hasattr(shape, "text")
        ), "python-pptx"
    if name.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
        from PIL import Image
        import pytesseract

        return pytesseract.image_to_string(
            Image.open(io.BytesIO(data))
        ), "Tesseract OCR (requires installed Tesseract)"
    raise ValueError(
        "Unsupported file type. Use TXT, CSV, HTML, JSON, XML, PDF, DOCX, PPTX or an image."
    )


def report_text(source: str, raw: str, result: dict) -> str:
    return (
        f"JOBSHIELD AI ANALYSIS\nSource: {source}\nPrediction: {result['class_name']}\n"
        f"Model probability for predicted class: {result['confidence'] if result['confidence'] is not None else 'Not available'}%\n"
        f"Words: {result['words']} | Characters: {result['characters']}\n\n"
        f"Language indicators (heuristic, not proof):\n"
        + (
            "\n".join(
                f"- {s['severity'].upper()}: {s['title']} — {s['description']}"
                for s in result["signals"]
            )
            or "- No configured phrase matched"
        )
        + "\n\nFULL SOURCE TEXT\n"
        + raw
        + "\n\nSafety note: screening aid only; verify employer independently."
    )


def render_result(result, source, raw):
    color = "#b42336" if result["is_fake"] else "#087f68"
    st.markdown(
        f'<div class="verdict" style="border-color:{color}"><h2 style="color:{color}">{html.escape(result["class_name"])}</h2><p>Predicted class · {result["model_type"]}</p></div>',
        unsafe_allow_html=True,
    )
    a, b, c = st.columns(3)
    a.metric(
        "Model probability",
        f"{result['confidence']:.1f}%" if result["confidence"] is not None else "N/A",
    )
    b.metric("Words", f"{result['words']:,}")
    c.metric("Characters", f"{result['characters']:,}")
    confidence_value = result.get("confidence")
    if confidence_value is not None:
        confidence_width = max(0.0, min(100.0, float(confidence_value)))
        st.markdown(
            '<div class="confidence-wrap">'
            '<div class="confidence-label"><span>Prediction confidence</span>'
            f"<strong>{confidence_width:.1f}%</strong></div>"
            '<div class="confidence-track"><div class="confidence-fill" '
            f'style="--confidence:{confidence_width:.1f}%"></div></div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "Probability is the model's estimated probability for the predicted class, not a guarantee."
    )
    st.subheader("Explainable language indicators")
    if result["signals"]:
        for signal in result["signals"]:
            st.warning(
                f"{signal['severity'].upper()} · {signal['title']} — {signal['description']}"
            )
            with st.expander("Matched context"):
                for phrase in signal["matches"]:
                    st.write("…" + phrase + "…")
    else:
        st.info(
            "No configured warning phrase matched. This does not prove the posting is safe."
        )
    with st.expander("Full source text", expanded=True):
        st.text_area(
            "Extracted / analyzed text",
            raw,
            height=260,
            disabled=True,
            key="full_" + hashlib.md5(source.encode()).hexdigest()[:8],
        )
    st.download_button(
        "Download complete report",
        report_text(source, raw, result),
        file_name="JobShield_report.txt",
        mime="text/plain",
    )
    st.markdown(
        "**Before applying:** verify the vacancy on the employer's official site; never pay recruitment fees or share OTP/password/banking credentials."
    )
    save_history(source, raw, result)


st.markdown(
    r"""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Outfit:wght@500;600;700;800&display=swap');

:root {
  color-scheme: dark;
  --bg: #0b1220;
  --surface: #111c2e;
  --surface-2: #17243a;
  --ink: #f2f6ff;
  --muted: #b5c2d6;
  --line: #30425d;
  --accent: #38bdf8;
  --accent-2: #6366f1;
  --good: #34d399;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--bg) !important;
  color: var(--ink) !important;
  font-family: "DM Sans", "Segoe UI", sans-serif !important;
}
h1,h2,h3,h4,h5,h6 {
  color: var(--ink) !important;
  font-family: "Outfit", "Segoe UI", sans-serif !important;
  letter-spacing: -0.025em;
}
p, li, label, [data-testid="stMarkdownContainer"] {
  color: var(--ink);
}
[data-testid="stCaptionContainer"] p, .stCaption {
  color: var(--muted) !important;
}
.block-container {
  max-width: 1280px;
  padding: 1.5rem 1.45rem 6rem;
}
[data-testid="stSidebar"] {
  background: #0e192b !important;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * {
  color: #e8f0ff !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { right: 1rem; }

/* Strong contrast for all input surfaces, including Baseweb dropdowns. */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
  background: #101b2c !important;
  color: #f5f8ff !important;
  -webkit-text-fill-color: #f5f8ff !important;
  border: 1px solid #405574 !important;
  border-radius: 10px !important;
  font-size: 1rem !important;
}
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stTextInput"] input::placeholder {
  color: #a9bad2 !important;
  opacity: 1 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
  background: #101b2c !important;
  border: 1px solid #405574 !important;
  border-radius: 10px !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"] * {
  color: #f5f8ff !important;
  -webkit-text-fill-color: #f5f8ff !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
  background: #142238 !important;
  border: 1px solid #405574 !important;
}
[role="option"], [data-baseweb="option"] {
  background: #142238 !important;
  color: #f5f8ff !important;
}
[role="option"]:hover, [data-baseweb="option"]:hover {
  background: #243a58 !important;
}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {
  color: var(--ink) !important;
}
[data-testid="stFileUploader"] section {
  background: #111c2e !important;
  border: 1px dashed #526987 !important;
  border-radius: 12px !important;
}
/* Dashboard metric cards */
[data-testid="stMetric"] {
    position: relative;
    overflow: hidden;

    background: linear-gradient(
        145deg,
        #14243a,
        #101b2c
    ) !important;

    border: 1px solid #304967 !important;
    border-radius: 16px !important;

    padding: 22px 20px !important;
    min-height: 145px;

    transition:
        transform 0.3s ease,
        border-color 0.3s ease,
        box-shadow 0.3s ease;

    animation: metricEnter 0.7s ease both;
}

/* Stagger the three cards */
[data-testid="stHorizontalBlock"] [data-testid="stMetric"]:nth-child(1) {
    animation-delay: 0.08s;
}

[data-testid="stHorizontalBlock"] [data-testid="stMetric"]:nth-child(2) {
    animation-delay: 0.20s;
}

[data-testid="stHorizontalBlock"] [data-testid="stMetric"]:nth-child(3) {
    animation-delay: 0.32s;
}

/* Hover effect */
[data-testid="stMetric"]:hover {
    transform: translateY(-6px);
    border-color: #38bdf8 !important;
    box-shadow: 0 12px 28px rgba(14, 165, 233, 0.15);
}

/* Card labels */
[data-testid="stMetricLabel"] {
    font-family: "DM Sans", "Segoe UI", sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    color: #a9c4e3 !important;
    letter-spacing: 0.4px;
}

[data-testid="stMetricLabel"] * {
    color: #a9c4e3 !important;
}

/* Card values — prevent truncation */
[data-testid="stMetricValue"] {
    font-family: "Outfit", "Segoe UI", sans-serif !important;
    font-size: clamp(1.25rem, 2vw, 1.65rem) !important;
    font-weight: 600 !important;
    line-height: 1.35 !important;

    white-space: normal !important;
    overflow-wrap: anywhere !important;
    word-break: normal !important;
}

[data-testid="stMetricValue"] * {
    color: #f1f7ff !important;
    white-space: normal !important;
    overflow-wrap: anywhere !important;
}

/* Entrance animation */
@keyframes metricEnter {
    from {
        opacity: 0;
        transform: translateY(22px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Respect reduced motion */
@media (prefers-reduced-motion: reduce) {
    [data-testid="stMetric"] {
        animation: none !important;
        transition: none !important;
    }

    [data-testid="stMetric"]:hover {
        transform: none !important;
    }
}
[data-testid="stFileUploader"] * { color: #eaf2ff !important; }


.stButton button, .stDownloadButton button {
  min-height: 43px;
  border-radius: 10px !important;
  border: 1px solid #425776 !important;
  background: #17243a !important;
  color: #f5f8ff !important;
  font-weight: 700 !important;
  transition: transform .18s ease, background .18s ease, border-color .18s ease;
}
.stButton button *, .stDownloadButton button * {
  color: #f5f8ff !important;
  -webkit-text-fill-color: #f5f8ff !important;
}
.stButton button[kind="primary"] {
  background: linear-gradient(110deg, #2563eb, #0891b2) !important;
  border-color: #38bdf8 !important;
}
.stButton button:hover, .stDownloadButton button:hover {
  transform: translateY(-2px);
  border-color: var(--accent) !important;
  background: #203654 !important;
}
.stButton button[kind="primary"]:hover {
  background: linear-gradient(110deg, #1d4ed8, #0e7490) !important;
}
.hero {
  position: relative;
  overflow: hidden;
  background: linear-gradient(125deg, #172b49 0%, #153b57 55%, #164e63 100%);
  border: 1px solid #315574;
  border-radius: 20px;
  padding: clamp(22px, 4vw, 38px);
  margin: 0 0 22px;
  animation: enter .55s ease-out both;
}
.hero:after {
  content: "";
  position: absolute;
  width: 230px; height: 230px;
  right: -80px; top: -110px;
  border: 1px solid rgba(125,211,252,.25);
  border-radius: 50%;
  box-shadow: 0 0 0 28px rgba(125,211,252,.04), 0 0 0 58px rgba(125,211,252,.03);
  pointer-events: none;
}
.hero h1 { color: #ffffff !important; font-size: clamp(2rem,4vw,3.2rem) !important; }
.hero p { color: #d7eaff !important; max-width: 740px; line-height: 1.75; }
.hero .eyebrow { color: #7dd3fc !important; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; font-size: .78rem; }
.section-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 15px;
  padding: 18px;
  animation: enter .42s ease-out both;
}
.verdict {
  background: #111c2e;
  border: 2px solid;
  border-radius: 14px;
  padding: 15px 20px;
  margin: 14px 0;
  animation: enter .35s ease-out both;
}
.verdict p { color: var(--muted) !important; }
[data-testid="stProgressBar"] > div > div { background: var(--accent) !important; }
hr { border-color: var(--line) !important; }
.app-footer {
  position: relative;
  display: block;
  width: 100%;
  box-sizing: border-box;

  margin-top: 35px;
  padding: 15px 20px;

  text-align: center;
  background: #080e19;

  border: 1px solid #30425d;
  border-radius: 10px;

  color: #b8c8df !important;
  font-size: 14px;
  line-height: 1.6;
  letter-spacing: 0.3px;
}

.app-footer * {
  color: #b8c8df !important;
}
@keyframes enter {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Visible motion: animated hero glow, staggered section entrance, verdict reveal,
   live confidence-bar fill, and responsive interactive hover states. */
.hero:before {
  content: "";
  position: absolute;
  inset: -60% -30%;
  background: linear-gradient(115deg, transparent 38%, rgba(125,211,252,.10) 48%, transparent 58%);
  transform: translateX(-65%) rotate(8deg);
  animation: heroSweep 7s ease-in-out infinite;
  pointer-events: none;
}
.hero:after {
  animation: orbitPulse 4.2s ease-in-out infinite;
}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {
  animation: sectionReveal .48s cubic-bezier(.2,.7,.2,1) both;
}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(2) { animation-delay: .04s; }
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(3) { animation-delay: .08s; }
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(4) { animation-delay: .12s; }
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(5) { animation-delay: .16s; }
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(6) { animation-delay: .20s; }
.verdict {
  animation: verdictReveal .65s cubic-bezier(.16,1,.3,1) both;
  box-shadow: 0 8px 28px rgba(0,0,0,.16);
}
.verdict h2 { animation: verdictText .5s .12s ease-out both; }
.confidence-wrap {
  background: #101b2c;
  border: 1px solid #30425d;
  border-radius: 12px;
  padding: 13px 15px;
  margin: 4px 0 14px;
  animation: sectionReveal .55s ease-out both;
}
.confidence-label {
  display: flex; align-items: center; justify-content: space-between;
  color: #dceaff; font-size: .9rem; margin-bottom: 9px;
}
.confidence-label strong { color: #7dd3fc; font-size: 1.05rem; }
.confidence-track {
  height: 9px; border-radius: 99px; overflow: hidden;
  background: #253750;
}
.confidence-fill {
  height: 100%; width: 0;
  border-radius: 99px;
  background: linear-gradient(90deg, #2563eb, #06b6d4, #34d399);
  box-shadow: 0 0 12px rgba(56,189,248,.32);
  animation: confidenceFill 1.15s .15s cubic-bezier(.2,.7,.2,1) forwards;
}
.stButton button[kind="primary"] {
  position: relative; overflow: hidden;
}
.stButton button[kind="primary"]:after {
  content: ""; position: absolute; top: -40%; bottom: -40%; left: -80%;
  width: 45%; transform: skewX(-22deg);
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.18), transparent);
  animation: buttonShine 5.5s ease-in-out infinite;
  pointer-events: none;
}
.stButton button:active, .stDownloadButton button:active {
  transform: scale(.98) !important;
}
@keyframes heroSweep {
  0%, 15% { transform: translateX(-75%) rotate(8deg); opacity: 0; }
  35% { opacity: 1; }
  65%, 100% { transform: translateX(75%) rotate(8deg); opacity: 0; }
}
@keyframes orbitPulse {
  0%, 100% { transform: scale(.94); opacity: .55; }
  50% { transform: scale(1.06); opacity: 1; }
}
@keyframes sectionReveal {
  from { opacity: 0; transform: translateY(15px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes verdictReveal {
  from { opacity: 0; transform: translateY(18px) scale(.985); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes verdictText {
  from { opacity: 0; transform: translateX(-8px); }
  to { opacity: 1; transform: translateX(0); }
}
@keyframes confidenceFill {
  from { width: 0; }
  to { width: var(--confidence); }
}
@keyframes buttonShine {
  0%, 65% { left: -80%; }
  90%, 100% { left: 140%; }
}

@media (max-width: 760px) {
  .block-container { padding: 1rem .8rem 6rem; }
  .hero { border-radius: 14px; padding: 22px 18px; }
  .app-footer { font-size: .72rem; padding: 9px 8px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: .01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: .01ms !important;
    scroll-behavior: auto !important;
  }
}
</style>""",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero" style="padding:14px 20px;border-radius:12px;margin-bottom:18px">'
    '<span class="eyebrow">JOBSHIELD / RECRUITMENT SAFETY</span>'
    '<p style="margin:5px 0 0;font-size:.95rem">A practical NLP screening workspace for reviewing job offers.</p>'
    "</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🛡️ JobShield AI")
    st.caption("NLP · Machine Learning · Recruitment safety")
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Text Analysis",
            "Document Analysis",
            "Batch Analysis",
            "History",
            "Reports",
            "Project Information",
        ],
    )
    st.divider()
    st.caption("Model is a screening aid. Always independently verify job offers.")

if page == "Dashboard":
    st.markdown(
        '<div class="hero"><h1>JobShield AI</h1><p>Understand job-posting language, screen suspicious patterns, and review a model-supported result before applying.</p></div>',
        unsafe_allow_html=True,
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Core NLP", "Word + character TF-IDF")
    m2.metric("Classifier", "Notebook-trained pipeline")
    m3.metric("Privacy", "Local inference")
    st.subheader("Your workspace")
    st.write(
        "Use **Text Analysis** for pasted content, **Document Analysis** for supported files, **Batch Analysis** for CSV/XLSX, and **History / Reports** to revisit prior screening."
    )
    st.info(
        f"Model path: `{MODEL_PATH.relative_to(ROOT)}`. Train the notebook if the model is not present."
    )
elif page == "Text Analysis":
    st.title("Text Analysis")
    st.caption(
        "Paste the complete vacancy text. The model and phrase checks run locally."
    )
    samples = {
        "Select sample": "",
        "Ordinary vacancy": "We are hiring a junior Python developer. Responsibilities include developing and testing APIs. Apply through the official careers website.",
        "Suspicious sample": "Earn guaranteed huge income daily from home! Pay a processing fee to receive your offer letter. Send your OTP immediately. Limited vacancies, act now!",
    }
    sample = st.selectbox("Load example", list(samples))
    if st.button("Load sample"):
        st.session_state["posting_text"] = samples[sample]
        st.session_state.pop("text_result", None)
    raw = st.text_area("Paste full job description", key="posting_text", height=280)
    st.caption(f"{len(raw.split())} words · {len(raw)} characters")
    if st.button("Analyze posting", type="primary"):
        try:
            artifact = load_model()
            result = predict(raw, artifact)
            st.session_state["text_result"] = (raw, result)
        except Exception as e:
            st.error(str(e))
    if st.session_state.get("text_result"):
        raw0, result0 = st.session_state["text_result"]
        if raw0 == raw:
            render_result(result0, "Pasted job description", raw0)
        else:
            st.info("Your text has changed. Analyze it again to refresh the result.")
elif page == "Document Analysis":
    st.title("Document Analysis")
    st.caption(
        "Upload a job posting and inspect the extracted text before trusting the prediction."
    )
    files = st.file_uploader(
        "Upload job-description documents",
        type=[
            "txt",
            "md",
            "csv",
            "tsv",
            "html",
            "htm",
            "json",
            "xml",
            "pdf",
            "docx",
            "pptx",
            "png",
            "jpg",
            "jpeg",
            "tif",
            "tiff",
            "bmp",
        ],
        accept_multiple_files=True,
    )
    if files:
        try:
            artifact = load_model()
        except Exception as e:
            st.error(str(e))
            artifact = None
        if artifact:
            for f in files:
                with st.expander(f.name, expanded=True):
                    try:
                        raw, method = extract_file(f)
                        st.caption(f"{method} · {len(raw):,} characters")
                        result = predict(raw, artifact)
                        render_result(result, f.name, raw)
                    except Exception as e:
                        st.error(f"{f.name}: {e}")
elif page == "Batch Analysis":
    st.title("Batch Analysis")
    st.caption("Screen multiple postings from a CSV or Excel file in one pass.")
    file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    if file:
        try:
            df = (
                pd.read_csv(
                    file, dtype=str, keep_default_na=False, encoding_errors="replace"
                )
                if file.name.lower().endswith(".csv")
                else pd.read_excel(file, dtype=str).fillna("")
            )
            if df.empty:
                st.warning("File has no data rows.")
            else:
                cols = [
                    c for c in df.columns if df[c].astype(str).str.strip().ne("").any()
                ]
                if not cols:
                    st.warning("No non-empty text columns were found in this file.")
                    st.stop()
                preferred = next(
                    (
                        i
                        for i, c in enumerate(cols)
                        if str(c).lower().strip()
                        in {
                            "description",
                            "job_description",
                            "job description",
                            "text",
                            "content",
                        }
                    ),
                    0,
                )
                col = st.selectbox("Text column", cols, index=preferred)
                st.dataframe(df.head(8), use_container_width=True)
                if st.button("Analyze all rows", type="primary"):
                    artifact = load_model()
                    out = df.copy()
                    preds = []
                    probs = []
                    risks = []
                    bar = st.progress(0)
                    for i, text in enumerate(df[col].astype(str), 1):
                        try:
                            r = predict(text, artifact)
                            preds.append(r["class_name"])
                            probs.append(r["confidence"])
                            risks.append(
                                "; ".join(x["title"] for x in r["signals"])
                                or "None matched"
                            )
                        except ValueError:
                            preds.append("Insufficient text")
                            probs.append(None)
                            risks.append("No readable text")
                        bar.progress(i / len(df))
                    out["JobShield_Prediction"] = preds
                    out["Model_Probability_%"] = probs
                    out["Language_Indicators"] = risks
                    st.session_state["batch_out"] = out
        except Exception as e:
            st.error(f"Unable to process batch file: {e}")
    if st.session_state.get("batch_out") is not None:
        st.dataframe(st.session_state["batch_out"], use_container_width=True)
        st.download_button(
            "Download result CSV",
            st.session_state["batch_out"].to_csv(index=False).encode("utf-8-sig"),
            "JobShield_batch.csv",
            "text/csv",
        )
elif page == "History":
    st.title("Analysis History")
    st.caption("Previous results are stored locally in your project folder.")
    try:
        rows = history_rows()
        st.dataframe(rows, use_container_width=True)
        if not rows.empty:
            chosen = st.selectbox("Open record", rows["id"].tolist())
            record = get_history(chosen)
            if record:
                src, raw, result_json = record
                result = json.loads(result_json)
                st.write(f"**{src}** · {result['class_name']}")
                st.download_button(
                    "Download saved report",
                    report_text(src, raw, result),
                    f"JobShield_history_{chosen}.txt",
                )
        confirm_clear = st.checkbox(
            "I understand this permanently clears local analysis history."
        )
        if st.button(
            "Clear local history", type="secondary", disabled=not confirm_clear
        ):
            with sqlite3.connect(HISTORY_PATH) as con:
                con.execute("DELETE FROM analyses")
            st.success("Local history cleared.")
            st.rerun()
    except Exception as e:
        st.error(str(e))
elif page == "Reports":
    st.title("Reports")
    st.caption("Export saved screenings for your project documentation.")
    st.write(
        "Create an export of saved analysis reports, including each original source text."
    )
    try:
        init_db()
        with sqlite3.connect(HISTORY_PATH) as con:
            saved = con.execute(
                "SELECT id,source,text,result FROM analyses ORDER BY id DESC LIMIT 250"
            ).fetchall()
        if not saved:
            st.info("No saved analyses yet. Analyze a posting first.")
        else:
            st.metric("Saved reports available", len(saved))
            combined = (
                "\n\n"
                + "-" * 76
                + "\n\n".join(
                    report_text(source, raw, json.loads(result))
                    for _, source, raw, result in saved
                )
            )
            st.download_button(
                "Download combined reports (TXT)",
                combined,
                file_name="JobShield_saved_reports.txt",
                mime="text/plain",
            )
            st.caption("Exports the most recent 250 locally saved analysis records.")
    except Exception as e:
        st.error(f"Could not prepare reports: {e}")
else:
    st.title("Project Information")
    st.markdown("### NLP-first workflow")
    st.code(
        "Raw job text → HTML/entity cleanup → normalization → TF-IDF word + character n-grams → ML classifier → explainable recruitment-language indicators → report"
    )
    st.write(
        "NLP feature extraction and the classifier are fitted together in the training notebook. The saved pipeline must be used for inference so vectorizer vocabulary and model parameters remain consistent."
    )
    st.markdown("### Interpretation")
    st.warning(
        "A model label or phrase indicator is not proof of fraud or legitimacy. False positives and false negatives are possible. Verify employers through official channels."
    )
    st.markdown("### Supported documents")
    st.write(
        "TXT, Markdown, CSV/TSV, HTML, JSON, XML, PDF, DOCX, PPTX and common images with Tesseract OCR installed."
    )
st.markdown(
    '<div class="app-footer">JOBSHIELD AI&nbsp; · &nbsp;NLP + Machine Learning&nbsp; · &nbsp;Screen carefully. Verify every opportunity independently.</div>',
    unsafe_allow_html=True,
)
