import os, sys, io, datetime
import cv2, numpy as np, streamlit as st
sys.path.insert(0, "src")
from pipeline import analyze
import pipeline
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle

st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
html, body, [class*="css"] {font-family:'Plus Jakarta Sans',sans-serif;}
.block-container {padding-top:2rem; max-width:1100px;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0f172a,#1e293b);}
[data-testid="stSidebar"] * {color:#e2e8f0 !important;}
.hero {background:linear-gradient(135deg,#0f172a 0%,#1d4ed8 60%,#f59e0b 130%); padding:2.2rem 2.4rem; border-radius:20px; color:white; margin-bottom:1.5rem;}
.hero h1 {margin:0; font-size:2.4rem; font-weight:800; color:white;}
.hero p {margin:.4rem 0 0; opacity:.9; font-size:1.05rem; color:white;}
.card {background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:1.1rem 1.2rem; box-shadow:0 2px 10px rgba(15,23,42,.06); height:100%;}
.card h4 {margin:0 0 .3rem; color:#0f172a;}
.card p, .card b {margin:0; color:#475569; font-size:.92rem;}
[data-testid="stMetric"] {background:#f8fafc; border:1px solid #e2e8f0; border-radius:14px; padding:.8rem 1rem;}
.stButton>button, .stDownloadButton>button {background:#1d4ed8; color:#fff; border:0; border-radius:12px; padding:.6rem 1.4rem; font-weight:600;}
.stButton>button:hover, .stDownloadButton>button:hover {background:#f59e0b; color:#0f172a;}
.pill {display:inline-block; padding:.2rem .7rem; border-radius:999px; font-size:.8rem; font-weight:600; background:#dbeafe; color:#1e3a8a; margin-right:.4rem;}
</style>
""", unsafe_allow_html=True)
if "history" not in st.session_state: st.session_state.history = []
if "last" not in st.session_state: st.session_state.last = None

def decode(b): return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)

def rl_img(bgr, w_cm=8):
    ok, b = cv2.imencode(".jpg", bgr); h, w = bgr.shape[:2]
    return Image(io.BytesIO(b.tobytes()), w_cm * cm, w_cm * cm * h / w)

def make_pdf(orig, res, name, when):
    buf = io.BytesIO(); s = getSampleStyleSheet(); q = res["quality"]
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    el = [Paragraph("RoadGuard AI - Road Damage Report", s["Title"]),
          Paragraph(f"Date and time: {when:%Y-%m-%d %H:%M:%S}<br/>Image: {name}", s["Normal"]), Spacer(1, 8),
          Paragraph(f"<b>Quality status:</b> {q['message']}<br/>Blur {q['blur']:.1f}, brightness {q['brightness']:.1f}, contrast {q['contrast']:.1f}", s["Normal"]), Spacer(1, 8),
          Paragraph(f"<b>Result summary:</b> {res['status']}", s["Normal"]), Spacer(1, 8)]
    el.append(Table([[rl_img(orig), rl_img(res["annotated"])], ["Original image", "Annotated image"]]))
    el.append(Spacer(1, 10))
    if res["detections"]:
        rows = [["Damage class", "Confidence", "Calibrated", "Status"]] + [[d["class"], d["confidence"], d["calibrated"], d["status"]] for d in res["detections"]]
        t = Table(rows); t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
        el.append(t)
    el += [Spacer(1, 10), Paragraph("Note: Prototype to support road inspection. It does not replace physical inspection by engineers. Detections marked 'Review recommended' need manual verification.", s["Italic"])]
    doc.build(el); return buf.getvalue()

def run(data, name):
    img = decode(data)
    if img is None:
        st.error("Invalid image file. Please upload a valid road photo."); return
    with st.spinner("Analysing..."):
        res = analyze(img); when = datetime.datetime.now()
        pdf = make_pdf(img, res, name, when)
    os.makedirs("reports", exist_ok=True)
    fn = f"report_{when:%Y%m%d_%H%M%S}.pdf"
    open(os.path.join("reports", fn), "wb").write(pdf)
    rec = {"time": when.strftime("%Y-%m-%d %H:%M:%S"), "name": name, "status": res["status"], "detections": len(res["detections"]), "res": res, "pdf": pdf, "fn": fn}
    st.session_state.last = rec; st.session_state.history.append(rec)

def show_result(L, key):
    res = L["res"]; q = res["quality"]
    st.subheader("Quality Assessment")
    (st.success if q["ok"] else st.error)(q["message"])
    a, b, c = st.columns(3); a.metric("Blur score", f"{q['blur']:.1f}"); b.metric("Brightness", f"{q['brightness']:.1f}"); c.metric("Contrast", f"{q['contrast']:.1f}")
    st.subheader("Detection Results")
    if q["ok"]:
        st.image(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB), caption="Green = confident, Orange = review recommended", width=520)
        st.info(res["status"])
        if res["detections"]:
            st.dataframe([{k: v for k, v in d.items() if k != "box"} for d in res["detections"]])
    else:
        st.warning(res["status"])
    st.download_button("Download PDF report", L["pdf"], file_name=L["fn"], mime="application/pdf", key="dl_" + key)

page = st.sidebar.radio("RoadGuard AI", ["Home", "Image Upload", "Camera", "History"])
pipeline.UC["min_conf"] = st.sidebar.slider("Detection threshold", 0.05, 0.60, 0.15, 0.05)
st.sidebar.caption("Lower value shows more (weaker) detections.")
st.markdown('<div class="hero"><h1>🛣️ RoadGuard AI</h1><p>Quality-aware YOLOv8 road damage detection with uncertainty flags and PDF reports</p></div>', unsafe_allow_html=True)

if page == "Home":
    st.markdown('<span class="pill">YOLOv8n</span><span class="pill">Quality check</span><span class="pill">Uncertainty</span><span class="pill">PDF report</span>', unsafe_allow_html=True)
    st.write("")
    items = [("D00", "Longitudinal crack", "Cracks running along the road"), ("D10", "Transverse crack", "Cracks across the road"), ("D20", "Alligator crack", "Network of fatigue cracks"), ("D40", "Pothole", "Bowl-shaped surface holes")]
    for col, (a, b, d) in zip(st.columns(4), items):
        col.markdown(f'<div class="card"><h4>{a}</h4><b>{b}</b><p>{d}</p></div>', unsafe_allow_html=True)
    st.write("")
    steps = [("1. Quality check", "Blur, brightness, contrast and resolution are checked first."), ("2. Detection", "YOLOv8 finds cracks and potholes and draws boxes."), ("3. Report", "Uncertain detections are flagged and a PDF is generated.")]
    for col, (a, d) in zip(st.columns(3), steps):
        col.markdown(f'<div class="card"><h4>{a}</h4><p>{d}</p></div>', unsafe_allow_html=True)
    st.write("")
    st.caption("Prototype to support road inspection. It does not replace physical inspection by engineers.")
elif page in ("Image Upload", "Camera"):
    if page == "Image Upload":
        f = st.file_uploader("Upload road image", type=["jpg", "jpeg", "png"])
        data, name = (f.getvalue(), f.name) if f else (None, None)
    else:
        f = st.camera_input("Capture road photo")
        data, name = (f.getvalue(), "camera_photo.jpg") if f else (None, None)
    if data:
        img = decode(data)
        if img is not None: st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Preview", width=400)
        if st.button("Analyse", key="go_" + page): run(data, name)
    if st.session_state.last: show_result(st.session_state.last, page)
else:
    if not st.session_state.history: st.info("No analyses yet in this session.")
    for i, h in enumerate(reversed(st.session_state.history)):
        st.write(f"**{h['time']}** | {h['name']} | {h['status']} | detections: {h['detections']}")
        st.download_button("PDF", h["pdf"], file_name=h["fn"], mime="application/pdf", key=f"h{i}")