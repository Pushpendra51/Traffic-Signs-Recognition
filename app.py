import re
import hashlib
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "src" / "my_model.h5"
SAMPLE_DIR = BASE_DIR / "sample_images"

CLASSES = {
    0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)", 3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)", 5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)", 7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)", 9: "No passing",
    10: "No passing vehicles over 3.5 tons", 11: "Right-of-way at intersection",
    12: "Priority road", 13: "Yield", 14: "Stop", 15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited", 17: "No entry",
    18: "General caution", 19: "Dangerous curve left",
    20: "Dangerous curve right", 21: "Double curve", 22: "Bumpy road",
    23: "Slippery road", 24: "Road narrows on the right", 25: "Road work",
    26: "Traffic signals", 27: "Pedestrians", 28: "Children crossing",
    29: "Bicycles crossing", 30: "Beware of ice/snow",
    31: "Wild animals crossing", 32: "End speed and passing limits",
    33: "Turn right ahead", 34: "Turn left ahead", 35: "Ahead only",
    36: "Go straight or right", 37: "Go straight or left",
    38: "Keep right", 39: "Keep left", 40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing vehicles over 3.5 tons",
}

def get_sample_signs():
    """Load the six user-selected images from sample_images, including nested folders."""
    featured_classes = [1, 13, 14, 17, 28, 38]
    valid_extensions = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}
    samples = []

    if not SAMPLE_DIR.is_dir():
        return samples

    # rglob supports the current nested folder arrangement in VS Code.
    image_paths = [
        p for p in SAMPLE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in valid_extensions
    ]

    for class_id in featured_classes:
        matching = []
        for image_path in image_paths:
            # Dataset filenames begin with the zero-padded class ID,
            # e.g. 00028_00000_00023.png.
            class_prefix = image_path.stem.split("_")[0]
            if class_prefix.isdigit() and int(class_prefix) == class_id:
                matching.append(image_path)

        if not matching:
            continue

        # Use the largest available copy for this class.
        best_image = None
        best_area = -1
        for image_path in matching:
            try:
                with Image.open(image_path) as image:
                    area = image.width * image.height
                    if area > best_area:
                        best_area = area
                        best_image = image_path
            except Exception:
                continue

        if best_image is not None:
            samples.append({
                "id": class_id,
                "name": CLASSES[class_id],
                "path": best_image,
            })

    return samples

@st.cache_resource
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return load_model(MODEL_PATH)

def choose_sample(class_id):
    st.session_state.selected_sample_id = class_id
    st.session_state.image_source = "gallery"
    st.session_state.prediction_result = None

def choose_upload():
    st.session_state.image_source = "upload"
    st.session_state.prediction_result = None

def predict_image(pil_image, image_name, image_hash):
    # Keep the original CNN preprocessing: RGB, resize to 30x30, batch dimension.
    model = get_model()
    processed = pil_image.convert("RGB").resize((30, 30))
    array = np.expand_dims(np.asarray(processed), axis=0)
    scores = model.predict(array, verbose=0)[0]
    class_id = int(np.argmax(scores))
    result = {
        "name": image_name,
        "image_hash": image_hash,
        "prediction": class_id,
        "class_name": CLASSES[class_id],
        "confidence": float(scores[class_id]) * 100,
        "scores": scores.tolist(),
    }
    st.session_state.prediction_result = result
    if not any(x["image_hash"] == image_hash for x in st.session_state.history):
        st.session_state.history.insert(0, result.copy())
        st.session_state.history = st.session_state.history[:20]
    return result

for key, default in {
    "history": [],
    "prediction_result": None,
    "selected_sample_id": None,
    "image_source": "upload",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

st.markdown("""
<style>
.stApp,[data-testid="stAppViewContainer"]{background:#000!important;color:#f5f5f5}
[data-testid="stHeader"]{background:#000}
.block-container{max-width:1220px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3,h4{color:#fff!important}
p,label{color:#d4d4d4}
.hero{background:linear-gradient(120deg,#1b1b1b,#292929);border:1px solid #383838;border-left:5px solid #f59e0b;border-radius:16px;padding:32px;margin-bottom:25px}
.hero-tag{color:#f59e0b;font-size:12px;font-weight:800;letter-spacing:2px}
.hero-title{color:#fff;font-size:38px;font-weight:800;margin:12px 0}
.hero-subtitle{color:#a3a3a3;font-size:15px}
.info-card{background:#1b1b1b;border:1px solid #383838;border-top:3px solid #f59e0b;border-radius:13px;padding:19px 10px;text-align:center}
.info-value{color:#f59e0b;font-size:25px;font-weight:800}
.info-label{color:#a3a3a3;font-size:11px;margin-top:4px}
.section-heading{color:#fff;font-size:21px;font-weight:750;margin:8px 0 12px}
.custom-message{background:#1b1b1b;border:1px solid #383838;border-left:4px solid #f59e0b;border-radius:10px;padding:15px;color:#d4d4d4;margin:10px 0;line-height:1.6}
[data-testid="stFileUploader"]{background:#151515;border:1px dashed #a16207;border-radius:13px;padding:14px}
div.stButton>button{background:#d97706;color:#fff;border:1px solid #f59e0b;border-radius:9px;font-weight:700}
div.stButton>button:hover{background:#b45309;color:#fff;border-color:#fbbf24}
.result-card{background:linear-gradient(135deg,#292015,#1b1b1b);border:1px solid #a16207;border-left:5px solid #f59e0b;border-radius:14px;padding:21px;margin:12px 0}
.result-label{color:#fbbf24;font-size:11px;font-weight:800;letter-spacing:1.4px}
.result-name{color:#fff;font-size:24px;font-weight:800;margin-top:8px}
.confidence-card,.history-card{background:#1b1b1b;border:1px solid #383838;border-radius:11px;padding:15px;margin:10px 0}
.confidence-number{color:#f59e0b;font-size:27px;font-weight:800}
.history-card{border-left:3px solid #f59e0b;padding:12px}
.history-title{color:#fff;font-weight:700}
.history-detail{color:#a3a3a3;font-size:11px;margin-top:5px}
div[data-testid="stProgress"] div[role="progressbar"]>div{background:#f59e0b!important}
hr{border-color:#333!important}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <div class="hero-tag">• COMPUTER VISION</div>
 <div class="hero-title">🚦 Traffic Sign Recognition</div>
 <div class="hero-subtitle">Intelligent traffic sign classification powered by a Convolutional Neural Network.</div>
</div>
""", unsafe_allow_html=True)

history = st.session_state.history
avg_conf = sum(x["confidence"] for x in history) / len(history) if history else 0
counts = {}
for item in history:
    counts[item["class_name"]] = counts.get(item["class_name"], 0) + 1
most_common = max(counts, key=counts.get) if counts else "—"
most_common = most_common if len(most_common) <= 19 else most_common[:17] + "…"

stats = st.columns(4)
for col, value, label in zip(
    stats,
    ["43", "CNN", str(len(history)), f"{avg_conf:.1f}%" if history else "—"],
    ["TRAFFIC SIGN CLASSES", "DEEP LEARNING MODEL", "SESSION PREDICTIONS", "AVG. CONFIDENCE"],
):
    with col:
        st.markdown(f'<div class="info-card"><div class="info-value">{value}</div><div class="info-label">{label}</div></div>', unsafe_allow_html=True)

# ---------------- VISUAL SAMPLE GALLERY ----------------
st.divider()
st.markdown('<div class="section-heading">🚦 Explore Sample Traffic Signs</div>', unsafe_allow_html=True)
st.caption("Six carefully selected examples from the training dataset. Select any sign to analyze it with your CNN model.")
samples = get_sample_signs()
if len(samples) != 6:
    st.warning(f"Found {len(samples)} of 6 featured samples. Check that one image for each featured class is inside sample_images.")

if samples:
    for start in range(0, len(samples), 3):
        columns = st.columns(3)
        for col, sample in zip(columns, samples[start:start + 3]):
            with col:
                with st.container(border=True):
                    st.image(str(sample["path"]), width=190)
                    st.markdown(f"**Class {sample['id']:02d}** · {sample['name']}")
                    selected = st.session_state.selected_sample_id == sample["id"]
                    st.button(
                        "✓ Selected" if selected else "Select sign",
                        key=f"gallery_{sample['id']}",
                        use_container_width=True,
                        on_click=choose_sample,
                        args=(sample["id"],),
                    )
else:
    st.markdown('<div class="custom-message">No featured training images found. Add the six selected image files inside sample_images.</div>', unsafe_allow_html=True)

# ---------------- INPUT / PREVIEW ----------------
st.divider()
st.markdown('<div class="section-heading">🖼️ Choose an Image to Analyze</div>', unsafe_allow_html=True)
left, right = st.columns([1, 1], gap="large")

with left:
    uploaded = st.file_uploader(
        "Or upload your own traffic sign image",
        type=["jpg", "jpeg", "png"],
        key="traffic_sign_upload",
        on_change=choose_upload,
    )
    active_image = active_name = active_hash = None

    if st.session_state.image_source == "gallery" and st.session_state.selected_sample_id is not None:
        sample = next((x for x in samples if x["id"] == st.session_state.selected_sample_id), None)
        if sample:
            active_image = Image.open(sample["path"]).convert("RGB")
            active_name = f"Gallery class {sample['id']} - {sample['name']}"
            active_hash = f"gallery-{sample['id']}"
            st.markdown("**Selected gallery sample**")
            st.image(active_image, caption=sample["name"], width=250)
    elif uploaded is not None:
        try:
            raw = uploaded.getvalue()
            active_image = Image.open(uploaded).convert("RGB")
            active_name = uploaded.name
            active_hash = hashlib.sha256(raw).hexdigest()
            st.markdown("**Uploaded image**")
            st.image(active_image, caption=uploaded.name, width=300)
            st.caption(f"Resolution: {active_image.width} × {active_image.height}")
        except Exception:
            st.error("Unable to open this image. Please choose another file.")
    else:
        st.markdown('<div class="custom-message">Select a gallery sample above or upload your own image.</div>', unsafe_allow_html=True)

with right:
    st.markdown("**Recognition controls**")
    if active_image is not None:
        st.markdown('<div class="custom-message">Image ready. Click below to run the CNN model.</div>', unsafe_allow_html=True)
        if st.button("🔍 Analyze Selected Sign", type="primary", use_container_width=True):
            try:
                with st.spinner("Analyzing traffic sign..."):
                    predict_image(active_image, active_name, active_hash)
                st.success("Prediction completed.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    else:
        st.markdown('<div class="custom-message">Your prediction will appear here after you select or upload an image.</div>', unsafe_allow_html=True)

# ---------------- RESULT ----------------
result = st.session_state.prediction_result
if result is not None and active_hash == result["image_hash"]:
    st.divider()
    st.markdown('<div class="section-heading">🧠 Recognition Result</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result-card"><div class="result-label">DETECTED TRAFFIC SIGN</div>'
        f'<div class="result-name">{result["class_name"]}</div>'
        f'<div style="color:#a3a3a3;margin-top:8px">Class ID: {result["prediction"]}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="confidence-card"><div style="color:#a3a3a3;font-size:12px">PREDICTION CONFIDENCE</div>'
        f'<div class="confidence-number">{result["confidence"]:.2f}%</div></div>',
        unsafe_allow_html=True,
    )
    st.progress(min(max(result["confidence"] / 100, 0), 1))
    st.markdown("### 🏆 Top 5 Predictions")
    scores = np.asarray(result["scores"], dtype=float)
    for idx in np.argsort(scores)[-5:][::-1]:
        score = float(scores[idx])
        label_col, value_col = st.columns([4, 1])
        with label_col:
            st.write(CLASSES[int(idx)])
        with value_col:
            st.markdown(f"<div style='text-align:right;color:#f59e0b;font-weight:700'>{score*100:.2f}%</div>", unsafe_allow_html=True)
        st.progress(min(max(score, 0), 1))

# ---------------- ANALYTICS / HISTORY ----------------
st.divider()
st.markdown('<div class="section-heading">📊 Session Analytics</div>', unsafe_allow_html=True)
a, b, c = st.columns(3)
a.metric("Total predictions", len(history))
b.metric("Average confidence", f"{avg_conf:.2f}%" if history else "—")
c.metric("Most detected sign", most_common)

st.markdown('<div class="section-heading">📋 Prediction History</div>', unsafe_allow_html=True)
hcol, clearcol = st.columns([4, 1])
with hcol:
    st.caption("Latest 20 unique images in this Streamlit session.")
with clearcol:
    if history and st.button("Clear history", use_container_width=True):
        st.session_state.history = []
        st.session_state.prediction_result = None
        st.rerun()

if st.session_state.history:
    for number, item in enumerate(st.session_state.history, 1):
        st.markdown(
            f'<div class="history-card"><div class="history-title">{number}. {item["class_name"]}</div>'
            f'<div class="history-detail">File: {item["name"]} &nbsp; | &nbsp; Confidence: {item["confidence"]:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
else:
    st.markdown('<div class="custom-message">No predictions yet. Analyze a gallery sample or upload an image to begin.</div>', unsafe_allow_html=True)

st.divider()
st.markdown("""
<div style="text-align:center;padding:18px 10px">
 <div style="color:#f59e0b;font-size:14px;font-weight:800;letter-spacing:1px">TRAFFIC SIGN RECOGNITION</div>
 <div style="color:#a3a3a3;font-size:12px;margin-top:7px">CNN-Based Traffic Sign Classification • 43 Classes</div>
 <div style="color:#737373;font-size:11px;margin-top:5px">Built with Python • TensorFlow • Streamlit</div>
</div>
""", unsafe_allow_html=True)
