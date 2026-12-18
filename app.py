import base64
import io
import time
import urllib.request
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

# استيراد دالة التقطيع من ملف segmentation.py
from segmentation import segment_digits

# مكتبة القص (اختيارية): pip install streamlit-cropper
# لو مش متسطّبة، التطبيق بيستخدم سلايدرز للقص بدلها.
try:
    from streamlit_cropper import st_cropper
except ImportError:
    st_cropper = None

# ----------------------------------
# 1. Page Configuration
# ----------------------------------
st.set_page_config(
    page_title="RaqamVision | رقم فيجن",
    page_icon="🔢",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "logo.png"
CNN_WEIGHTS = BASE_DIR / "finetuned_cnn.pth"
RESNET_WEIGHTS = BASE_DIR / "finetuned_resnet18.pth"
RESNET_RELEASE_URL = "https://github.com/mrwts4429-coder/RaqamVision/releases/download/v1.0-weights/finetuned_resnet18.pth"

ARABIC_DIGITS = ["٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------
# 2. Load Models & Transforms (Cached)
# ----------------------------------
cnn_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

resnet_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@st.cache_resource
def load_cnn_model():
    if not CNN_WEIGHTS.is_file():
        return None
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        nn.Linear(128, 10),
    ).to(DEVICE)
    model.load_state_dict(torch.load(CNN_WEIGHTS, map_location=DEVICE))
    model.eval()
    return model

@st.cache_resource
def load_resnet_model():
    if not RESNET_WEIGHTS.is_file() or RESNET_WEIGHTS.stat().st_size == 0:
        tmp_path = RESNET_WEIGHTS.with_suffix(".pth.part")
        req = urllib.request.Request(
            RESNET_RELEASE_URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as f:
                f.write(resp.read())
            tmp_path.replace(RESNET_WEIGHTS)
        except Exception as e:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(f"تعذّر تحميل ملف ResNet18: {e}")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location=DEVICE))
    model.eval()
    return model

@torch.no_grad()
def predict_digits(crops, model, transform, dot_flags=None):
    """
    dot_flags: لكل رقم True لو الصندوق كان نقطة صغيرة (الصفر العربي).
    نقطة صغيرة = ٠، ورقم بحجم كامل مش ٠ (بنمنع كلاس 0 عنه).
    """
    start = time.time()
    preds, confs = [], []
    for i, crop in enumerate(crops):
        pil_img = Image.fromarray(crop.astype(np.uint8)).convert("L")
        tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
        probs = torch.softmax(model(tensor), dim=1)[0]
        if dot_flags is not None and i < len(dot_flags):
            if dot_flags[i]:
                pred = 0
            else:
                masked = probs.clone()
                masked[0] = 0
                pred = int(masked.argmax().item())
        else:
            pred = int(probs.argmax().item())
        preds.append(pred)
        confs.append(float(probs[pred].item()) * 100)
    elapsed_ms = (time.time() - start) * 1000
    return preds, confs, elapsed_ms


def compute_cropped_pil(pil_img, key_suffix=""):
    """يرجع نسخة مقصوصة من الصورة (باستخدام st_cropper أو سلايدرز متجاورة)."""
    if st_cropper is not None:
        try:
            preview = pil_img.copy()
            preview.thumbnail((480, 340))
            ratio_w = pil_img.width / preview.width
            ratio_h = pil_img.height / preview.height
            box = st_cropper(
                preview, realtime_update=True, box_color="#6D28D9", aspect_ratio=None,
                default_coords=(0, preview.width, 0, preview.height),
                return_type="box", key=f"digits_cropper_{key_suffix}"
            )
            left = max(0, int(box["left"] * ratio_w))
            top = max(0, int(box["top"] * ratio_h))
            right = min(pil_img.width, int((box["left"] + box["width"]) * ratio_w))
            bottom = min(pil_img.height, int((box["top"] + box["height"]) * ratio_h))
            if right - left >= 4 and bottom - top >= 4:
                return pil_img.crop((left, top, right, bottom)).convert("RGB"), True
        except Exception:
            pass

    c1, c2 = st.columns(2)
    with c1:
        x0, x1 = st.slider("Left ↔ Right (%)", 0, 100, (0, 100), key="crop_x")
    with c2:
        y0, y1 = st.slider("Top ↕ Bottom (%)", 0, 100, (0, 100), key="crop_y")
    w, h = pil_img.size
    box = (
        int(w * x0 / 100),
        int(h * y0 / 100),
        max(int(w * x1 / 100), int(w * x0 / 100) + 2),
        max(int(h * y1 / 100), int(h * y0 / 100) + 2),
    )
    return pil_img.crop(box), False


# ----------------------------------
# 3. Custom CSS (Widescreen Side-by-Side SaaS Theme)
# ----------------------------------
st.markdown("""
<style>
    #MainMenu, header, footer, [data-testid="stToolbar"] { visibility: hidden; }

    .stApp {
        background-color: #F4F7FB;
        background-image:
            radial-gradient(at 0% 0%, rgba(14, 165, 233, 0.16) 0px, transparent 45%),
            radial-gradient(at 100% 0%, rgba(124, 58, 237, 0.16) 0px, transparent 45%),
            radial-gradient(at 50% 100%, rgba(56, 189, 248, 0.10) 0px, transparent 50%);
        color: #1E293B;
    }

    .block-container {
        padding: 1.1rem 2.2rem 1.8rem 2.2rem;
        max-width: min(1680px, 97vw);
    }

    div[data-testid="stHorizontalBlock"]:has(.brand-title) {
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-top: 4px solid #6D28D9;
        border-radius: 18px;
        padding: 14px 24px;
        box-shadow: 0 8px 26px rgba(30, 27, 75, 0.06);
        margin-bottom: 0.9rem;
    }

    .brand-title {
        font-size: 1.95rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1E1B4B 0%, #6D28D9 55%, #0284C7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.15;
    }

    .brand-subtitle {
        color: #475569;
        font-size: 13.5px;
        margin-top: 3px;
        font-weight: 500;
    }

    .badge-row { margin-top: 8px; display: flex; gap: 8px; flex-wrap: wrap; }
    .tech-badge {
        background: linear-gradient(135deg, rgba(109, 40, 217, 0.1), rgba(2, 132, 199, 0.1));
        color: #4F46E5;
        border: 1px solid rgba(109, 40, 217, 0.25);
        padding: 2px 11px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 600;
    }

    div[data-testid="stHorizontalBlock"]:has(.brand-title) [data-testid="stImage"] img {
        width: 78px !important;
        height: 78px !important;
        object-fit: cover;
        border-radius: 16px;
        border: 2px solid #8B5CF6;
        box-shadow: 0 6px 16px rgba(109, 40, 217, 0.18);
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0284C7;
        border-radius: 12px;
        padding: 10px 14px;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.purple { border-left-color: #6D28D9; }
    .kpi-card.indigo { border-left-color: #1E1B4B; }
    .kpi-label { font-size: 11px; color: #64748B; font-weight: 600; text-transform: uppercase; }
    .kpi-value { font-size: 15.5px; color: #1E1B4B; font-weight: 800; margin-top: 2px; }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 16px;
        border: 1px solid #DDD6FE;
        box-shadow: 0 5px 20px rgba(30, 27, 75, 0.05);
        padding: 14px 18px;
    }

    /* ضبط ارتفاع صور المعاينة والصناديق عشان الكروت تفضل متساوية وجنب بعض */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.stage-preview-marker) [data-testid="stImage"] img {
        max-height: 290px;
        width: 100%;
        object-fit: contain;
        border-radius: 10px;
        background: #F8FAFC;
    }

    /* تصغير وتنظيم مربعات الأرقام المقصوصة داخل كروت النتايج */
    .digit-flex-grid {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 14px;
        padding: 6px 2px 4px 2px;
    }
    .digit-tile {
        display: flex;
        flex-direction: column;
        align-items: center;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 8px 10px;
        min-width: 108px;
    }
    .digit-tile img {
        width: 92px;
        height: 92px;
        object-fit: contain;
        border-radius: 10px;
        background: #000000;
        border: 1.5px solid #CBD5E1;
    }
    .digit-tile-label {
        margin-top: 6px;
        text-align: center;
        font-size: 13px;
        font-weight: 700;
        color: #1E1B4B;
        line-height: 1.3;
    }
    .digit-tile-conf {
        color: #0284C7;
        font-size: 12px;
        font-weight: 700;
    }

    h1, h2, h3 { color: #1E1B4B !important; font-weight: 700 !important; }
    p, label, span { color: #334155 !important; }

    div[data-baseweb="select"] > div {
        background-color: #F8FAFC !important;
        border: 1.5px solid #C4B5FD !important;
        border-radius: 10px !important;
    }
    /* تثبيت اتجاه السلايدرز من اليسار لليمين حتى لو المتصفح أو الموبايل بالعربي/RTL */
    [data-testid="stSlider"], [data-testid="stSlider"] * {
        direction: ltr !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #F8FAFC !important;
        border: 1.5px dashed #8B5CF6 !important;
        border-radius: 12px !important;
        padding: 0.6rem !important;
    }

    .stButton > button, .stButton > button p, .stButton > button span {
        background: linear-gradient(135deg, #1E1B4B 0%, #6D28D9 50%, #0284C7 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
    }
    .stButton > button p, .stButton > button span {
        background: transparent !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(2, 132, 199, 0.30);
    }

    .result-box {
        background: linear-gradient(135deg, #F5F3FF 0%, #E0F2FE 100%);
        border: 1.5px solid #8B5CF6;
        border-radius: 12px;
        padding: 12px 16px;
        text-align: center;
        margin-bottom: 12px;
    }
    .result-digits {
        font-size: 2.0rem;
        font-weight: 800;
        color: #1E1B4B;
        letter-spacing: 5px;
    }
    .result-meta {
        font-size: 12.5px;
        color: #475569;
        margin-top: 4px;
        font-weight: 600;
    }

    .result-placeholder {
        background: linear-gradient(135deg, #F8FAFC 0%, #F5F3FF 100%);
        border: 1.5px dashed #C4B5FD;
        border-radius: 12px;
        padding: 46px 20px;
        text-align: center;
        color: #64748B;
    }

    .footer-text {
        color: #94A3B8 !important;
        text-align: center;
        font-size: 12.5px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# 4. Compact Header & KPI Bar
# ----------------------------------
logo_col, title_col, kpi_col = st.columns([0.65, 3.8, 3.55], vertical_alignment="center")

with logo_col:
    if LOGO_PATH.is_file():
        st.image(str(LOGO_PATH), use_container_width=False)

with title_col:
    st.markdown("""
        <div class="brand-title">RaqamVision</div>
        <div class="brand-subtitle">Arabic-Indic Handwritten Digit Segmentation & Recognition System</div>
        <div class="badge-row">
            <span class="tech-badge">OpenCV Smart Segmentation</span>
            <span class="tech-badge">Custom CNN (98.16% Test)</span>
            <span class="tech-badge">ResNet18 (96.85% Test)</span>
            <span class="tech-badge">Digits ٠ – ٩</span>
        </div>
    """, unsafe_allow_html=True)

with kpi_col:
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown('<div class="kpi-card"><div class="kpi-label">Segmentation</div><div class="kpi-value">Adaptive + CC</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="kpi-card purple"><div class="kpi-label">Classes</div><div class="kpi-value">10 Digits (٠–٩)</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="kpi-card indigo"><div class="kpi-label">Model Inputs</div><div class="kpi-value">28×28 & 224×224</div></div>', unsafe_allow_html=True)

# ----------------------------------
# 5. Helper to display one model card
# ----------------------------------
def _crop_to_data_uri(crop):
    buf = io.BytesIO()
    Image.fromarray(crop.astype(np.uint8)).convert("L").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_prediction_card(title, digits_crops, preds, confs, elapsed_ms):
    ar_str = "".join(ARABIC_DIGITS[p] for p in preds)
    en_str = "".join(str(p) for p in preds)
    avg_conf = sum(confs) / len(confs) if confs else 0.0

    tiles_html = []
    for idx, crop in enumerate(digits_crops):
        uri = _crop_to_data_uri(crop)
        tiles_html.append(
            f'<div class="digit-tile">'
            f'<img src="{uri}" alt="digit {idx + 1}" />'
            f'<div class="digit-tile-label">{ARABIC_DIGITS[preds[idx]]} ({preds[idx]})'
            f'<div class="digit-tile-conf">{confs[idx]:.0f}%</div></div>'
            f'</div>'
        )

    with st.container(border=True):
        st.markdown(f"""
            <div class="result-box">
                <div style="font-size: 13.5px; font-weight: 700; color: #6D28D9;">{title}</div>
                <div class="result-digits">{ar_str} &nbsp;|&nbsp; {en_str}</div>
                <div class="result-meta">Avg Confidence: {avg_conf:.1f}% &nbsp;•&nbsp; Inference Time: {elapsed_ms:.1f} ms &nbsp;•&nbsp; Digits: {len(preds)}</div>
            </div>
            <div class="digit-flex-grid">
                {''.join(tiles_html)}
            </div>
        """, unsafe_allow_html=True)


# ----------------------------------
# 6. Row 1: 3 Side-by-Side Pipeline Panels
# ----------------------------------
col_input, col_crop, col_boxes = st.columns([1.05, 1.0, 1.05], gap="medium")

with col_input:
    with st.container(border=True):
        st.markdown("### ⚙️ 1. Model & Input")

        model_choice = st.selectbox(
            "Recognition Architecture",
            [
                "Compare Both Models (Side-by-Side)",
                "ResNet18 Transfer Learning (224×224)",
                "Custom CNN (28×28)"
            ]
        )

        upload_tab, camera_tab = st.tabs(["📁 Upload Image", "📸 Live Camera"])

        uploaded_image = None
        with upload_tab:
            file_upload = st.file_uploader(
                "Drop handwritten digits image (PNG, JPG)",
                type=["png", "jpg", "jpeg"]
            )
            if file_upload is not None:
                uploaded_image = file_upload

        with camera_tab:
            camera_image = st.camera_input("Capture handwritten sheet")
            if camera_image is not None:
                uploaded_image = camera_image

        pil_crop = None
        used_st_cropper = False
        if uploaded_image is not None:
            file_id = str(getattr(uploaded_image, "file_id", getattr(uploaded_image, "name", "")))
            if st.session_state.get("last_file_id") != file_id:
                st.session_state["last_file_id"] = file_id
                st.session_state["img_rot"] = 0
                st.session_state["img_flip"] = False

            pil_in = ImageOps.exif_transpose(Image.open(uploaded_image)).convert("RGB")

            o1, o2, o3 = st.columns(3)
            with o1:
                if st.button("↻ Rotate 90°", use_container_width=True, key="btn_rot"):
                    st.session_state["img_rot"] = (st.session_state.get("img_rot", 0) + 90) % 360
            with o2:
                if st.button("⇄ Mirror", use_container_width=True, key="btn_flip"):
                    st.session_state["img_flip"] = not st.session_state.get("img_flip", False)
            with o3:
                if st.button("↺ Reset", use_container_width=True, key="btn_reset_orient"):
                    st.session_state["img_rot"] = 0
                    st.session_state["img_flip"] = False

            rot = st.session_state.get("img_rot", 0)
            if rot:
                pil_in = pil_in.rotate(-rot, expand=True)
            if st.session_state.get("img_flip", False):
                pil_in = ImageOps.mirror(pil_in)

            st.markdown("**✂️ Crop Digits Area**")
            pil_crop, used_st_cropper = compute_cropped_pil(
                pil_in, key_suffix=f"{file_id}_{rot}_{st.session_state.get('img_flip', False)}"
            )

        run_btn = st.button("🚀 Segment & Recognize Digits", use_container_width=True)

with col_crop:
    with st.container(border=True):
        st.markdown("### ✂️ 2. Selected Region")
        if pil_crop is not None:
            st.markdown('<span class="stage-preview-marker"></span>', unsafe_allow_html=True)
            st.image(
                pil_crop,
                caption=f"Active input ({pil_crop.width}×{pil_crop.height} px)",
                use_container_width=True
            )
        else:
            st.markdown("""
                <div class="result-placeholder">
                    <div style="font-size: 30px; margin-bottom: 6px;">🖼️</div>
                    <div style="font-weight: 700; color: #1E1B4B;">Waiting for Image</div>
                    <div style="font-size: 13px; margin-top: 4px;">
                        Upload or capture a sheet on the left, then adjust the crop region here.
                    </div>
                </div>
            """, unsafe_allow_html=True)

output_rgb = None
digits_28, digits_224, dot_flags = [], [], []
ran_inference = False

if pil_crop is not None and run_btn:
    img_bgr = cv2.cvtColor(np.array(pil_crop), cv2.COLOR_RGB2BGR)
    with st.spinner("Segmenting and recognizing digits..."):
        output_bgr, digits_28, digits_224, dot_flags = segment_digits(img_bgr, return_info=True)
        output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
        ran_inference = True

with col_boxes:
    with st.container(border=True):
        st.markdown("### 🔍 3. Detected Bounding Boxes")
        if output_rgb is not None:
            st.markdown('<span class="stage-preview-marker"></span>', unsafe_allow_html=True)
            st.image(
                output_rgb,
                caption=f"{len(digits_28)} digit(s) detected in reading order",
                use_container_width=True
            )
        elif pil_crop is not None:
            st.markdown("""
                <div class="result-placeholder">
                    <div style="font-size: 30px; margin-bottom: 6px;">🚀</div>
                    <div style="font-weight: 700; color: #1E1B4B;">Ready to Segment</div>
                    <div style="font-size: 13px; margin-top: 4px;">
                        Click <b>Segment & Recognize Digits</b> to detect bounding boxes and predict.
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="result-placeholder">
                    <div style="font-size: 30px; margin-bottom: 6px;">📦</div>
                    <div style="font-weight: 700; color: #1E1B4B;">Bounding Boxes Preview</div>
                    <div style="font-size: 13px; margin-top: 4px;">
                        Detected boxes and reading order will appear here side-by-side.
                    </div>
                </div>
            """, unsafe_allow_html=True)

# ----------------------------------
# 7. Row 2: Recognition Results (Side-by-Side Comparison)
# ----------------------------------
if ran_inference:
    st.write("")
    if len(digits_28) == 0:
        st.warning("لم يتم اكتشاف أي أرقام واضحة في الصورة. جربي توسيع منطقة القص أو صورة بإضاءة أوضح.")
    else:
        if model_choice == "Custom CNN (28×28)":
            cnn_m = load_cnn_model()
            if cnn_m is None:
                st.error("ملف finetuned_cnn.pth غير موجود في نفس الفولدر!")
            else:
                preds, confs, ms = predict_digits(digits_28, cnn_m, cnn_tf, dot_flags)
                render_prediction_card("Custom CNN (28×28)", digits_28, preds, confs, ms)

        elif model_choice == "ResNet18 Transfer Learning (224×224)":
            try:
                res_m = load_resnet_model()
                preds, confs, ms = predict_digits(digits_224, res_m, resnet_tf, dot_flags)
                render_prediction_card("ResNet18 Transfer Learning (224×224)", digits_224, preds, confs, ms)
            except Exception as e:
                st.error(str(e))

        else:
            # مقارنة حقيقية جنب بعض (Side-by-Side)
            res_col_cnn, res_col_res = st.columns(2, gap="medium")
            with res_col_cnn:
                cnn_m = load_cnn_model()
                if cnn_m:
                    p_cnn, c_cnn, ms_cnn = predict_digits(digits_28, cnn_m, cnn_tf, dot_flags)
                    render_prediction_card("Custom CNN (28×28)", digits_28, p_cnn, c_cnn, ms_cnn)
                else:
                    st.error("ملف finetuned_cnn.pth غير موجود!")

            with res_col_res:
                try:
                    res_m = load_resnet_model()
                    p_res, c_res, ms_res = predict_digits(digits_224, res_m, resnet_tf, dot_flags)
                    render_prediction_card("ResNet18 Transfer Learning (224×224)", digits_224, p_res, c_res, ms_res)
                except Exception as e:
                    st.error(str(e))

# ----------------------------------
# 8. Footer
# ----------------------------------
st.markdown('<div class="footer-text">RaqamVision • Computer Vision & Deep Learning Project</div>', unsafe_allow_html=True)
