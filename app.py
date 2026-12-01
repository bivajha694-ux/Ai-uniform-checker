"""AI Uniform Check System - Streamlit Web Application.

A Computer Vision-based educational prototype for verifying school uniform
compliance using Ultralytics YOLO object detection with transparent 3-state
logic and strict model taxonomy mapping.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List

import streamlit as st
from PIL import Image

# Import system modules
from config import (
    DEFAULT_CUSTOM_MODEL_PATH,
    DEFAULT_PRETRAINED_MODEL_NAME,
    DEFAULT_UNIFORM_ITEMS,
    SUPPORTED_IMAGE_TYPES,
    MODEL_STATUS_CUSTOM,
    MODEL_STATUS_PRETRAINED,
    MODEL_STATUS_MISSING,
    MODEL_STATUS_ERROR,
    THEME_COLORS,
)
from detector import (
    ULTRALYTICS_AVAILABLE,
    OPENCV_AVAILABLE,
    load_model,
    run_detection,
    validate_image,
    ModelLoadResult,
    InferenceResult,
)
from uniform_rules import (
    UniformRuleEngine,
    UniformCheckResult,
    TaxonomyMapper,
    ItemStatus,
    OverallStatus,
    RequirementLevel,
)

# Page configuration
st.set_page_config(
    page_title="AI Uniform Check System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for school-technology aesthetic
CUSTOM_CSS = """
<style>
    /* Main container and typography */
    .main-title {
        color: #1E3A8A;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 700;
        font-size: 2.2rem;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #475569;
        font-size: 1.1rem;
        font-weight: 400;
        margin-bottom: 1.2rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.5rem;
    }
    .badge-primary { background-color: #DBEAFE; color: #1E40AF; }
    .badge-success { background-color: #DCFCE7; color: #166534; }
    .badge-warning { background-color: #FEF3C7; color: #92400E; }
    .badge-danger { background-color: #FEE2E2; color: #991B1B; }
    .badge-neutral { background-color: #F1F5F9; color: #475569; }

    /* Card styling */
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .status-banner {
        padding: 1rem 1.25rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1.05rem;
        margin-bottom: 1.2rem;
    }
    .status-banner-success {
        background-color: #ECFDF5;
        border-left: 6px solid #10B981;
        color: #065F46;
    }
    .status-banner-warning {
        background-color: #FFFBEB;
        border-left: 6px solid #F59E0B;
        color: #92400E;
    }
    .status-banner-danger {
        background-color: #FEF2F2;
        border-left: 6px solid #EF4444;
        color: #991B1B;
    }
    .model-badge-box {
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_cached_model(model_path_str: str, fallback: bool = True) -> ModelLoadResult:
    """Cached wrapper around load_model to avoid reloading weights repeatedly."""
    return load_model(model_path_str, fallback_to_pretrained=fallback)


def render_model_status_card(model_result: ModelLoadResult):
    """Render a prominent, educational model status indicator."""
    if model_result.model_status == MODEL_STATUS_CUSTOM:
        st.markdown(
            f"""
            <div class="model-badge-box" style="background:#ECFDF5; border:1px solid #A7F3D0;">
                <span class="badge-pill badge-success">ACTIVE MODEL</span>
                <b style="color:#065F46; font-size:1.05rem;">🎓 Custom School Uniform Model</b>
                <br><small style="color:#047857;">Loaded weights from <code>{model_result.model_name}</code>. Specifically trained for school uniform detection.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif model_result.model_status == MODEL_STATUS_PRETRAINED:
        st.markdown(
            f"""
            <div class="model-badge-box" style="background:#FFFBEB; border:1px solid #FDE68A;">
                <span class="badge-pill badge-warning">ACTIVE MODEL</span>
                <b style="color:#92400E; font-size:1.05rem;">🌐 Generic Pretrained Model ({model_result.model_name})</b>
                <br><small style="color:#B45309;">
                    Trained on COCO (80 classes, e.g. person, tie). Custom school attire (Shirt, Trousers, Skirt, Badge, ID)
                    will honestly display <b>UNABLE TO VERIFY</b> until school weights are placed in <code>models/best.pt</code>.
                </small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif model_result.model_status == MODEL_STATUS_MISSING:
        st.markdown(
            f"""
            <div class="model-badge-box" style="background:#FEF2F2; border:1px solid #FECACA;">
                <span class="badge-pill badge-danger">MODEL NOT FOUND</span>
                <b style="color:#991B1B; font-size:1.05rem;">❌ Custom Model Weights Not Found</b>
                <br><small style="color:#B91C1C;">
                    Expected file at <code>models/best.pt</code> does not exist on disk. Please train your model or select Pretrained YOLOv8n.
                </small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error(f"❌ Model Error: {model_result.error_message}")


def render_sidebar():
    """Render the application sidebar with configuration, model selector, and item rules."""
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=56)
        st.markdown("### ⚙️ System Settings")

        st.markdown("**1. Model Selection**")
        custom_exists = DEFAULT_CUSTOM_MODEL_PATH.is_file()

        model_options = ["Default Custom Model (models/best.pt)", "Pretrained YOLOv8n (Generic COCO Baseline)", "Custom Model File Path"]
        default_idx = 0 if custom_exists else 1

        selected_mode = st.radio(
            "Select Detection Model:",
            options=model_options,
            index=default_idx,
            help="Custom model recognizes school uniforms; generic model tests basic object detection.",
        )

        model_path = ""
        fallback_allowed = True

        if "Default Custom Model" in selected_mode:
            model_path = str(DEFAULT_CUSTOM_MODEL_PATH)
            if not custom_exists:
                st.info("ℹ️ `models/best.pt` is not present yet. Running with `yolov8n.pt` fallback for testing.")
                fallback_allowed = True
        elif "Generic COCO" in selected_mode:
            model_path = DEFAULT_PRETRAINED_MODEL_NAME
            fallback_allowed = True
        else:
            model_path = st.text_input(
                "Specify .pt Weights Path:",
                value=str(DEFAULT_CUSTOM_MODEL_PATH),
            )
            fallback_allowed = False

        st.markdown("---")
        st.markdown("**2. Detection Confidence**")
        global_confidence = st.slider(
            "Confidence Filter Threshold:",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
            help="Detections below this score are filtered out as uncertain.",
        )

        st.markdown("---")
        st.markdown("**3. Configurable Uniform Checklist**")
        st.caption("Configure requirements per item (Required, Optional, or Disabled):")

        req_levels: Dict[str, str] = {}
        conf_overrides: Dict[str, float] = {}

        for item_key, item_info in DEFAULT_UNIFORM_ITEMS.items():
            default_state = "Required" if item_info["required_by_default"] else "Optional"
            with st.expander(f"{item_info['label']}", expanded=False):
                choice = st.selectbox(
                    "Requirement Status:",
                    options=["Required", "Optional", "Disabled"],
                    index=0 if default_state == "Required" else 1,
                    key=f"req_{item_key}",
                )
                req_levels[item_key] = choice.lower()

                item_conf = st.slider(
                    "Item Threshold:",
                    min_value=0.10,
                    max_value=0.90,
                    value=float(item_info["default_min_conf"]),
                    step=0.05,
                    key=f"conf_{item_key}",
                )
                conf_overrides[item_key] = item_conf

        st.markdown("---")
        st.markdown("🛡️ **Responsible AI Notice**")
        st.caption(
            "This application performs no facial recognition, stores no biometric data, "
            "and does not save photographs without consent. Designed for STEM education."
        )

    return model_path, fallback_allowed, global_confidence, req_levels, conf_overrides


def render_dashboard_tab():
    """Render project overview, instructions, and quick metrics."""
    st.markdown('<div class="main-title">AI Uniform Check System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Smart Computer Vision for Transparent School Uniform Verification</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="metric-card">
                <span class="badge-pill badge-primary">Computer Vision</span>
                <h4 style="margin-top:0.5rem; color:#1E3A8A;">Real AI Detection</h4>
                <p style="color:#64748B; font-size:0.9rem;">
                    Ultralytics YOLO single-pass deep convolutional network for real-time item localization.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="metric-card">
                <span class="badge-pill badge-success">3-State Rule Engine</span>
                <h4 style="margin-top:0.5rem; color:#1E3A8A;">Honest Statuses</h4>
                <p style="color:#64748B; font-size:0.9rem;">
                    Distinguishes <b>Detected</b>, <b>Not Detected</b>, and <b>Unable to Verify</b> without false accusations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="metric-card">
                <span class="badge-pill badge-warning">Responsible STEM</span>
                <h4 style="margin-top:0.5rem; color:#1E3A8A;">Privacy-Centric</h4>
                <p style="color:#64748B; font-size:0.9rem;">
                    No facial recognition or student tracking. Compliant with ethical AI principles.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("📖 Instructions & How to Use", expanded=True):
        st.markdown(
            """
            1. **Select an Input Source**: Go to the **Uniform Analysis** tab and select either **Live Webcam Capture** or **Image Upload**.
            2. **Prepare the Student Photo**: Ensure the student is centered in good lighting, with uniform visible.
            3. **Inspect Active Model**: Check the **Active Model** status indicator to know whether generic COCO or custom weights are active.
            4. **Run AI Analysis**: Click **Run Uniform Check** to initiate detection.
            5. **Review Detections**: Inspect bounding boxes, class labels, and confidence percentages.
            6. **Inspect the Checklist**: Check each item's status and review human verification guidance where needed.
            """
        )


def render_taxonomy_inspector(model_result: ModelLoadResult):
    """Render the model taxonomy and class mapping inspector."""
    with st.expander("🔍 Model Taxonomy & Class Mapping Inspector", expanded=False):
        st.markdown("#### Loaded Model Classes")
        st.write(
            f"**Model Name:** `{model_result.model_name}` | "
            f"**Total Classes:** `{len(model_result.all_model_classes)}`"
        )

        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("**All Model Classes:**")
            if model_result.all_model_classes:
                st.code(", ".join(model_result.all_model_classes), language="text")
            else:
                st.caption("No classes found.")

        with col_right:
            st.markdown("**Checklist Compatibility:**")
            for item_key, item_info in DEFAULT_UNIFORM_ITEMS.items():
                label = item_info["label"]
                is_supported = label in model_result.supported_uniform_items
                if is_supported:
                    st.markdown(f"✅ **{label}**: Supported by model")
                else:
                    st.markdown(f"⚪ **{label}**: *Unsupported* (Will display UNABLE TO VERIFY)")


def render_analysis_tab(
    model_result: ModelLoadResult,
    global_conf: float,
    req_levels: Dict[str, str],
    conf_overrides: Dict[str, float],
):
    """Render webcam capture, file upload, inference, and checklist."""
    st.markdown("### 📷 Uniform Image Input & Analysis")

    # Prominent Model Status Banner
    render_model_status_card(model_result)

    # Taxonomy Inspector Expander
    render_taxonomy_inspector(model_result)

    input_mode = st.radio(
        "Choose Input Method:",
        options=["Webcam Snapshot", "Upload Image File"],
        horizontal=True,
    )

    image_to_process = None

    if input_mode == "Webcam Snapshot":
        st.caption("Snapshot is captured locally in your browser. No video is recorded.")
        camera_photo = st.camera_input("Capture student photo:")
        if camera_photo is not None:
            image_to_process = camera_photo
    else:
        st.caption(f"Supported formats: {', '.join(SUPPORTED_IMAGE_TYPES).upper()}")
        uploaded_file = st.file_uploader(
            "Upload student photograph (or choose from assets/):",
            type=SUPPORTED_IMAGE_TYPES,
        )
        if uploaded_file is not None:
            image_to_process = uploaded_file

    if image_to_process is None:
        st.info("💡 Please capture a snapshot via webcam or upload an image file to begin analysis.")
        return

    # Validate image
    is_valid, pil_image, error_msg = validate_image(image_to_process)
    if not is_valid or pil_image is None:
        st.error(f"❌ Invalid image: {error_msg}")
        return

    # Preview & Run Button
    col_prev, col_act = st.columns([2, 1])
    with col_prev:
        st.image(pil_image, caption=f"Input Image ({pil_image.width} × {pil_image.height}px)", use_container_width=True)

    with col_act:
        st.markdown("#### Ready to Analyze")
        st.write(f"**Loaded Model:** `{model_result.model_name}`")
        if model_result.is_custom:
            st.success("✅ School Uniform Custom Weights")
        else:
            st.warning("⚠️ Generic Pretrained Model (COCO)")

        trigger_analysis = st.button("🚀 Run Uniform Check", type="primary", use_container_width=True)

    if not trigger_analysis and "last_check_result" not in st.session_state:
        return

    if trigger_analysis:
        with st.spinner("Running YOLO neural network inference..."):
            inference_result = run_detection(model_result, pil_image, confidence_threshold=global_conf)

            raw_dets = [
                {
                    "class_name": det.class_name,
                    "confidence": det.confidence,
                    "bbox": det.bbox,
                }
                for det in inference_result.detections
            ]

            rule_engine = UniformRuleEngine(
                item_configs=DEFAULT_UNIFORM_ITEMS,
                model_classes=model_result.all_model_classes,
            )

            check_result = rule_engine.evaluate(
                raw_detections=raw_dets,
                model_is_custom=model_result.is_custom,
                model_name=model_result.model_name,
                person_detected=inference_result.person_detected,
                image_quality_ok=inference_result.success,
                requirement_levels=req_levels,
                confidence_thresholds=conf_overrides,
            )

            st.session_state["last_inference"] = inference_result
            st.session_state["last_check_result"] = check_result

    # Display results
    if "last_inference" in st.session_state and "last_check_result" in st.session_state:
        inf_res: InferenceResult = st.session_state["last_inference"]
        chk_res: UniformCheckResult = st.session_state["last_check_result"]

        st.markdown("---")
        st.markdown("### 📊 Computer Vision Detections")

        col_img, col_metrics = st.columns([3, 2])
        with col_img:
            if inf_res.annotated_image:
                st.image(inf_res.annotated_image, caption="AI Detection Output with Bounding Boxes", use_container_width=True)
            else:
                st.warning("No annotated image output available.")

        with col_metrics:
            st.markdown("#### Detected Objects")
            if not inf_res.detections:
                st.info("No objects detected above the selected confidence threshold.")
            else:
                for idx, det in enumerate(inf_res.detections, 1):
                    pill_color = "badge-success" if det.class_name != "person" else "badge-primary"
                    st.markdown(
                        f"""
                        <div style="background:#F1F5F9; padding:0.5rem 0.8rem; border-radius:6px; margin-bottom:0.4rem;">
                            <span class="badge-pill {pill_color}">{det.class_name.upper()}</span>
                            <b>{det.confidence * 100:.1f}%</b> confidence
                            <br><small style="color:#64748B;">Box: {det.bbox}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        render_results_section(chk_res)


def render_results_section(chk_res: UniformCheckResult):
    """Render the detailed Uniform Checklist and verification summary."""
    st.markdown("---")
    st.markdown("### 📋 Uniform Compliance Verification")

    # Overall Status Banner
    if chk_res.overall_status == OverallStatus.PRELIMINARY_CHECK_COMPLETED:
        banner_class = "status-banner-success"
        banner_icon = "✅"
    elif chk_res.overall_status == OverallStatus.SOME_ITEMS_NEED_VERIFICATION:
        banner_class = "status-banner-warning"
        banner_icon = "⚠️"
    else:
        banner_class = "status-banner-danger"
        banner_icon = "❌"

    st.markdown(
        f"""
        <div class="status-banner {banner_class}">
            {banner_icon} <b>Status:</b> {chk_res.overall_status.value}
            <div style="font-size:0.95rem; font-weight:400; margin-top:0.25rem;">
                {chk_res.summary_message}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("#### Item Checklist")
        for item_key, item_eval in chk_res.items.items():
            req_badge = "Required" if item_eval.requirement_level == RequirementLevel.REQUIRED else "Optional"
            req_color = "#1E40AF" if item_eval.requirement_level == RequirementLevel.REQUIRED else "#64748B"

            if item_eval.status == ItemStatus.DETECTED:
                status_icon = "🟢"
                status_color = "#16A34A"
            elif item_eval.status == ItemStatus.NOT_DETECTED:
                status_icon = "🔴"
                status_color = "#DC2626"
            else:
                status_icon = "⚪"
                status_color = "#64748B"

            with st.container():
                st.markdown(
                    f"""
                    <div style="border:1px solid #E2E8F0; border-radius:8px; padding:0.8rem; margin-bottom:0.6rem; background:#FFFFFF;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <b style="font-size:1.05rem;">{status_icon} {item_eval.label}</b>
                                <span style="font-size:0.75rem; background:#F1F5F9; color:{req_color}; padding:2px 8px; border-radius:12px; margin-left:8px;">
                                    {req_badge}
                                </span>
                            </div>
                            <div>
                                <b style="color:{status_color};">{item_eval.status.value}</b>
                            </div>
                        </div>
                        <div style="font-size:0.85rem; color:#475569; margin-top:0.4rem;">
                            {item_eval.reason}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_right:
        st.markdown("#### Verification Summary")
        st.metric("Total Items Assessed", len(chk_res.items))
        st.metric("Required Items", chk_res.total_required)
        st.metric("Required Items Passed", chk_res.passed_required)
        st.metric("Items Needing Verification", chk_res.uncertain_items_count)

        if chk_res.notes:
            st.markdown("##### 📌 System Notes")
            for note in chk_res.notes:
                st.info(note)


def render_about_tab():
    """Render STEM exhibition documentation, training guide, and responsible AI."""
    st.markdown("### 🎓 About the AI Uniform Check System")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 🔬 How Computer Vision Works in this System")
        st.write(
            """
            This project uses **You Only Look Once (YOLO)**, a state-of-the-art single-stage convolutional 
            deep neural network for real-time object detection:
            
            1. **Feature Extraction**: Convolutional layers extract visual patterns (collars, ties, badges).
            2. **Bounding Box Regression**: Simultaneously predicts object center coordinates, width, height, and class probabilities.
            3. **Non-Maximum Suppression (NMS)**: Eliminates duplicate candidate boxes.
            4. **Taxonomy & 3-State Rule Engine**: Transparently validates model capability and handles uncertainty.
            """
        )

        st.markdown("#### 🎯 AI Models & Taxonomy Explanation")
        st.write(
            """
            * **Why generic `yolov8n.pt` shows UNABLE TO VERIFY**: Pretrained YOLOv8n is trained on the Microsoft COCO dataset (80 common object categories). The only uniform-adjacent category in COCO is `tie`. COCO contains no labels for school shirts, school crests, trousers, skirts, or ID cards. The system refuses to fabricate detections and honestly reports them as **UNABLE TO VERIFY**.
            * **Custom Model (`models/best.pt`)**: When trained on your school's specific uniform, the model learns your exact shirt colors, logo crests, and dress code rules.
            """
        )

    with col_b:
        st.markdown("#### ⚖️ Privacy & Responsible AI Principles")
        st.write(
            """
            * **No Facial Recognition**: The system explicitly does NOT extract facial embeddings or identify students.
            * **No Biometric Profiling**: No inference of gender, race, age, or personal characteristics.
            * **No Permanent Storage**: Captured webcam images and uploads are processed entirely in volatile memory.
            * **Educational Decision Support**: This system provides preliminary assistance; human teachers and mentors have the final say.
            """
        )

    st.markdown("---")
    st.markdown("### 🛠️ Beginner-Friendly Guide: How to Train Your School's Custom YOLO Model")

    st.markdown(
        """
        Follow these practical steps to build a real custom model for your school:

        #### Step 1: Collect Photographs
        * Take **100 to 250 photographs** of students wearing the official school uniform.
        * **Diversity matters**: Capture different lighting conditions (outdoors, hallways, classrooms), different postures (standing, sitting), and different angles.
        * **Consent**: Always ensure student and parental consent is granted for educational project photography.

        #### Step 2: Annotate Bounding Boxes (Roboflow)
        1. Create a free account at [Roboflow.com](https://roboflow.com).
        2. Create a new Object Detection project named `School-Uniform-Check`.
        3. Define your target classes:
           * `school_shirt`
           * `trousers`
           * `skirt`
           * `tie`
           * `belt`
           * `id_card`
           * `shoes`
           * `school_badge`
        4. Draw bounding boxes tightly around each visible uniform element.

        #### Step 3: Export in YOLOv8 Format
        * In Roboflow, click **Generate Version** and select **YOLOv8** format.
        * This generates a `data.yaml` configuration file with image folders (`train/`, `val/`).

        #### Step 4: Train Using Free Google Colab GPU
        Run this Python script on a free GPU in Google Colab:
        ```python
        from ultralytics import YOLO

        # Load pretrained YOLOv8 nano backbone
        model = YOLO("yolov8n.pt")

        # Train on your school dataset
        model.train(
            data="data.yaml",
            epochs=50,
            imgsz=640,
            batch=16,
            name="school_uniform_model"
        )
        ```

        #### Step 5: Save to `models/best.pt`
        * Download the trained `best.pt` weights file from `runs/detect/school_uniform_model/weights/best.pt`.
        * Place the file in your project workspace:
          ```powershell
          Copy-Item "path/to/best.pt" ".\models\best.pt"
          ```
        * Reload the AI Uniform Check application and select **Default Custom Model**!
        """
    )


def main():
    """Main application entry point."""
    model_path, fallback, global_conf, req_levels, conf_overrides = render_sidebar()

    if not ULTRALYTICS_AVAILABLE:
        st.error(
            "⚠️ **Ultralytics YOLO is not installed!**\n\n"
            "Please run: `pip install ultralytics` in your Python environment."
        )

    model_result = get_cached_model(model_path, fallback=fallback)

    tabs = st.tabs(["🏠 Dashboard", "🔍 Uniform Analysis", "ℹ️ About the Project"])

    with tabs[0]:
        render_dashboard_tab()

    with tabs[1]:
        render_analysis_tab(model_result, global_conf, req_levels, conf_overrides)

    with tabs[2]:
        render_about_tab()


if __name__ == "__main__":
    main()
