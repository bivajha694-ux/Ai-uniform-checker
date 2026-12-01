# AI Uniform Check System
### Smart Computer Vision for School Uniform Verification

An educational AI and computer vision application built with **Streamlit**, **OpenCV**, and **Ultralytics YOLO** for school science exhibitions and STEM fairs.

---

## 📌 Project Overview

The **AI Uniform Check System** allows students and educators to verify visible school uniform items from a live webcam snapshot or an uploaded photograph.

Unlike simplistic demonstration projects, this system integrates a real deep learning object detector, draws bounding boxes with confidence scores, and processes detections using a **3-state rule engine**:
* 🟢 **DETECTED**: Item confirmed above confidence threshold by a model trained on that class.
* 🔴 **NOT DETECTED**: Relevant view is visible and class is supported by the model, but item was not found.
* ⚪ **UNABLE TO VERIFY**: Class is unsupported (e.g. generic COCO weights), camera view is cropped, or lighting is ambiguous.

> **Responsible AI Commitment**: This is an educational assistance prototype. It **never** performs facial recognition, does **not** identify or profile students, and does **not** permanently store captured photographs.

---

## 🚀 Key Features

* **Real YOLO Object Detection**: Powered by Ultralytics YOLOv8 for rapid inference.
* **Dual Input Modes**: Seamlessly switch between **Live Browser Webcam Snapshot** and **Image File Upload** (JPG, PNG, WEBP).
* **Clear Model Status Indicators**:
  * 🟢 **Custom School Model**: Active when `models/best.pt` is present.
  * 🟡 **Generic Pretrained Model**: Active when running `yolov8n.pt` baseline (COCO 80 classes).
  * 🔴 **Model Missing Warning**: Explicit diagnostic feedback when custom weights are expected but not found on disk.
* **Strict Taxonomy Mapping Engine**: Validates that model output classes genuinely represent uniform items. Rejects semantic mismatches (e.g. `person` or `backpack` cannot be mapped to `school_shirt`).
* **Configurable Uniform Checklist**: Set items to **Required**, **Optional**, or **Disabled**, and customize confidence thresholds.
* **Cached Model Loading**: Streamlit `@st.cache_resource` caching avoids redundant reloading on every frame or click.
* **Automated Unit Test Suite**: 19 automated tests covering rules, taxonomy mapping, image validation, and error states.

---

## 💻 System Requirements

* **Operating System**: Windows 10/11, macOS, or Linux
* **Python**: Python 3.11 (installed at `C:\Users\hp\AppData\Local\Programs\Python\Python311`)
* **Webcam**: Standard USB or built-in laptop webcam (for live capture)
* **Hardware**: Any modern multi-core CPU (GPU/CUDA supported automatically by PyTorch if available)

---

## 🛠️ Installation & Setup (Windows PowerShell)

Follow these exact steps in your PowerShell terminal:

### Step 1: Navigate to Workspace
```powershell
cd "c:\Users\hp\Desktop\AI uniform checker"
```

### Step 2: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

---

## 🏃 Running the Application

Launch the Streamlit web dashboard:

```powershell
streamlit run app.py
```

Open your browser and navigate to:
```
http://localhost:8501
```

---

## 🧠 Model Integration: Pretrained vs Custom Models

### Current Baseline: `yolov8n.pt` (Generic COCO)
The system currently includes the pretrained `yolov8n.pt` model trained on Microsoft COCO (80 general categories).
* **What works right now:**
  * Detects `person` (used to verify a student is centered in view).
  * Detects `tie` (present in COCO class 27).
* **What honestly shows `UNABLE TO VERIFY`:**
  * `School Shirt / Top`, `Trousers / Pants`, `Skirt`, `School Badge`, `Student ID Card`, `Shoes`, `Belt`.
  * **Why?** COCO was never trained on school uniform items. Instead of fabricating detections or renaming unrelated objects, the system transparently reports **UNABLE TO VERIFY** and explains that a custom-trained model is required.

---

## 🛠️ Beginner-Friendly Guide: How to Train Your School's Custom YOLO Model

Follow this step-by-step guide to train and deploy your custom `models/best.pt`:

### Step 1: Collect Photographs
* Take **100 to 250 photographs** of students wearing your school's uniform.
* **Camera Angles**: Capture full-body, upper-body, and three-quarter angles.
* **Lighting Variations**: Take photos in daylight, indoors under fluorescent lights, and in shade.
* **Variations**: Include summer and winter uniform variations, ties, badges, and ID lanyards.
* **Privacy & Consent**: Always obtain student and parental consent for educational project photos.

### Step 2: Label Bounding Boxes on Roboflow (Free)
1. Go to [Roboflow](https://roboflow.com) and create a free account.
2. Click **Create New Project** -> choose **Object Detection**.
3. Name your project: `school-uniform-check`.
4. Upload your collected photographs.
5. Create and annotate your target classes:
   * `school_shirt`
   * `trousers`
   * `skirt`
   * `tie`
   * `belt`
   * `id_card`
   * `shoes`
   * `school_badge`
6. Draw snug bounding boxes around each visible uniform element on each photograph.

### Step 3: Generate Dataset Version
1. In Roboflow, click **Generate Version**.
2. Apply Preprocessing: *Auto-Orient*, *Resize (Stretch to 640x640)*.
3. Apply Augmentation: *Horizontal Flip*, *Brightness (-15% to +15%)*.
4. Split: 70% Train, 20% Valid, 10% Test.
5. Click **Export** -> select **YOLOv8** format -> choose **Download zip** or copy the code snippet.

### Step 4: Train on Free Google Colab GPU
Open a new notebook in Google Colab, change runtime to **T4 GPU**, and run:

```python
# 1. Install Ultralytics
!pip install ultralytics

# 2. Download and unzip your Roboflow dataset
# (Replace with your Roboflow dataset download link)
!curl -L "YOUR_ROBOFLOW_URL" > roboflow.zip; unzip roboflow.zip; rm roboflow.zip

# 3. Train YOLOv8 nano on your dataset
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # Start from pretrained weights (Transfer Learning)

results = model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="school_uniform_run"
)
```

### Step 5: Download and Deploy `best.pt`
1. When training finishes, download `runs/detect/school_uniform_run/weights/best.pt` from Google Colab.
2. Place `best.pt` into your project's `models/` directory:
   ```powershell
   Copy-Item "C:\Downloads\best.pt" "c:\Users\hp\Desktop\AI uniform checker\models\best.pt"
   ```
3. Refresh your Streamlit dashboard.
4. The status indicator will turn green: **🎓 Custom School Uniform Model Active**!
5. All uniform items (shirts, trousers, skirts, badges) will now be detected and verified directly.

---

## 🧪 Automated Testing

Run the full test suite with unittest:

```powershell
python -m unittest discover tests
```

Expected output:
```
...................
----------------------------------------------------------------------
Ran 19 tests in 0.036s

OK
```

### Tested Capabilities:
1. `TestTaxonomyMapper`:
   * Strict validation of genuine custom model classes.
   * Rejection of forbidden generic classes (`person`, `car`, `backpack`).
   * Rejection of non-existent classes.
   * Acceptance of valid semantic variations (`polo`, `slacks`, `crest`).
2. `TestUniformRules`:
   * All required items detected -> `Preliminary check completed`.
   * Required item missing with custom model -> `Some items need verification`.
   * Generic COCO model handling -> `tie` verified, `school_shirt`/`trousers` `UNABLE TO VERIFY`.
   * Partial custom model handling -> only trained classes assessed.
   * Configurable checklist: `Required`, `Optional`, and `Disabled` items.
   * Frame verification when no student is present.
3. `TestImageUtils`:
   * Format normalization (PIL, NumPy RGB/BGR).
   * Minimum resolution validation.
   * Empty/None input rejection.
   * Taxonomy inspection & bounding box rendering.

---

## 🔬 STEM Exhibition Talking Points

When demonstrating this project at a science exhibition:
1. **Explain Transfer Learning**: How a model pretrained on general features (edges, textures) can be fine-tuned on school-specific uniforms in under 30 minutes.
2. **Explain 3-State Logic vs Naive AI**: Most student projects falsely mark missing detections as violations. Explain why your system uses `UNABLE TO VERIFY` to protect students from false accusations.
3. **Responsible AI by Design**: Point out that your system intentionally excludes facial recognition and biometric storage to protect privacy.
