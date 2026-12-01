# YOLO Models Directory

This directory stores the object detection model weights for the **AI Uniform Check System**.

---

## 1. Supported Model Types

### A. Custom School Uniform Weights (`models/best.pt`)
* **File name**: `best.pt`
* **Purpose**: Specifically trained to recognize your school's uniform components:
  * `school_shirt`
  * `trousers`
  * `skirt`
  * `tie`
  * `belt`
  * `id_card`
  * `shoes`
  * `school_badge`
* **Loading**: The application checks this directory first. If `best.pt` is present, it automatically uses your custom classes!

### B. Pretrained General Weights (`yolov8n.pt`)
* **Purpose**: General object detection baseline provided by Ultralytics.
* **Trained on**: MS-COCO dataset (80 categories, including `person` and `tie`).
* **Usage**: Used automatically as an honest educational fallback when `best.pt` is not present.
* **Limitations**: Pretrained models cannot detect school badges, specific school shirts, or skirts. The system marks those items as **UNABLE TO VERIFY** rather than falsely accusing students of non-compliance.

---

## 2. How to Add Your Trained Weights

1. Train a YOLOv8 model on your school uniform dataset (e.g., via Google Colab or local GPU).
2. Export the final weights file named `best.pt`.
3. Copy `best.pt` into this directory:
   ```powershell
   Copy-Item "C:\path\to\your\runs\detect\train\weights\best.pt" ".\models\best.pt"
   ```
4. Restart the Streamlit application or select **Default Custom Model** in the sidebar.

