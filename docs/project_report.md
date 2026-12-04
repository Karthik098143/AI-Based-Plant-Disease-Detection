# AI-Based Plant Disease Detection System Using Deep Learning
## Academic Mini-Project Technical Report

---

## 1. Abstract

Agricultural productivity faces persistent threats from foliar pathogens—including fungi, bacteria, oomycetes, viruses, and pests—that reduce crop yield and quality when misdiagnosed or detected late. Traditional visual inspection requires specialized agronomic expertise that is often inaccessible to smallholder growers in rural regions. This project presents **AgroVision AI**, a full-stack web application for automated plant leaf disease screening using Convolutional Neural Networks (CNNs) and **MobileNetV2 transfer learning** (deployed cross-platform via **ONNX Runtime** alongside TensorFlow/Keras training pipelines). Built with **Python, Flask, ONNX Runtime, TensorFlow/Keras, OpenCV, SQLAlchemy, MySQL, Bootstrap 5, Chart.js, and ReportLab**, the platform provides secure leaf image upload and validation, real-time classification across PlantVillage and specialist crop models, a normalized 10-table MySQL knowledge base spanning **22 crops and 67 disease/healthy profiles**, real-time Wikipedia/DuckDuckGo Q&A fallback (`/ask`), downloadable PDF diagnostic reports, and role-based dashboards for Guests, Users, and Administrators.

---

## 2. Introduction

Global food security depends heavily on timely identification and management of crop diseases. Leaf symptoms—such as concentric target rings in early blight, water-soaked lesions in late blight, velvety olive spots in apple scab, and interveinal chlorosis in grapevine esca—provide early visual indicators of plant stress. Advances in computer vision and deep learning enable lightweight mobile-ready neural networks such as MobileNetV2 to extract discriminative spatial features from leaf imagery rapidly. **AgroVision AI** operationalizes this deep learning workflow inside an intuitive agricultural SaaS web application, transforming raw leaf photographs into structured screening reports paired with evidence-based cultural, biological, and label-guided management practices.

---

## 3. Problem Statement

1. **Delayed & Subjective Field Diagnosis**: Manual inspection by human experts is slow, costly, and unavailable at scale in remote farming communities.
2. **Risk of Misuse of Agrochemicals**: Misidentifying viral or bacterial infections as fungal diseases leads to ineffective fungicide applications, financial loss, and environmental harm.
3. **Lack of Integrated Record Keeping**: Standalone ML scripts lack user authentication, persistent scan history, structured disease encyclopedias, and shareable PDF reports for extension officers.
4. **Overconfident Black-Box Outputs**: Naive classifiers output predictions without confidence thresholds or non-leaf safeguards, risking misleading results on blurry or unsupported photos.

---

## 4. Objectives

1. Accept JPG, JPEG, and PNG plant leaf uploads with drag-and-drop preview and strict binary integrity validation.
2. Preprocess leaf images to `224 × 224` RGB tensors and classify healthy vs. diseased foliage using MobileNetV2 transfer learning.
3. Display predicted crop, disease name, confidence percentage, health status, and top candidate probabilities.
4. Flag low-confidence (`< 60%`) and unsupported/non-foliage uploads with explicit expert-consultation advisories.
5. Maintain a normalized MySQL disease knowledge base storing scientific names, symptoms, causes, prevention, and label-aware treatments.
6. Persist user scan history with search, filters, deletion, and automated ReportLab PDF report downloads.
7. Provide role-based dashboards (Guest, User, Admin) backed by live database statistics and Chart.js visualizations.

---

## 5. Existing System

Conventional and baseline academic approaches typically suffer from one or more limitations:
- **Manual Extension Visits**: Accurate, but constrained by travel time and agronomist availability.
- **Static Script Prototypes**: Jupyter notebooks or single-page Flask demos without authentication, MySQL persistence, or security controls.
- **Unverified Outputs**: Presenting raw softmax argmax labels as definitive diagnoses without confidence warnings or agricultural disclaimers.

---

## 6. Proposed System

The proposed **AgroVision AI** system integrates:
- **Frontend Tier**: Responsive Bootstrap 5 SaaS interface with Chart.js analytics, Font Awesome iconography, and drag-and-drop image previews.
- **Backend Tier**: Modular Flask blueprints (`auth`, `dashboard`, `detection`, `history`, `diseases`, `admin`) protected by CSRF tokens, Flask-Login sessions, and PBKDF2-SHA256 password hashing.
- **ML Tier**: Two-phase MobileNetV2 transfer learning pipeline (`ml/train.py`), held-out test evaluation (`ml/evaluate.py`), OpenCV visual quality checks (`ml/preprocess.py`), Multi-ONNX inference ensemble (`MobileNetV2 + CropGuard ResNet50 + Banana ONNX` in `ml/predict.py`), and `ml/download_models.py`.
- **Real-Time Q&A Tier**: `utils/live_research.py` scoring MySQL profiles and collecting live Wikipedia/DuckDuckGo scientific summaries when local matches are missing.
- **Data Tier**: 10-table normalized MySQL database (`plant_disease_detection`) managed via SQLAlchemy ORM.

---

## 7. Hardware Requirements

| Component | Minimum Specification | Recommended (Model Training) |
| :--- | :--- | :--- |
| Processor | Intel Core i3 / AMD Ryzen 3 (64-bit) | Intel Core i5/i7 or AMD Ryzen 5/7 |
| RAM | 8 GB | 16 GB |
| Storage | 10 GB free disk space | 25 GB SSD (for PlantVillage dataset & models) |
| GPU (Optional) | Integrated Graphics | NVIDIA CUDA GPU (6+ GB VRAM) for faster training |
| Display | 1280 × 720 resolution | 1920 × 1080 responsive desktop / tablet / mobile |

---

## 8. Software Requirements

- **Operating System**: Windows 11 (64-bit)
- **Programming Language**: Python 3.12 (compatible with TensorFlow 2.18)
- **Web Framework**: Flask 3.0.3, Flask-Login 0.6.3, Flask-WTF 1.2.1
- **Deep Learning & Vision**: TensorFlow 2.18.0, Keras, OpenCV (`opencv-python-headless`), Pillow 11.0, NumPy, Scikit-learn 1.5.2, Matplotlib 3.9.2
- **Database**: MySQL / MariaDB (via XAMPP) + SQLAlchemy 2.0.36 + PyMySQL 1.1.1
- **PDF Engine**: ReportLab 4.2.5
- **Frontend Libraries**: HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3, Chart.js 4.4, Font Awesome 6.5
- **Testing & Tooling**: Pytest 8.3.4, VS Code, Git

---

## 9. System Architecture

The application follows a layered Model-View-Controller / Service architecture separating HTTP routing (`routes/`), relational ORM models (`models/`), ML preprocessing/inference (`ml/`), security/PDF utilities (`utils/`), and presentation templates (`templates/`). Detailed architecture diagrams are documented in [architecture.md](architecture.md).

---

## 10. Data Flow Diagram

```mermaid
flowchart LR
    U[User / Grower] -->|1. Upload Leaf JPG/PNG| V[Image Validator & Pillow Check]
    V -->|2. Validated Image| P[Preprocess 224x224 + OpenCV Heuristics]
    P -->|3. Normalized Tensor| M[MobileNetV2 Classifier]
    M -->|4. Class & Confidence| D[Confidence Guardrails]
    D -->|5. Query Knowledge Base| DB[(MySQL: plant_disease_detection)]
    DB -->|6. Symptoms & Treatments| R[Result View & PDF Generator]
    R -->|7. Diagnostic Report| U
```

- **Level 0**: User submits a leaf image and receives a diagnostic report and history entry.
- **Level 1**: Image validation verifies MIME/dimensions; preprocessing scales pixels to `[-1, 1]`; MobileNetV2 predicts class probabilities; confidence thresholds flag uncertain inputs; MySQL persists `uploaded_images`, `detection_history`, and `system_logs`, while `diseases` supplies symptoms and treatments.

---

## 11. Use Case Diagram

```mermaid
flowchart LR
    Guest((Guest))
    User((Registered User))
    Admin((Administrator))

    Guest --> UC1([View Homepage & Supported Crops])
    Guest --> UC2([Search Disease Library])
    Guest --> UC3([Register & Login])

    User --> UC4([Upload Leaf & Run AI Detection])
    User --> UC5([View Prediction & Confidence])
    User --> UC6([View & Delete Detection History])
    User --> UC7([Download PDF Diagnostic Report])
    User --> UC8([Submit Feedback & Update Profile])

    Admin --> UC9([View System Analytics Dashboard])
    Admin --> UC10([Manage Users & Roles])
    Admin --> UC11([Manage Plants & Diseases CRUD])
    Admin --> UC12([Inspect Platform Detections & Logs])
```

---

## 12. Entity-Relationship (ER) Diagram

The MySQL database `plant_disease_detection` consists of 10 normalized tables:
1. `roles` (`id`, `name`, `description`)
2. `users` (`id`, `role_id` FK, `full_name`, `email`, `password_hash`, `phone`, `location`, `is_active`, `last_login_at`)
3. `plants` (`id`, `name`, `scientific_name`, `category`, `description`, `is_active`)
4. `diseases` (`id`, `plant_id` FK, `class_label`, `name`, `scientific_name`, `disease_category`, `is_healthy`, `severity_level`, `description`, `causes`, `prevention`, `agricultural_practices`, `expert_consultation_advice`)
5. `disease_symptoms` (`id`, `disease_id` FK, `symptom_title`, `symptom_detail`, `affected_part`, `sort_order`)
6. `disease_treatments` (`id`, `disease_id` FK, `treatment_type`, `title`, `description`, `precaution_note`, `sort_order`)
7. `uploaded_images` (`id`, `user_id` FK, `original_filename`, `stored_filename`, `file_path`, `mime_type`, `file_size_bytes`, `width`, `height`, `sha256_hash`)
8. `detection_history` (`id`, `detection_code`, `user_id` FK, `uploaded_image_id` FK, `plant_id` FK, `disease_id` FK, `predicted_class_label`, `predicted_plant_name`, `predicted_disease_name`, `confidence_score`, `health_status`, `is_low_confidence`, `is_unsupported`, `is_demo_prediction`, `top_predictions_json`, `inference_time_ms`)
9. `feedback` (`id`, `user_id` FK, `detection_id` FK, `rating`, `is_accurate`, `comments`)
10. `system_logs` (`id`, `user_id` FK, `action`, `entity_type`, `entity_id`, `details`, `ip_address`, `status`)

---

## 13. Algorithm Explanation

1. **Image Acquisition & Sanitization**: Uploaded bytes are checked for extension (`.jpg`, `.jpeg`, `.png`), size (`<= 5 MB`), and decoded via Pillow (`Image.verify()`), then re-encoded to RGB to strip potentially unsafe metadata.
2. **Visual Quality Heuristics (OpenCV)**: Computes grayscale Laplacian variance (sharpness/blur check), brightness statistics (blank image rejection), and HSV foliage hue ratio (`hue 10..98`) to detect non-foliage images.
3. **Tensor Normalization**: Resizes image to `224 × 224` and normalizes pixel values to `[-1, 1]` using `arr / 127.5 - 1.0`.
4. **Forward Inference & Confidence Gate**:
   - Compute softmax probability vector `P = [p_1, ..., p_K]`.
   - Select top class `c* = argmax(P)` and confidence `conf = P[c*]`.
   - If `conf < 0.35` (or low foliage ratio with `conf < 0.70`), classify as **Unsupported**.
   - Else if `conf < 0.60`, flag **Low Confidence** and recommend expert verification.

---

## 14. CNN Architecture (MobileNetV2)

MobileNetV2 employs **depthwise separable convolutions** and **inverted residual blocks with linear bottlenecks** (`19` residual bottleneck layers), dramatically reducing parameter count and floating-point operations compared to VGG-16 or ResNet-50 while maintaining strong visual feature representation.

- **Input**: `224 × 224 × 3`
- **Augmentation**: Random horizontal/vertical flip, rotation (`±12%`), zoom (`±12%`), contrast (`±10%`).
- **Backbone**: `MobileNetV2(weights="imagenet", include_top=False)`
- **Head**: `GlobalAveragePooling2D` → `BatchNormalization` → `Dropout(0.35)` → `Dense(256, ReLU)` → `Dropout(0.25)` → `Dense(K, Softmax)`
- **Loss & Optimizer**: Sparse Categorical Cross-Entropy with Adam (`1e-3` frozen phase, `1e-5` fine-tuning top 30 layers).

---

## 15. Implementation

All modules were implemented cleanly under `plant-disease-detection/`:
- `database/schema.sql`, `database/seed.sql`, `database/seed_data.py`, `database/init_db.py`
- `models/user.py`, `models/disease.py`, `models/detection.py`
- `ml/preprocess.py`, `ml/train.py`, `ml/evaluate.py`, `ml/predict.py`
- `routes/auth.py`, `routes/dashboard.py`, `routes/detection.py`, `routes/history.py`, `routes/diseases.py`, `routes/admin.py`
- `utils/security.py`, `utils/image_validator.py`, `utils/pdf_generator.py`

---

## 16. Testing

Functional verification is automated via `pytest` in `tests/test_app.py`, testing registration, password policies, login/logout, RBAC 302/403 enforcement, invalid/spoofed image rejection, real TensorFlow/Keras CNN inference, history filtering/deletion, ReportLab PDF binary generation, and Admin CRUD operations. Detailed test cases are recorded in [testing.md](testing.md).

---

## 17. Results & Evaluation Protocol

When trained on the PlantVillage dataset via `python ml/train.py` and evaluated via `python ml/evaluate.py`, the system computes and persists:
- Held-out test Accuracy, weighted Precision, Recall, and F1-score (`ml/model/evaluation_metrics.json`)
- Per-class classification report
- Training & validation accuracy/loss curves (`ml/model/training_curves.png`)
- Confusion matrix heatmap (`ml/model/confusion_matrix.png`)

*Note: Real accuracy metrics are generated exclusively from actual dataset training and held-out evaluation—never hardcoded or simulated.*

---

## 18. Limitations

1. **Controlled Dataset Domain**: PlantVillage images are captured primarily against uniform studio backgrounds; complex field lighting or overlapping leaves can reduce confidence.
2. **Scope of Classes**: Predictions are restricted to the trained crop/disease classes (7 crops, 29 classes); unseen crops or nutrient deficiencies may trigger low-confidence or unsupported advisories.
3. **Screening Aid Only**: Visual leaf models cannot replace laboratory PCR/ELISA pathogen assays or soil nutrient tests.

---

## 19. Future Enhancements

- Field-acquired multi-background dataset augmentation (PlantDoc / PlantVillage mixed fine-tuning).
- Grad-CAM visual saliency heatmaps overlaid on uploaded leaves to highlight lesion regions.
- Multi-language regional farmer interface (Tamil, Hindi, Telugu, etc.) and offline mobile TFLite export.
- Weather-aware disease outbreak alerts integrated with local extension advisories.

---

## 20. Conclusion

**AgroVision AI** demonstrates how deep learning computer vision (MobileNetV2) can be engineered into a secure, database-backed, user-friendly agricultural decision-support system. By combining automated image validation, calibrated confidence warnings, structured agronomic knowledge, PDF reporting, and comprehensive administrative controls, the platform delivers a complete academic mini-project ready for real-world extension workflows.

---

## 21. References

1. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
2. Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage Dataset). arXiv:1511.08060.
3. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science, 7, 1419.
4. Abadi, M., et al. (2016). *TensorFlow: A system for large-scale machine learning*. OSDI.
5. Grinberg, M. (2018). *Flask Web Development: Developing Web Applications with Python*. O'Reilly Media.
