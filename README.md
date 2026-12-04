<<<<<<< HEAD
# AgroVision AI — AI-Based Plant Disease Detection System

A full-stack, production-style academic mini-project that identifies plant diseases from uploaded leaf photographs using **MobileNetV2 Transfer Learning (TensorFlow/Keras)**, **Flask**, **MySQL (SQLAlchemy)**, **Bootstrap 5**, **Chart.js**, and **ReportLab PDF generation**.

> **Diagnostic Disclaimer:** Predictions include calibrated confidence scores and are intended strictly as decision-support screening aids—not guaranteed diagnoses. Low-confidence or unsupported images should always be reviewed by a qualified agricultural expert.

---

## Key Features

- **Real Deep Learning Pipeline**: MobileNetV2 (`224 × 224` RGB) transfer learning with data augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`), stratified Train/Validation/Test splitting, two-phase fine-tuning, and Scikit-learn evaluation (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix`, `Classification Report`).
- **7 Supported Crops (29 Classes)**: Tomato, Potato, Bell Pepper, Apple, Grape, Corn (Maize), and Strawberry (healthy + diseased profiles aligned 1-to-1 with PlantVillage).
- **Secure Leaf Upload & Validation**: Drag-and-drop interface, live image preview, JPG/JPEG/PNG verification via Pillow, 5 MB limit, image re-encoding, and OpenCV blur/foliage heuristics.
- **Role-Based Access Control (RBAC)**:
  - **Guest**: Public homepage, supported crops, AI architecture overview, searchable Disease Knowledge Library.
  - **User**: Dashboard with Chart.js analytics, Leaf Detection, Prediction Results with confidence warnings, Detection History, PDF Report export, Feedback, Profile management.
  - **Admin**: System KPIs, disease/crop charts, User management (activate/deactivate, role toggle), Plant & Disease CRUD, Platform detections, System audit logs.
- **Normalized MySQL Schema (`plant_disease_detection`)**: 10 relational tables (`roles`, `users`, `plants`, `diseases`, `disease_symptoms`, `disease_treatments`, `uploaded_images`, `detection_history`, `feedback`, `system_logs`).
- **Setup & Optional Demo Mode**: Never fakes model accuracy or random predictions. If trained weights are absent, prompts for PlantVillage training—or supports an explicit, prominently badged `DEMO_MODE=true` for UI demonstration only.

---

## Project Structure

```text
plant-disease-detection/
├── app.py                  # Flask application factory & error handlers
├── config.py               # Environment, MySQL, upload, and ML configuration
├── requirements.txt        # Compatible Python 3.12 dependencies
├── .env.example            # Environment variable template
├── routes/
│   ├── auth.py             # Register, login, logout, profile management
│   ├── dashboard.py        # Public homepage, AI architecture, user dashboard
│   ├── detection.py        # Leaf upload, ML inference, REST API, result & feedback
│   ├── history.py          # Detection history, PDF download, record deletion
│   ├── diseases.py         # Searchable disease knowledge library & API
│   └── admin.py            # Admin dashboard, users, plants, diseases, logs
├── models/
│   ├── user.py             # Role and User models (PBKDF2-SHA256 hashing)
│   ├── disease.py          # Plant, Disease, DiseaseSymptom, DiseaseTreatment
│   └── detection.py        # UploadedImage, DetectionHistory, Feedback, SystemLog
├── ml/
│   ├── preprocess.py       # 224x224 normalization, OpenCV leaf checks, dataset scan
│   ├── train.py            # MobileNetV2 transfer learning + fine-tuning pipeline
│   ├── evaluate.py         # Accuracy, Precision, Recall, F1, Confusion Matrix
│   ├── predict.py          # Model inference service + explicit demo mode
│   └── model/              # Saved Keras model (.keras), class_indices.json, metrics
├── utils/
│   ├── security.py         # @admin_required, safe redirects, audit logging
│   ├── image_validator.py  # Pillow integrity verification & clean re-encoding
│   └── pdf_generator.py    # ReportLab PDF diagnostic report builder
├── templates/              # Bootstrap 5 responsive Jinja2 templates
├── static/                 # Custom CSS & drag-and-drop JavaScript
├── database/
│   ├── schema.sql          # MySQL DDL for all 10 tables
│   ├── seed.sql            # SQL seed for roles & 7 core crops
│   ├── seed_data.py        # Idempotent Python seeder (29 diseases + accounts)
│   └── init_db.py          # Automated MySQL DB creation & seeding script
├── tests/
│   └── test_app.py         # Pytest functional test suite
└── docs/
    ├── project_report.md   # 21-chapter academic project report
    ├── architecture.md     # System & ML architecture specification
    └── testing.md          # Test plan & verification record
```

---

## Installation & Running on Windows 11

### 1. Prerequisites
- **Python 3.11 or 3.12** (64-bit) — *TensorFlow 2.18 requires Python 3.9–3.12.*
- **XAMPP / MySQL** (or standalone MySQL Server / MariaDB) running on `127.0.0.1:3306`.

### 2. Virtual Environment & Dependencies
```powershell
cd C:\Users\ADMIN\Downloads\plant-disease-detection
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` (already created if initialized) and adjust if your MySQL credentials differ from XAMPP defaults (`root` with empty password):
```powershell
copy .env.example .env
```

### 4. Initialize & Seed MySQL Database
Start **MySQL** in the **XAMPP Control Panel**, then run:
```powershell
.\.venv\Scripts\python.exe database\init_db.py
```
*(Alternatively, import `database/schema.sql` and `database/seed.sql` via phpMyAdmin, then run `database\init_db.py` to seed hashed accounts and all 29 disease profiles.)*

### 5. Prepare Dataset & Train the MobileNetV2 Model
1. Download the **PlantVillage** dataset (color images) from Kaggle:
   - `https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset`
2. Place the desired crop class folders (e.g., `Tomato___Early_blight`, `Potato___Late_blight`, `Apple___Apple_scab`, etc.) into:
   ```text
   plant-disease-detection\ml\dataset\
   ```
3. Train the MobileNetV2 classifier:
   ```powershell
   .\.venv\Scripts\python.exe ml\train.py --epochs 12 --fine-tune-epochs 5
   ```
4. Evaluate on the held-out 15% test split:
   ```powershell
   .\.venv\Scripts\python.exe ml\evaluate.py
   ```
   This saves `ml/model/plant_disease_mobilenetv2.keras`, `class_indices.json`, `evaluation_metrics.json`, `training_curves.png`, and `confusion_matrix.png`.

> **Optional Demo Mode (UI Preview Only):** If you have not yet downloaded PlantVillage and want to preview the upload/result/PDF workflow, set `DEMO_MODE=true` in `.env`. All demo outputs are prominently tagged `DEMO MODE` and never claim real ML inference.

### 6. Run the Web Application
```powershell
.\.venv\Scripts\python.exe app.py
```
Open `http://127.0.0.1:5000` in your browser.

### Default Academic Accounts
| Role | Email | Password |
| :--- | :--- | :--- |
| **Admin** | `admin@agrovision.local` | `Admin@123` |
| **User** | `user@agrovision.local` | `Farmer@123` |

### 7. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_app.py -v
```
=======
# AI-Based-Plant-Disease-Detection
>>>>>>> 328bfeb6944ac47f563eac132fb586725ba52b1b
