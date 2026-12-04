# AgroVision AI — AI-Based Plant Disease Detection System

A full-stack, production-style academic mini-project that identifies plant diseases from uploaded leaf photographs using **MobileNetV2 Transfer Learning (TensorFlow/Keras)**, **Flask**, **MySQL (SQLAlchemy)**, **Bootstrap 5**, **Chart.js**, and **ReportLab PDF generation**.

> **Diagnostic Disclaimer:** Predictions include calibrated confidence scores and are intended strictly as decision-support screening aids—not guaranteed diagnoses. Low-confidence or unsupported images should always be reviewed by a qualified agricultural expert.

---

## Key Features

- **Real Deep Learning Pipeline**: MobileNetV2 (`224 × 224` RGB) transfer learning with data augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`), stratified Train/Validation/Test splitting, two-phase fine-tuning, and Scikit-learn evaluation (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix`, `Classification Report`).
- **20 Supported Crops (65 Classes)** across 6 categories:
  - **Vegetables**: Tomato, Potato, Bell Pepper, Squash
  - **Fruits**: Apple, Grape, Strawberry, Peach, Cherry, Orange (Citrus), Banana, Mango
  - **Cereals**: Corn (Maize), Rice, Wheat
  - **Pulses & Oilseeds**: Soybean, Groundnut (Peanut)
  - **Cash Crops**: Cotton, Sugarcane
  - **Plantation**: Coffee
- **Secure Leaf Upload & Validation**: Drag-and-drop interface, live image preview, JPG/JPEG/PNG verification via Pillow, 5 MB limit, image re-encoding, and OpenCV blur/foliage heuristics.
- **Role-Based Access Control (RBAC)**:
  - **Guest**: Public homepage, supported crops, AI architecture overview, searchable Disease Knowledge Library.
  - **User**: Dashboard with Chart.js analytics, Leaf Detection, Prediction Results with confidence warnings, Detection History, PDF Report export, Feedback, Profile management.
  - **Admin**: System KPIs, disease/crop charts, User management (activate/deactivate, role toggle), Plant & Disease CRUD, Platform detections, System audit logs.
- **Multi-Theme UI**: Switchable between **Emerald Mist**, **Midnight Forest (Dark)**, and **Golden Harvest**.
- **Normalized MySQL Schema (`plant_disease_detection`)**: 10 relational tables (`roles`, `users`, `plants`, `diseases`, `disease_symptoms`, `disease_treatments`, `uploaded_images`, `detection_history`, `feedback`, `system_logs`).
- **Setup & Optional Demo Mode**: Never fakes model accuracy or random predictions. If trained weights are absent, prompts for PlantVillage training—or supports an explicit, prominently badged `DEMO_MODE=true` for UI demonstration only.

---

## Project Structure

```text
AI-Based-Plant-Disease-Detection/
├── app.py                  # Flask application factory & error handlers
├── config.py               # Environment, MySQL, upload, and ML configuration
├── requirements.txt        # Compatible Python 3.11 / 3.12 dependencies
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
│   ├── seed.sql            # SQL seed for roles & initial crops
│   ├── seed_data.py        # Idempotent Python seeder (20 crops, 65 classes + accounts)
│   ├── extended_crops.py   # Extended crop & disease profiles
│   └── init_db.py          # Automated MySQL DB creation & seeding script
├── tests/
│   └── test_app.py         # Pytest functional test suite
└── docs/
    ├── project_report.md   # 21-chapter academic project report
    ├── architecture.md     # System & ML architecture specification
    └── testing.md          # Test plan & verification record
```

---

## How Anyone Can Clone & Run This Project

### 1. Prerequisites
- **Git**
- **Python 3.11 or 3.12** (64-bit) — *TensorFlow 2.18 requires Python 3.9–3.12.*
- **MySQL Server / MariaDB** (e.g. **XAMPP Control Panel** with MySQL running on `127.0.0.1:3306`)

### 2. Clone the Repository
```bash
git clone https://github.com/Karthik098143/AI-Based-Plant-Disease-Detection.git
cd AI-Based-Plant-Disease-Detection
```

### 3. Create Virtual Environment & Install Dependencies
**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```powershell
copy .env.example .env      # Windows
# cp .env.example .env      # macOS / Linux
```
Edit `.env` if your MySQL host/user/password differs from XAMPP defaults (`DB_HOST=127.0.0.1`, `DB_USER=root`, `DB_PASSWORD=` empty), and set a strong `SECRET_KEY`.

### 5. Start MySQL & Initialize the Database
Start **MySQL** (in XAMPP Control Panel or your MySQL service), then run:
```powershell
.\.venv\Scripts\python.exe database\init_db.py
```
This automatically creates the `plant_disease_detection` database, all 10 tables, default Admin/User accounts, and all **20 crops / 65 disease profiles**.

### 6. Prepare Dataset & Train the MobileNetV2 Model (For Real AI Inference)
1. Download the **PlantVillage** color dataset from Kaggle:
   - `https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset`
2. Place the class folders (e.g., `Tomato___Early_blight`, `Potato___Late_blight`, `Apple___Apple_scab`, etc.) inside `ml/dataset/`.
3. Train and evaluate the model:
   ```powershell
   .\.venv\Scripts\python.exe ml\train.py --epochs 12 --fine-tune-epochs 5
   .\.venv\Scripts\python.exe ml\evaluate.py
   ```
   > **Optional Demo Mode (UI Preview Without Dataset):** If you want to test the upload, result, and PDF report flow before downloading the dataset, set `DEMO_MODE=true` in `.env` (demo outputs are clearly tagged `DEMO MODE`).

### 7. Run the Application
```powershell
.\.venv\Scripts\python.exe app.py
```
Open `http://127.0.0.1:5000` in your browser.

### Default Login Accounts
| Role | Email | Password |
| :--- | :--- | :--- |
| **Admin** | `admin@agrovision.local` | `Admin@123` |
| **User** | `user@agrovision.local` | `Farmer@123` |

### 8. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_app.py -v
```
