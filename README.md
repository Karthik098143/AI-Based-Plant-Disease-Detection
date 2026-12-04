# AgroVision AI — AI-Based Plant Disease Detection System

A full-stack, production-style academic mini-project that identifies plant diseases from uploaded leaf photographs using **MobileNetV2 Transfer Learning**, **ONNX Runtime Multi-Model Inference**, **Flask**, **MySQL (SQLAlchemy)**, **Bootstrap 5**, **Chart.js**, and **ReportLab PDF generation**.

> **Diagnostic Disclaimer:** Predictions include calibrated confidence scores and are intended strictly as decision-support screening aids—not guaranteed diagnoses. Low-confidence or unsupported images should always be reviewed by a qualified agricultural expert.

---

## Key Features

- **Real Deep Learning Inference Out-of-the-Box (ONNX + Keras)**:
  - **Dual-CNN PlantVillage Ensemble**: `MobileNetV2` (`9.2 MB`) + `CropGuard ResNet50` (`23.8 MB`) running locally via **ONNX Runtime** (no paid APIs, fast CPU inference, and cross-verification to catch unsupported crops).
  - **Crop-Guided & Banana Specialist Classifier**: Optional crop selector on `/detect` and one-click **Re-Analyze** on `/result/<code>` powered by `zunobotics/banana_disease_classifier` (`banana_classifier.onnx`).
  - **Custom Training Pipeline**: `ml/train.py` & `ml/evaluate.py` for training and evaluating custom MobileNetV2 Keras weights on the full PlantVillage dataset.
- **22 Supported Crops (67 Disease & Healthy Profiles)** across 6 categories:
  - **Vegetables**: Tomato, Potato, Bell Pepper, Squash
  - **Fruits**: Apple, Grape, Strawberry, Peach, Cherry, Orange (Citrus), Banana, Mango, Blueberry, Raspberry
  - **Cereals**: Corn (Maize), Rice, Wheat
  - **Pulses & Oilseeds**: Soybean, Groundnut (Peanut)
  - **Cash Crops**: Cotton, Sugarcane
  - **Plantation**: Coffee
- **Real-Time Live Web Q&A (`/ask`) & Library Fallback (`/diseases`)**:
  - Natural-language Q&A searches the MySQL knowledge base first and automatically retrieves real-time summaries and source links from **Wikipedia & DuckDuckGo APIs** whenever local matches are missing or partial (with optional `GEMINI_API_KEY` synthesis).
- **Secure Leaf Upload, History & PDF Reports**:
  - Drag-and-drop preview, Pillow binary integrity check, metadata stripping, OpenCV blur/foliage checks, detection history filtering/deletion, and ReportLab PDF export.
- **Role-Based Access Control (RBAC) & Multi-Theme UI**:
  - Guest, User, and Admin roles with PBKDF2-SHA256 hashing, CSRF protection, audit logging, and 3 switchable themes (**Emerald Mist**, **Midnight Forest**, **Golden Harvest**).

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
│   ├── detection.py        # Leaf upload, ML inference, re-analyze, REST API, result
│   ├── history.py          # Detection history, PDF download, record deletion
│   ├── diseases.py         # Searchable disease library, /ask Q&A, /api/ask
│   └── admin.py            # Admin dashboard, users, plants, diseases, logs
├── models/
│   ├── user.py             # Role and User models (PBKDF2-SHA256 hashing)
│   ├── disease.py          # Plant, Disease, DiseaseSymptom, DiseaseTreatment
│   └── detection.py        # UploadedImage, DetectionHistory, Feedback, SystemLog
├── ml/
│   ├── preprocess.py       # 224x224 normalization, OpenCV leaf checks, dataset scan
│   ├── train.py            # MobileNetV2 Keras transfer learning + fine-tuning
│   ├── evaluate.py         # Accuracy, Precision, Recall, F1, Confusion Matrix
│   ├── predict.py          # Multi-ONNX + Keras inference service
│   ├── download_models.py  # Downloads pretrained ONNX models (incl. Banana 344 MB)
│   └── model/              # ONNX weights (plant_disease_mobilenetv2.onnx, cropguard_resnet50.onnx)
├── utils/
│   ├── security.py         # @admin_required, safe redirects, audit logging
│   ├── image_validator.py  # Pillow integrity verification & clean re-encoding
│   ├── pdf_generator.py    # ReportLab PDF diagnostic report builder
│   └── live_research.py    # Real-time Wikipedia/DuckDuckGo + MySQL Q&A service
├── templates/              # Bootstrap 5 responsive Jinja2 templates
├── static/                 # Multi-theme CSS & drag-and-drop JavaScript
├── database/
│   ├── schema.sql          # MySQL DDL for all 10 tables
│   ├── seed.sql            # SQL seed for roles & initial crops
│   ├── seed_data.py        # Idempotent Python seeder (22 crops, 67 classes + accounts)
│   ├── extended_crops.py   # Extended crop & disease profiles
│   └── init_db.py          # Automated MySQL DB creation & seeding script
├── tests/
│   └── test_app.py         # Pytest functional test suite (10 tests)
└── docs/
    ├── project_report.md   # 21-chapter academic project report
    ├── architecture.md     # System & ML architecture specification
    └── testing.md          # Test plan & verification record
```

---

## How Anyone Can Clone & Run This Project

### 1. Prerequisites
- **Git**
- **Python 3.11 or 3.12** (64-bit)
- **MySQL / MariaDB** (e.g. **XAMPP Control Panel** running on `127.0.0.1:3306`)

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
```powershell
copy .env.example .env      # Windows
# cp .env.example .env      # macOS / Linux
```
Adjust `DB_HOST`, `DB_USER`, `DB_PASSWORD`, and `SECRET_KEY` in `.env` if your MySQL setup differs from XAMPP defaults (`root` with empty password).

### 5. Start MySQL & Initialize the Database
Start **MySQL** (in XAMPP Control Panel), then run:
```powershell
.\.venv\Scripts\python.exe database\init_db.py
```
This creates `plant_disease_detection`, all **10 tables**, default accounts, and **22 crops / 67 disease profiles**.

### 6. Download Optional Large Banana ONNX Model
The core PlantVillage Dual-CNN ONNX weights (`plant_disease_mobilenetv2.onnx` and `cropguard_resnet50.onnx`) are already included in `ml/model/`. To also enable the dedicated Banana leaf classifier (`344 MB`, excluded from Git due to GitHub's 100 MB limit), run:
```powershell
.\.venv\Scripts\python.exe ml\download_models.py
```

*(Optional)* To train your own Keras model from scratch on the PlantVillage dataset, place class folders in `ml/dataset/` and run:
```powershell
.\.venv\Scripts\python.exe ml\train.py --epochs 12 --fine-tune-epochs 5
.\.venv\Scripts\python.exe ml\evaluate.py
```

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
