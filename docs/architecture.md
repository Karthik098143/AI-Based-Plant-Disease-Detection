# System & Machine Learning Architecture

## 1. Layered Application Architecture

```mermaid
flowchart TB
    Client["Client Browser (Desktop / Tablet / Mobile)<br/>HTML5, Bootstrap 5, Chart.js, Font Awesome"]
    FlaskApp["Flask Web & REST API Tier (app.py + Blueprints)"]
    Security["Security Layer<br/>Flask-Login, CSRFProtect, PBKDF2-SHA256, RBAC"]
    ML["ML Inference Tier (ml/predict.py)<br/>OpenCV Heuristics + Multi-ONNX Ensemble (MobileNetV2 + ResNet50 + Banana)"]
    QA["Real-Time Web Q&A (utils/live_research.py)<br/>MySQL Search + Wikipedia/DuckDuckGo Live APIs"]
    PDF["ReportLab PDF Engine (utils/pdf_generator.py)"]
    DB[("MySQL 8 / MariaDB<br/>plant_disease_detection (10 Tables)")]
    FS[("Local Storage<br/>uploads/ & reports/ & ml/model/")]

    Client <-->|HTTPS / HTTP + CSRF| FlaskApp
    FlaskApp --- Security
    FlaskApp --> ML
    FlaskApp --> QA
    FlaskApp --> PDF
    FlaskApp <-->|SQLAlchemy ORM + PyMySQL| DB
    ML --> FS
    PDF --> FS
```

## 2. Database Entity-Relationship Design

The `plant_disease_detection` MySQL database uses 10 normalized InnoDB tables with foreign-key constraints and indexes:

```mermaid
erDiagram
    ROLES ||--o{ USERS : assigns
    USERS ||--o{ UPLOADED_IMAGES : uploads
    USERS ||--o{ DETECTION_HISTORY : owns
    USERS ||--o{ FEEDBACK : submits
    USERS ||--o{ SYSTEM_LOGS : generates
    PLANTS ||--o{ DISEASES : categorizes
    PLANTS ||--o{ DETECTION_HISTORY : matched_to
    DISEASES ||--o{ DISEASE_SYMPTOMS : has
    DISEASES ||--o{ DISEASE_TREATMENTS : recommends
    DISEASES ||--o{ DETECTION_HISTORY : diagnosed_as
    UPLOADED_IMAGES ||--o{ DETECTION_HISTORY : analyzed_in
    DETECTION_HISTORY ||--o{ FEEDBACK : receives
```

## 3. MobileNetV2 Transfer Learning Pipeline

1. **Input Layer**: `224 × 224 × 3` RGB tensor normalized to `[-1, 1]` via `mobilenet_v2.preprocess_input`.
2. **Data Augmentation (Training Only)**: `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.12)`, `RandomZoom(0.12)`, `RandomContrast(0.10)`.
3. **Feature Extractor**: `MobileNetV2(include_top=False, weights="imagenet")` using inverted residual blocks and depthwise separable convolutions.
4. **Classification Head**:
   - `GlobalAveragePooling2D()`
   - `BatchNormalization()`
   - `Dropout(0.35)`
   - `Dense(256, activation="relu")`
   - `Dropout(0.25)`
   - `Dense(num_classes, activation="softmax")`
5. **Two-Phase Training**:
   - *Phase 1*: Frozen MobileNetV2 backbone (`Adam(1e-3)`), `EarlyStopping` + `ReduceLROnPlateau` + `ModelCheckpoint`.
   - *Phase 2*: Top 30 MobileNetV2 layers unfrozen (`Adam(1e-5)`) for domain fine-tuning.
6. **Confidence Guardrails**:
   - Confidence `< 0.35` or low OpenCV foliage signal (`foliage_ratio < 0.08` with confidence `< 0.70`) → flagged as **Unsupported**.
   - Confidence `< 0.60` → flagged as **Low Confidence** with agricultural expert consultation advisory.
