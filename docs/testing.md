# Functional Testing & Verification Documentation

## 1. Test Strategy

Testing covers end-to-end functional flows across authentication, role-based access control, file upload validation, real TensorFlow/Keras inference, MySQL/SQLAlchemy persistence, PDF report generation, detection history management, and administration workflows.

## 2. Automated Test Cases (`tests/test_app.py`)

| Test ID | Module | Scenario Verified | Expected Outcome |
| :--- | :--- | :--- | :--- |
| TC-01 | Knowledge Base | Public homepage & disease library queries | Returns HTTP 200; verifies 22 crops and 67 seeded disease profiles |
| TC-02 | Auth | Registration with weak password | Rejected with minimum 8-char alphanumeric policy message |
| TC-03 | Auth | Valid user registration, login, profile update, logout | Account persisted with PBKDF2-SHA256 hash; session lifecycle succeeds |
| TC-04 | RBAC | Guest access to `/dashboard`, `/detect`, `/history`, `/admin` | Redirected to `/login` (302) |
| TC-05 | RBAC | Standard user access to `/admin/*` | Blocked with HTTP 403 Forbidden and audit log entry |
| TC-06 | Upload Security | Spoofed text file renamed `.jpg` and unsupported `.gif` | Rejected cleanly with `ImageValidationError` |
| TC-07 | ML Setup Mode | Valid image uploaded when no trained model exists (`DEMO_MODE=false`) | Returns clear setup guidance; explicit Demo Mode opt-in renders `DEMO MODE OUTPUT` |
| TC-08 | Demo & PDF | Detection in `DEMO_MODE=true`, feedback, history, ReportLab PDF, deletion | Saves `DetectionHistory`, streams `%PDF-`, and deletes record cleanly |
| TC-09 | Preprocessing & Gates | `224x224` normalization, OpenCV foliage checks, `0.60`/`0.35` thresholds | Flags low-confidence and unsupported images accurately |
| TC-10 | Admin CRUD | Add plant (`Tea`), toggle user status, add/edit/delete disease | All operations persist cleanly and write `SystemLog` entries |
| TC-11 | Real-Time Q&A | Local Q&A matching & Wikipedia/DuckDuckGo fallback on `/diseases` & `/ask` | Returns local DB matches and live web citations cleanly |
| TC-12 | Real ONNX Inference | Live MobileNetV2 + CropGuard + Banana ONNX inference & `/reanalyze` | Classifies real leaf images (`is_demo_prediction=False`) with top-3 probabilities |

## 3. Execution Command

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_app.py -v
```
