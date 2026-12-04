# Functional Testing & Verification Documentation

## 1. Test Strategy

Testing covers end-to-end functional flows across authentication, role-based access control, file upload validation, real TensorFlow/Keras inference, MySQL/SQLAlchemy persistence, PDF report generation, detection history management, and administration workflows.

## 2. Automated Test Cases (`tests/test_app.py`)

| Test ID | Module | Scenario Verified | Expected Outcome |
| :--- | :--- | :--- | :--- |
| TC-01 | Knowledge Base | Public homepage & disease library queries | Returns HTTP 200; verifies 7 plants and 29 seeded disease profiles |
| TC-02 | Auth | Registration with weak password | Rejected with minimum 8-char alphanumeric policy message |
| TC-03 | Auth | Valid user registration, login, profile update, logout | Account persisted with PBKDF2-SHA256 hash; session lifecycle succeeds |
| TC-04 | RBAC | Guest access to `/dashboard`, `/detect`, `/history`, `/admin` | Redirected to `/login` (302) |
| TC-05 | RBAC | Standard user access to `/admin/*` | Blocked with HTTP 403 Forbidden and audit log entry |
| TC-06 | Upload Security | Spoofed text file renamed `.jpg` and unsupported `.gif` | Rejected cleanly with `ImageValidationError` |
| TC-07 | ML Setup Mode | Valid image uploaded when no trained `.keras` model exists (`DEMO_MODE=false`) | Returns clear setup guidance instead of faking a prediction |
| TC-08 | ML Inference & API | Real TensorFlow/Keras model saved, `/api/detect` called | Runs preprocessing & `model.predict()`, saves `DetectionHistory` (`is_demo_prediction=False`) |
| TC-09 | Feedback & History | View `/result/<code>`, submit 5-star feedback, filter `/history` | Record & feedback saved and rendered accurately |
| TC-10 | PDF Generation | Request `/history/<code>/report` | Returns valid `application/pdf` payload starting with `%PDF-` |
| TC-11 | Record Deletion | POST `/history/<code>/delete` | Removes DB record, uploaded image file, and cached PDF |
| TC-12 | Admin CRUD | Add plant, toggle user status, add/edit/delete disease | All operations persist cleanly and write `SystemLog` entries |

## 3. Execution Command

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_app.py -v
```
