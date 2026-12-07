"""Comprehensive functional test suite for AI-Based Plant Disease Detection System."""

import io
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import create_app  # noqa: E402
from config import TestingConfig  # noqa: E402
from database.seed_data import seed_database  # noqa: E402
from models import db  # noqa: E402
from models.disease import Disease, Plant  # noqa: E402
from models.user import User  # noqa: E402


def _make_leaf_image_bytes(color=(38, 138, 52), size=(240, 240), fmt="JPEG") -> io.BytesIO:
    """Create a realistic green leaf-toned test image with texture variance."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    # Add natural texture & leaf-vein pattern so Laplacian blur/variance check passes
    rng = np.random.default_rng(42)
    noise = rng.integers(-18, 19, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    arr[size[1] // 2 - 2 : size[1] // 2 + 2, 20:-20] = (140, 190, 95)

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    buf.seek(0)
    return buf


@pytest.fixture()
def test_env(tmp_path):
    """Create isolated Flask app, SQLite test DB, temp upload/report dirs, and seeded data."""
    class LocalTestConfig(TestingConfig):
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        REPORT_FOLDER = str(tmp_path / "reports")
        MODEL_DIR = str(tmp_path / "model")
        MODEL_PATH = str(tmp_path / "model" / "plant_disease_mobilenetv2.keras")
        CLASS_INDEX_PATH = str(tmp_path / "model" / "class_indices.json")
        ONNX_MODEL_PATH = str(tmp_path / "model" / "plant_disease_mobilenetv2.onnx")
        ONNX_CONFIG_PATH = str(tmp_path / "model" / "onnx_config.json")
        METRICS_PATH = str(tmp_path / "model" / "evaluation_metrics.json")
        DEMO_MODE = False

    app = create_app(LocalTestConfig)
    with app.app_context():
        db.create_all()
        seed_database()
        yield app, tmp_path
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(test_env):
    app, _ = test_env
    return app.test_client()


def _login(client, email, password):
    return client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def test_seed_data_and_public_pages(client):
    """Verify guest pages render and database seeded 54 plants/trees and 133 disease profiles."""
    res = client.get("/")
    assert res.status_code == 200
    assert b"AI-Based Plant Disease Detection System" in res.data
    assert b"Tomato" in res.data
    assert b"Rice" in res.data
    assert b"Wheat" in res.data
    assert b"Neem" in res.data
    assert b"Coconut" in res.data
    assert b"Rose" in res.data

    res_lib = client.get("/diseases")
    assert res_lib.status_code == 200
    assert b"Tomato Early Blight" in res_lib.data
    assert b"Rice Leaf Blast" in res_lib.data
    assert b"Rose Black Spot" in res_lib.data

    res_cat = client.get("/diseases?crop_category=Cereal")
    assert res_cat.status_code == 200
    assert b"Wheat Leaf (Brown) Rust" in res_cat.data

    res_tree = client.get("/diseases?crop_category=Tree")
    assert res_tree.status_code == 200
    assert b"Oak Powdery Mildew" in res_tree.data

    res_api = client.get("/api/diseases?plant=Potato")
    assert res_api.status_code == 200
    payload = res_api.get_json()
    assert payload["count"] == 3

    res_all_api = client.get("/api/diseases")
    assert res_all_api.status_code == 200
    assert res_all_api.get_json()["count"] == 133


def test_registration_login_logout_and_profile(client, test_env):
    """Test user registration, validation, login, profile update, and logout."""
    # Weak password rejected
    res_weak = client.post(
        "/register",
        data={
            "full_name": "Test Farmer",
            "email": "newfarmer@example.com",
            "password": "short",
            "confirm_password": "short",
        },
        follow_redirects=True,
    )
    assert b"at least 8 characters" in res_weak.data

    # Valid registration
    res_reg = client.post(
        "/register",
        data={
            "full_name": "Priya Grower",
            "email": "priya@example.com",
            "phone": "+91-9000011111",
            "location": "Salem, TN",
            "password": "StrongPass123",
            "confirm_password": "StrongPass123",
        },
        follow_redirects=True,
    )
    assert res_reg.status_code == 200
    assert b"Registration successful" in res_reg.data

    # Login
    res_login = _login(client, "priya@example.com", "StrongPass123")
    assert res_login.status_code == 200
    assert b"Welcome back, Priya Grower" in res_login.data

    # Update profile
    res_prof = client.post(
        "/profile",
        data={
            "form_action": "update_profile",
            "full_name": "Priya S.",
            "phone": "+91-9000022222",
            "location": "Erode, TN",
        },
        follow_redirects=True,
    )
    assert b"Profile details updated" in res_prof.data

    # Logout
    res_out = client.post("/logout", follow_redirects=True)
    assert b"signed out safely" in res_out.data


def test_role_based_access_control(client):
    """Verify guest and regular user cannot access admin or protected routes."""
    # Guest redirected from protected routes
    assert client.get("/dashboard").status_code == 302
    assert client.get("/detect").status_code == 302
    assert client.get("/history").status_code == 302
    assert client.get("/admin/").status_code == 302

    # Regular user receives 403 on admin routes
    _login(client, "user@agrovision.local", "Farmer@123")
    assert client.get("/admin/").status_code == 403
    assert client.get("/admin/users").status_code == 403


def test_invalid_image_rejection_and_setup_mode(client):
    """Verify invalid uploads are rejected and untrained model shows setup warning."""
    _login(client, "user@agrovision.local", "Farmer@123")

    # Spoofed text file with .jpg extension
    fake_img = (io.BytesIO(b"not really an image payload"), "fake_leaf.jpg")
    res_fake = client.post(
        "/detect",
        data={"leaf_image": fake_img},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"corrupted or not a valid image" in res_fake.data

    # Unsupported extension (.gif)
    gif_buf = _make_leaf_image_bytes(fmt="GIF")
    res_gif = client.post(
        "/detect",
        data={"leaf_image": (gif_buf, "leaf.gif")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Unsupported file format" in res_gif.data

    # Valid image when model is not trained and DEMO_MODE=false (without opt-in)
    jpg_buf = _make_leaf_image_bytes(fmt="JPEG")
    res_valid = client.post(
        "/detect",
        data={"leaf_image": (jpg_buf, "tomato_leaf.jpg")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Trained MobileNetV2 model weights were not found" in res_valid.data

    # Valid image with explicit UI Demo Mode opt-in checkbox
    jpg_buf2 = _make_leaf_image_bytes(fmt="JPEG")
    res_demo_opt = client.post(
        "/detect",
        data={"leaf_image": (jpg_buf2, "tomato_leaf.jpg"), "use_demo_mode": "1"},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert res_demo_opt.status_code == 200
    assert b"DEMO MODE OUTPUT" in res_demo_opt.data


def test_demo_mode_detection_history_pdf_and_delete(client, test_env):
    """Test leaf detection in explicit DEMO_MODE, result view, feedback, history, PDF report, and delete."""
    app, _ = test_env
    app.config["DEMO_MODE"] = True

    _login(client, "user@agrovision.local", "Farmer@123")

    # Run REST API detection in explicit DEMO_MODE
    jpg_buf = _make_leaf_image_bytes(fmt="JPEG")
    res_api = client.post(
        "/api/detect",
        data={"leaf_image": (jpg_buf, "sample_tomato.jpg")},
        content_type="multipart/form-data",
    )
    assert res_api.status_code == 200
    data = res_api.get_json()
    assert data["ok"] is True
    assert data["is_demo_prediction"] is True
    det_code = data["detection_code"]

    # View result page and verify explicit demo warning + confidence + knowledge sections
    res_result = client.get(f"/result/{det_code}")
    assert res_result.status_code == 200
    assert det_code.encode() in res_result.data
    assert b"DEMO MODE OUTPUT" in res_result.data
    assert b"When to Consult an Agricultural Expert" in res_result.data

    # Submit feedback
    res_fb = client.post(
        f"/result/{det_code}/feedback",
        data={"rating": "5", "is_accurate": "yes", "comments": "Accurate screening."},
        follow_redirects=True,
    )
    assert b"Thank you! Your feedback" in res_fb.data

    # View history and filter
    res_hist = client.get("/history")
    assert res_hist.status_code == 200
    assert det_code.encode() in res_hist.data

    # Download PDF report and verify PDF magic header
    res_pdf = client.get(f"/history/{det_code}/report")
    assert res_pdf.status_code == 200
    assert res_pdf.mimetype == "application/pdf"
    assert res_pdf.data.startswith(b"%PDF-")

    # Delete history record
    res_del = client.post(f"/history/{det_code}/delete", follow_redirects=True)
    assert res_del.status_code == 200
    assert b"has been deleted" in res_del.data


def test_preprocessing_and_confidence_thresholds(tmp_path):
    """Verify 224x224 MobileNetV2 preprocessing, OpenCV leaf checks, and confidence thresholds."""
    from ml.preprocess import check_leaf_visual_heuristics, preprocess_image_for_mobilenet
    from ml.predict import PlantDiseasePredictor

    img_path = tmp_path / "leaf.jpg"
    img_path.write_bytes(_make_leaf_image_bytes(fmt="JPEG").getvalue())

    tensor = preprocess_image_for_mobilenet(str(img_path))
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= -1.0 and float(tensor.max()) <= 1.0

    heuristics = check_leaf_visual_heuristics(str(img_path))
    assert heuristics["valid"] is True
    assert heuristics["foliage_ratio"] > 0.5

    # Test confidence gate thresholds using an injected Keras-compatible predictor interface
    model_file = tmp_path / "dummy.keras"
    class_file = tmp_path / "classes.json"
    model_file.write_bytes(b"placeholder")
    class_file.write_text(json.dumps({"0": "Tomato___Early_blight", "1": "Tomato___healthy"}))

    class StubModel:
        def __init__(self, probs):
            self._probs = np.array([probs], dtype=np.float32)

        def predict(self, _x, verbose=0):
            return self._probs

    local_pred = PlantDiseasePredictor()
    local_pred._loaded_model_path = str(model_file)
    local_pred._class_indices = {0: "Tomato___Early_blight", 1: "Tomato___healthy"}

    # High confidence diseased
    local_pred._model = StubModel([0.91, 0.09])
    r_high = local_pred.predict(str(img_path), str(model_file), str(class_file))
    assert r_high.is_demo_prediction is False
    assert r_high.health_status == "Diseased"
    assert r_high.is_low_confidence is False

    # Low confidence (< 0.60, >= 0.35)
    local_pred._model = StubModel([0.52, 0.48])
    r_low = local_pred.predict(str(img_path), str(model_file), str(class_file))
    assert r_low.is_low_confidence is True
    assert r_low.is_unsupported is False

    # Unsupported (< 0.35)
    local_pred._model = StubModel([0.25, 0.75])
    local_pred._class_indices = {0: "Tomato___Early_blight", 1: "Potato___healthy"}
    local_pred._model = StubModel([0.20, 0.20])
    r_unsup = local_pred.predict(str(img_path), str(model_file), str(class_file))
    assert r_unsup.is_unsupported is True
    assert r_unsup.health_status == "Unsupported"


def test_admin_operations(client, test_env):
    """Test admin dashboard, user status toggle, adding plant, and adding/editing/deleting disease."""
    app, _ = test_env
    _login(client, "admin@agrovision.local", "Admin@123")

    assert client.get("/admin/").status_code == 200
    assert client.get("/admin/users").status_code == 200
    assert client.get("/admin/detections").status_code == 200
    assert client.get("/admin/logs").status_code == 200

    # Add a new plant
    res_plant = client.post(
        "/admin/plants",
        data={
            "name": "Tea",
            "scientific_name": "Camellia sinensis",
            "category": "Plantation",
            "description": "Perennial plantation beverage crop.",
        },
        follow_redirects=True,
    )
    assert b"Tea" in res_plant.data

    with app.app_context():
        tea = Plant.query.filter_by(name="Tea").first()
        assert tea is not None
        tea_id = tea.id
        demo_user = User.query.filter_by(email="user@agrovision.local").first()
        demo_user_id = demo_user.id

    # Toggle user active status
    res_toggle = client.post(f"/admin/users/{demo_user_id}/toggle-status", follow_redirects=True)
    assert b"deactivated" in res_toggle.data
    res_toggle_back = client.post(f"/admin/users/{demo_user_id}/toggle-status", follow_redirects=True)
    assert b"activated" in res_toggle_back.data

    # Add and edit disease
    res_dis = client.post(
        "/admin/diseases",
        data={
            "plant_id": str(tea_id),
            "class_label": "Tea___Blister_blight",
            "name": "Tea Blister Blight",
            "scientific_name": "Exobasidium vexans",
            "disease_category": "Fungal",
            "severity_level": "High",
            "description": "Translucent blister spots on young tea shoots.",
        },
        follow_redirects=True,
    )
    assert b"Tea Blister Blight" in res_dis.data

    with app.app_context():
        tb = Disease.query.filter_by(class_label="Tea___Blister_blight").first()
        assert tb is not None
        tb_id = tb.id

    res_edit = client.post(
        f"/admin/diseases/{tb_id}/edit",
        data={
            "plant_id": str(tea_id),
            "name": "Tea Shoot Blister Blight",
            "scientific_name": "Exobasidium vexans",
            "disease_category": "Fungal",
            "severity_level": "Critical",
            "description": "Updated blister spot description.",
            "causes": "Fungal basidiospores.",
            "prevention": "Shade regulation.",
            "agricultural_practices": "Regular plucking.",
            "expert_consultation_advice": "Consult plantation agronomist.",
        },
        follow_redirects=True,
    )
    assert b"Tea Shoot Blister Blight" in res_edit.data

    res_del = client.post(f"/admin/diseases/{tb_id}/delete", follow_redirects=True)
    assert b"Deleted disease" in res_del.data


def test_realtime_qa_and_library_web_fallback(client, monkeypatch):
    """Test local Q&A matching and automatic real-time web collection when local DB has no match."""
    # 1. Natural-language question matching local DB
    res_local = client.get("/api/ask?q=How+to+prevent+rice+leaf+blast")
    assert res_local.status_code == 200
    payload_local = res_local.get_json()
    assert payload_local["ok"] is True
    assert len(payload_local["local_matches"]) >= 1
    assert any("Rice" in m["plant"] for m in payload_local["local_matches"])

    # 2. Mock external Wikipedia API response for an uncatalogued crop query
    class FakeResp:
        def __init__(self, status_code, json_data):
            self.status_code = status_code
            self._json = json_data

        def json(self):
            return self._json

    def fake_get(url, params=None, headers=None, timeout=5.0):
        if "w/api.php" in url:
            return FakeResp(200, {"query": {"search": [{"title": "Cardamom mosaic"}]}})
        if "page/summary" in url:
            return FakeResp(
                200,
                {
                    "title": "Cardamom mosaic",
                    "extract": "Cardamom mosaic virus (Katte disease) causes chlorotic mottling across Elettaria cardamomum foliage.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Cardamom"}},
                },
            )
        return FakeResp(404, {})

    import utils.live_research as lr
    monkeypatch.setattr(lr.requests, "get", fake_get)

    # /diseases?q=... automatic fallback for uncatalogued species
    res_lib = client.get("/diseases?q=cardamom+katte+virus")
    assert res_lib.status_code == 200
    assert b"Real-Time Web Collection" in res_lib.data
    assert b"Cardamom mosaic" in res_lib.data

    # /ask interactive Q&A page with real-time web lookup
    res_ask = client.post("/ask", data={"q": "What causes cardamom katte virus?", "include_web": "1"}, follow_redirects=True)
    assert res_ask.status_code == 200
    assert b"Cardamom mosaic" in res_ask.data
    assert b"Wikipedia Live API" in res_ask.data


def test_real_onnx_mobilenetv2_inference(client, test_env):
    """Run real ONNX Runtime MobileNetV2 PlantVillage inference when model.onnx is installed."""
    from config import Config

    if not os.path.isfile(Config.ONNX_MODEL_PATH):
        pytest.skip("ONNX model file not present")

    app, _ = test_env
    app.config["ONNX_MODEL_PATH"] = Config.ONNX_MODEL_PATH
    app.config["ONNX_CONFIG_PATH"] = Config.ONNX_CONFIG_PATH
    app.config["DEMO_MODE"] = False

    _login(client, "user@agrovision.local", "Farmer@123")
    jpg_buf = _make_leaf_image_bytes(fmt="JPEG")
    res = client.post(
        "/api/detect",
        data={"leaf_image": (jpg_buf, "leaf.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert data["is_demo_prediction"] is False
    assert data["confidence_percent"] > 0
    assert len(data["top_predictions"]) == 3


def test_banana_crop_selected_and_reanalyze(client, test_env):
    """Verify crop-specific Banana ONNX inference and result re-analysis endpoint."""
    from config import Config

    if not os.path.isfile(Config.BANANA_ONNX_PATH):
        pytest.skip("Banana ONNX model not present")

    app, _ = test_env
    app.config["ONNX_MODEL_PATH"] = Config.ONNX_MODEL_PATH
    app.config["CROPGUARD_ONNX_PATH"] = Config.CROPGUARD_ONNX_PATH
    app.config["BANANA_ONNX_PATH"] = Config.BANANA_ONNX_PATH
    app.config["BANANA_CLASSES_PATH"] = Config.BANANA_CLASSES_PATH
    app.config["DEMO_MODE"] = False

    _login(client, "user@agrovision.local", "Farmer@123")
    jpg_buf = _make_leaf_image_bytes(fmt="JPEG")
    res = client.post(
        "/api/detect",
        data={"leaf_image": (jpg_buf, "banana_leaf.jpg"), "selected_crop": "Banana"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["plant"] == "Banana"
    assert data["is_demo_prediction"] is False
    code = data["detection_code"]

    # Also test re-analyze route on the saved record
    res_re = client.post(
        f"/result/{code}/reanalyze",
        data={"selected_crop": "Banana"},
        follow_redirects=True,
    )
    assert res_re.status_code == 200
    assert b"Updated diagnosis using Banana classifier" in res_re.data


def test_visual_pathology_analyzer_for_chlorosis_and_necrosis(tmp_path):
    """Verify pixel-level OpenCV visual analyzer detects chlorosis, necrosis, and green tissue."""
    from ml.preprocess import analyze_leaf_visual_pathology

    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :] = (40, 145, 50)            # Green leaf tissue
    arr[30:170, 30:170] = (230, 215, 45) # Yellow chlorosis
    arr[70:140, 70:140] = (85, 55, 30)   # Brown necrotic patch (~9.8%)
    img_path = tmp_path / "chlorosis_leaf.jpg"
    Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG")

    res = analyze_leaf_visual_pathology(str(img_path))
    assert res["metrics"]["green_pct"] > 20.0
    assert res["metrics"]["yellow_pct"] > 15.0
    assert res["metrics"]["brown_pct"] > 5.0
    assert "chlorosis" in res["possible_identification"].lower()
    assert len(res["symptoms"]) >= 3
    assert len(res["causes"]) >= 2


def test_prevention_hub_and_result_playbook(client):
    """Verify /prevention planner and 4-pillar prevention playbook on disease detail pages."""
    res_prev = client.get("/prevention?category=Oomycete")
    assert res_prev.status_code == 200
    assert b"Oomycete Prevention Playbook" in res_prev.data
    assert b"Immediate Actions" in res_prev.data
    assert b"Next-Season Prevention" in res_prev.data

    res_det = client.get("/diseases/1")
    assert res_det.status_code == 200
    assert b"How to Prevent &amp; Control This Condition" in res_det.data
    assert b"Interactive Action Checklist" in res_det.data


def test_visual_morphology_differentiation_and_host_context(tmp_path):
    """Verify different lesion morphologies and plant contexts produce distinct real-time outputs."""
    from ml.preprocess import analyze_leaf_visual_pathology

    # 1. Rose leaf with many discrete small dark spots on green tissue
    arr_spots = np.full((224, 224, 3), (40, 145, 50), dtype=np.uint8)
    for y in range(25, 190, 28):
        for x in range(25, 190, 28):
            arr_spots[y : y + 8, x : x + 8] = (70, 42, 24)
    p_spots = tmp_path / "rose_spots.jpg"
    Image.fromarray(arr_spots, mode="RGB").save(p_spots, format="JPEG")
    res_rose = analyze_leaf_visual_pathology(
        str(p_spots),
        botanical_context={
            "detected_plant": "Rose",
            "detected_species": "Rosa caesia",
            "live_title": "Diplocarpon rosae",
            "live_summary": "Diplocarpon rosae causes black spot disease on rose leaves.",
        },
    )

    # 2. Cucumber leaf with whitish powdery coating
    arr_powdery = np.full((224, 224, 3), (45, 150, 55), dtype=np.uint8)
    arr_powdery[35:155, 35:155] = (218, 220, 215)
    p_powdery = tmp_path / "cucumber_powdery.jpg"
    Image.fromarray(arr_powdery, mode="RGB").save(p_powdery, format="JPEG")
    res_cuc = analyze_leaf_visual_pathology(
        str(p_powdery),
        botanical_context={"detected_plant": "Cucumber", "detected_species": "Cucumis sativus"},
    )

    assert res_rose["syndrome"] != res_cuc["syndrome"]
    assert res_cuc["syndrome"] == "powdery mildew"
    assert "rose" in res_rose["description"].lower()
    assert "cucumber" in res_cuc["description"].lower()
    assert "diplocarpon" in res_rose["description"].lower()


def test_webp_upload_and_data_uri_and_url_ssrf_guard(client, test_env):
    """Verify WebP uploads, pasted base64 data:image URIs, and SSRF protection on /api/fetch-web-image."""
    import base64

    app, _ = test_env
    app.config["DEMO_MODE"] = True
    _login(client, "user@agrovision.local", "Farmer@123")

    # 1. WebP image upload
    webp_buf = _make_leaf_image_bytes(fmt="WEBP")
    res_webp = client.post(
        "/api/detect",
        data={"leaf_image": (webp_buf, "google_leaf.webp")},
        content_type="multipart/form-data",
    )
    assert res_webp.status_code == 200
    assert res_webp.get_json()["ok"] is True

    # 2. Pasted base64 data:image URI via /api/fetch-web-image & /api/detect
    png_bytes = _make_leaf_image_bytes(fmt="PNG").getvalue()
    data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    res_fetch = client.post("/api/fetch-web-image", json={"url": data_uri})
    assert res_fetch.status_code == 200
    fetched = res_fetch.get_json()
    assert fetched["ok"] is True
    assert fetched["data_url"].startswith("data:image/png;base64,")

    res_uri_detect = client.post("/api/detect", data={"image_url": data_uri})
    assert res_uri_detect.status_code == 200
    assert res_uri_detect.get_json()["ok"] is True

    # 3. SSRF private/loopback URL rejection
    res_ssrf = client.post(
        "/api/fetch-web-image", json={"url": "http://127.0.0.1:5000/static/css/style.css"}
    )
    assert res_ssrf.status_code == 400
    assert res_ssrf.get_json()["ok"] is False


def test_vision_api_openai_openrouter_groq_integration(client, test_env, monkeypatch):
    """Verify Vision API provider resolution, real-time mocked leaf detection, result page, and Q&A chat."""
    import json
    from unittest.mock import MagicMock

    from utils.live_research import answer_plant_question
    from utils.vision_api import resolve_vision_endpoint

    # 1. Verify provider auto-detection from key prefixes
    p_or, url_or, _ = resolve_vision_endpoint("sk-or-v1-abc123")
    p_grq, url_grq, _ = resolve_vision_endpoint("gsk_abc123")
    p_oai, url_oai, _ = resolve_vision_endpoint("sk-proj-abc123")
    assert p_or == "openrouter" and "openrouter.ai" in url_or
    assert p_grq == "groq" and "api.groq.com" in url_grq
    assert p_oai == "openai" and "api.openai.com" in url_oai

    # 2. Mock Vision API response for /api/detect (unseen exotic tree leaf)
    vision_payload = {
        "is_plant_leaf": True,
        "plant_name": "Banyan Tree",
        "scientific_name": "Ficus benghalensis",
        "disease_name": "Cercospora Leaf Spot",
        "scientific_pathogen": "Cercospora fici",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity": "Moderate",
        "confidence": 0.91,
        "description": "Circular dark brown leaf spots surrounded by chlorotic halos.",
        "symptoms": ["Brown circular lesions", "Yellow halo margins"],
        "causes": ["Warm humid foliage wetting", "Fungal spore splash"],
        "impact": "Premature leaf drop under humid monsoon conditions.",
        "care_steps": ["Prune heavily spotted leaves", "Switch to morning basal watering"],
        "prevention": ["Improve canopy airflow", "Clear fallen infected leaf litter"],
    }

    def fake_post(url, headers=None, json=None, timeout=None):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        # Return Vision JSON for image calls and text advice for text Q&A calls
        msgs = (json or {}).get("messages", [])
        first_content = msgs[0].get("content") if msgs else ""
        if isinstance(first_content, list):
            import json as _json

            mock_resp.json.return_value = {
                "choices": [{"message": {"content": _json.dumps(vision_payload)}}]
            }
        else:
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "Groq Advisory: Prune affected Banyan leaves early."}}]
            }
        return mock_resp

    import utils.vision_api as vision_mod

    monkeypatch.setattr(vision_mod.requests, "post", fake_post)

    app, _ = test_env
    app.config["VISION_API_KEY"] = "gsk_test_mock_key_123"
    _login(client, "user@agrovision.local", "Farmer@123")

    res_det = client.post(
        "/api/detect",
        data={"leaf_image": (_make_leaf_image_bytes(), "banyan_spot.jpg")},
        content_type="multipart/form-data",
    )
    assert res_det.status_code == 200
    body = res_det.get_json()
    assert body["ok"] is True
    assert body["plant"] == "Banyan Tree"
    assert body["disease"] == "Cercospora Leaf Spot"
    assert abs(body["confidence"] - 0.91) < 1e-4

    # 3. Verify result page renders the Vision API assessment & prevention plan
    res_page = client.get(body["result_url"])
    assert res_page.status_code == 200
    assert b"GROQ" in res_page.data
    assert b"Cercospora fici" in res_page.data
    assert b"Circular dark brown leaf spots" in res_page.data

    # 4. Verify live Q&A chat uses the configured VISION_API_KEY
    with app.app_context():
        qa = answer_plant_question("How to treat Banyan leaf spot?", force_web=False)
        assert "Groq Advisory" in qa.synthesized_answer

