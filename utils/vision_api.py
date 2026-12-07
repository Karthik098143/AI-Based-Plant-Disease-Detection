"""Unified OpenAI / OpenRouter / Groq Vision & Agronomy Chat API client."""

import base64
import io
import json
import os
import re
from typing import Dict, List, Optional, Tuple

from PIL import Image
import requests

from ml.preprocess import parse_class_label


PROVIDER_DEFAULTS: Dict[str, Tuple[str, str, List[str]]] = {
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        "google/gemini-2.0-flash-001",
        [
            "google/gemini-2.0-flash-001",
            "openai/gpt-4o-mini",
            "meta-llama/llama-4-scout:free",
            "qwen/qwen2.5-vl-72b-instruct:free",
        ],
    ),
    "groq": (
        "https://api.groq.com/openai/v1/chat/completions",
        "qwen/qwen3.8-27b",
        ["qwen/qwen3.8-27b"],
    ),
    "openai": (
        "https://api.openai.com/v1/chat/completions",
        "gpt-4o-mini",
        ["gpt-4o-mini", "gpt-4o"],
    ),
}


def detect_vision_provider(api_key: str, base_url: str = "") -> str:
    """Infer API provider cleanly from API key prefix or explicit base URL."""
    url_low = (base_url or "").lower()
    key = (api_key or "").strip()
    if "openrouter" in url_low or key.startswith("sk-or-"):
        return "openrouter"
    if "groq" in url_low or key.startswith("gsk_"):
        return "groq"
    return "openai"


def resolve_vision_endpoint(
    api_key: str, base_url: str = "", model: str = ""
) -> Tuple[str, str, List[str]]:
    """Return (provider_name, chat_completions_url, candidate_models_list)."""
    provider = detect_vision_provider(api_key, base_url)
    default_url, default_model, fallbacks = PROVIDER_DEFAULTS[provider]

    clean_url = (base_url or "").strip().rstrip("/")
    if clean_url:
        endpoint = clean_url if clean_url.endswith("/chat/completions") else f"{clean_url}/chat/completions"
    else:
        endpoint = default_url

    clean_model = (model or "").strip()
    candidates = [clean_model] if clean_model else list(fallbacks)
    if default_model not in candidates:
        candidates.append(default_model)
    return provider, endpoint, candidates


def _encode_image_data_url(image_path: str, max_side: int = 512) -> str:
    """Load, downscale, and encode leaf photo cleanly as JPEG base64 data URL."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_object(raw_text: str) -> Optional[dict]:
    """Extract JSON payload robustly even if wrapped in think/markdown code fences."""
    txt = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
    if not txt:
        return None
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL)
    if fence_match:
        txt = fence_match.group(1).strip()
    else:
        brace_match = re.search(r"(\{.*\})", txt, flags=re.DOTALL)
        if brace_match:
            txt = brace_match.group(1).strip()
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def match_vision_output_to_db_label(
    plant_name: str,
    disease_name: str,
    is_healthy: bool,
    available_labels: List[str],
) -> str:
    """Map Vision API plant+disease output to an exact MySQL Disease class_label when present."""
    if not available_labels:
        return ""

    clean_p = (plant_name or "").strip().lower()
    clean_d = (disease_name or "").strip().lower()
    plant_candidates = [
        lbl
        for lbl in available_labels
        if parse_class_label(lbl)[0].lower() == clean_p
        or (clean_p and clean_p in parse_class_label(lbl)[0].lower())
    ]
    if not plant_candidates:
        return ""

    if is_healthy:
        healthy_lbl = next((l for l in plant_candidates if "healthy" in l.lower()), "")
        if healthy_lbl:
            return healthy_lbl

    # Score disease token overlap for non-healthy matches
    dis_tokens = {w for w in re.findall(r"[a-z]+", clean_d) if len(w) >= 3 and w not in {clean_p, "leaf", "disease"}}
    best_lbl = ""
    best_overlap = 0
    for lbl in plant_candidates:
        if "healthy" in lbl.lower() and not is_healthy:
            continue
        lbl_tokens = set(re.findall(r"[a-z]+", parse_class_label(lbl)[1].lower()))
        overlap = len(dis_tokens & lbl_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_lbl = lbl

    if best_lbl and best_overlap >= 1:
        return best_lbl
    if not is_healthy:
        non_healthy = [l for l in plant_candidates if "healthy" not in l.lower()]
        return non_healthy[0] if non_healthy else ""
    return ""


def _post_chat_completion_with_status(
    endpoint: str,
    api_key: str,
    provider: str,
    model_name: str,
    messages: list,
    timeout: float = 20.0,
) -> Tuple[Optional[str], Optional[str]]:
    """Execute one OpenAI-compatible Chat Completions call and return (text, error_detail)."""
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = "http://127.0.0.1:5000"
        headers["X-Title"] = "AgroVision AI Plant Disease Detection"

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.15,
        "max_tokens": 1400,
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    if resp.status_code != 200:
        err_code = ""
        try:
            err_obj = resp.json().get("error") or {}
            err_code = err_obj.get("code") or err_obj.get("type") or ""
        except Exception:
            err_code = ""
        detail = f"HTTP {resp.status_code}" + (f" ({err_code})" if err_code else "")
        return None, detail
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return None, "Empty API response"
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        text = "".join(part.get("text", "") for part in content if isinstance(part, dict)).strip()
    else:
        text = str(content).strip()
    return text, None


def _post_chat_completion(
    endpoint: str,
    api_key: str,
    provider: str,
    model_name: str,
    messages: list,
    timeout: float = 20.0,
) -> Optional[str]:
    """Execute one OpenAI-compatible Chat Completions call cleanly."""
    text, _ = _post_chat_completion_with_status(
        endpoint=endpoint,
        api_key=api_key,
        provider=provider,
        model_name=model_name,
        messages=messages,
        timeout=timeout,
    )
    return text


def analyze_leaf_with_vision_api_detailed(
    image_path: str,
    api_key: str,
    base_url: str = "",
    model: str = "",
    selected_crop: str = "",
    available_labels: Optional[List[str]] = None,
    timeout: float = 22.0,
) -> Tuple[Optional[dict], Optional[str]]:
    """Analyze any leaf image using OpenAI/OpenRouter/Groq Vision API and return (result, error_note)."""
    clean_key = (api_key or "").strip()
    if not clean_key or not os.path.isfile(image_path):
        return None, None

    provider, endpoint, model_candidates = resolve_vision_endpoint(clean_key, base_url, model)
    data_url = _encode_image_data_url(image_path)

    crop_hint = f" The user indicated the plant species may be '{selected_crop}'." if selected_crop else ""
    system_prompt = (
        "You are an expert plant pathologist and botanist. Inspect the leaf/plant image carefully and respond "
        "ONLY with a single compact valid JSON object containing these exact keys: "
        '{"is_plant_leaf": true/false, "plant_name": "Common English name of plant or tree", '
        '"scientific_name": "Botanical binomial name", "disease_name": "Specific disease or Healthy <Plant>", '
        '"scientific_pathogen": "Pathogen scientific name or empty string", '
        '"disease_category": "Fungal|Bacterial|Viral|Oomycete|Pest / Mite|Nutrient Deficiency|Healthy", '
        '"is_healthy": true/false, "severity": "None|Low|Moderate|High|Critical", "confidence": 0.0_to_1.0, '
        '"description": "1-2 concise sentences describing spots/lesions and etiology", '
        '"symptoms": ["short symptom 1", "short symptom 2", "short symptom 3"], '
        '"causes": ["short cause 1", "short cause 2"], '
        '"impact": "1 short sentence on plant vigor and yield impact", '
        '"care_steps": ["action 1", "action 2"], '
        '"prevention": ["prevention 1", "prevention 2"]}.'
        + crop_hint
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": system_prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]

    parsed = None
    used_model = ""
    last_error = None
    for candidate_model in model_candidates:
        try:
            raw_reply, err_detail = _post_chat_completion_with_status(
                endpoint=endpoint,
                api_key=clean_key,
                provider=provider,
                model_name=candidate_model,
                messages=messages,
                timeout=timeout,
            )
            if err_detail:
                last_error = f"{provider.upper()} API {err_detail}"
                continue
            obj = _extract_json_object(raw_reply or "")
            if obj and obj.get("plant_name"):
                parsed = obj
                used_model = candidate_model
                break
        except requests.RequestException as exc:
            last_error = f"{provider.upper()} API network timeout/error ({type(exc).__name__})"
            continue

    if not parsed:
        return None, last_error

    is_leaf = bool(parsed.get("is_plant_leaf", True))
    plant_name = str(parsed.get("plant_name", "Unknown Plant")).strip()
    scientific_name = str(parsed.get("scientific_name", "")).strip()
    disease_name = str(parsed.get("disease_name", "Foliar Condition")).strip()
    is_healthy = bool(parsed.get("is_healthy", "healthy" in disease_name.lower()))

    try:
        conf = max(0.05, min(0.99, float(parsed.get("confidence", 0.85))))
    except (TypeError, ValueError):
        conf = 0.85

    matched_db_label = ""
    if is_leaf:
        matched_db_label = match_vision_output_to_db_label(
            plant_name=plant_name,
            disease_name=disease_name,
            is_healthy=is_healthy,
            available_labels=available_labels or [],
        )

    slug_p = re.sub(r"[^A-Za-z0-9]+", "_", plant_name).strip("_") or "Plant"
    slug_d = re.sub(r"[^A-Za-z0-9]+", "_", disease_name).strip("_") or "Condition"
    class_label = matched_db_label or f"{slug_p}___{slug_d}"

    return {
        "provider": provider.upper(),
        "model": used_model,
        "is_plant_leaf": is_leaf,
        "plant_name": plant_name,
        "scientific_name": scientific_name,
        "disease_name": disease_name,
        "scientific_pathogen": str(parsed.get("scientific_pathogen", "")).strip(),
        "disease_category": str(parsed.get("disease_category", "Healthy" if is_healthy else "Fungal")).strip(),
        "is_healthy": is_healthy,
        "severity": str(parsed.get("severity", "None" if is_healthy else "Moderate")).strip(),
        "confidence": round(conf, 4),
        "class_label": class_label,
        "matched_db": bool(matched_db_label),
        "description": str(parsed.get("description", "")).strip(),
        "symptoms": [str(s).strip() for s in (parsed.get("symptoms") or []) if str(s).strip()][:5],
        "causes": [str(c).strip() for c in (parsed.get("causes") or []) if str(c).strip()][:5],
        "impact": str(parsed.get("impact", "")).strip(),
        "care_steps": [str(s).strip() for s in (parsed.get("care_steps") or []) if str(s).strip()][:5],
        "prevention": [str(p).strip() for p in (parsed.get("prevention") or []) if str(p).strip()][:5],
    }, None


def analyze_leaf_with_vision_api(
    image_path: str,
    api_key: str,
    base_url: str = "",
    model: str = "",
    selected_crop: str = "",
    available_labels: Optional[List[str]] = None,
    timeout: float = 22.0,
) -> Optional[dict]:
    """Analyze any uploaded plant or tree leaf image using OpenAI/OpenRouter/Groq Vision API."""
    result, _ = analyze_leaf_with_vision_api_detailed(
        image_path=image_path,
        api_key=api_key,
        base_url=base_url,
        model=model,
        selected_crop=selected_crop,
        available_labels=available_labels,
        timeout=timeout,
    )
    return result


def ask_vision_chat_text(
    question: str,
    context_text: str,
    api_key: str,
    base_url: str = "",
    model: str = "",
    timeout: float = 12.0,
) -> Optional[str]:
    """Answer an agronomic text Q&A query via OpenAI/OpenRouter/Groq when an API key is configured."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return None

    provider, endpoint, model_candidates = resolve_vision_endpoint(clean_key, base_url, model)
    if provider == "groq" and not (model or "").strip():
        model_candidates = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
    prompt = (
        "You are an agricultural plant pathology assistant for AgroVision AI. "
        "Answer clearly and concisely based on the retrieved context, covering symptoms, causes, and safe preventive care. "
        "Remind the grower to verify chemical applications against local agricultural extension labels.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context_text[:3000]}"
    )
    for candidate_model in model_candidates[:2]:
        try:
            text = _post_chat_completion(
                endpoint=endpoint,
                api_key=clean_key,
                provider=provider,
                model_name=candidate_model,
                messages=[{"role": "user", "content": prompt}],
                timeout=timeout,
            )
            if text:
                return text
        except requests.RequestException:
            continue
    return None


def get_live_vision_config(app_config=None) -> Tuple[str, str, str]:
    """Return (api_key, base_url, model) from app config, env, or live .env when not testing."""
    cfg = app_config or {}
    key = str(cfg.get("VISION_API_KEY") or "").strip()
    base_url = str(cfg.get("VISION_API_BASE_URL") or "").strip()
    model = str(cfg.get("VISION_API_MODEL") or "").strip()
    if key or cfg.get("TESTING"):
        return key, base_url, model

    # Check live .env file so user can save VISION_API_KEY without restarting the server
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.isfile(env_path):
        try:
            from dotenv import dotenv_values

            vals = dotenv_values(env_path)
            key = str(vals.get("VISION_API_KEY") or os.getenv("VISION_API_KEY") or "").strip()
            base_url = base_url or str(vals.get("VISION_API_BASE_URL") or "").strip()
            model = model or str(vals.get("VISION_API_MODEL") or "").strip()
        except Exception:
            pass
    return key, base_url, model
