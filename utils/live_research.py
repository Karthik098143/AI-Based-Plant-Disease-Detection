"""Real-time agricultural knowledge lookup combining MySQL database and live web sources."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
import re
import time
from typing import Dict, List, Optional, Tuple
import requests

from ml.preprocess import analyze_leaf_visual_pathology
from models.disease import Disease, Plant

_LIVE_PATHOLOGY_CACHE: Dict[str, Tuple[float, Optional[dict]]] = {}
_ONLINE_AGRONOMY_CACHE: Dict[str, Tuple[float, Optional[dict]]] = {}
_LIVE_CACHE_TTL_SEC = 1800


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "cause", "causes",
    "control", "cure", "do", "does", "for", "from", "get", "how", "i", "in",
    "is", "it", "manage", "management", "my", "of", "on", "or", "prevent",
    "prevention", "symptoms", "tell", "the", "to", "treat", "treatment", "what",
    "when", "where", "which", "why", "with", "plant", "plants", "leaf", "leaves",
    "crop", "crops", "disease", "diseases", "about", "explain",
}

USER_AGENT = "AgroVisionAI/1.0 (Academic Plant Disease Research Assistant)"


@dataclass
class WebSourceResult:
    """Structured real-time web snippet retrieved from an external knowledge API."""

    title: str
    summary: str
    url: str
    provider: str


@dataclass
class LiveAnswerResult:
    """Combined local + real-time web answer payload."""

    query: str
    answered_at: str
    local_matches: List[Disease] = field(default_factory=list)
    web_sources: List[WebSourceResult] = field(default_factory=list)
    synthesized_answer: str = ""
    used_realtime_web: bool = False
    error_note: Optional[str] = None


def _extract_keywords(question: str) -> List[str]:
    """Extract meaningful domain tokens from a user question."""
    tokens = re.findall(r"[a-zA-Z0-9]+", (question or "").lower())
    meaningful = [t for t in tokens if len(t) >= 3 and t not in STOP_WORDS]
    return meaningful[:8] if meaningful else tokens[:5]


def search_local_knowledge_scored(question: str, limit: int = 5) -> Tuple[List[Disease], int]:
    """Score and retrieve relevant Disease profiles from MySQL for natural-language questions."""
    keywords = _extract_keywords(question)
    if not keywords:
        return [], 0

    all_diseases = Disease.query.join(Plant).all()
    scored: List[Tuple[int, Disease]] = []
    q_lower = (question or "").lower()

    for d in all_diseases:
        plant_name = d.plant.name.lower() if d.plant else ""
        disease_name = d.name.lower()
        haystack = " ".join(
            filter(
                None,
                [
                    plant_name,
                    disease_name,
                    d.scientific_name or "",
                    d.disease_category,
                    d.description,
                    d.causes,
                    d.prevention,
                    d.agricultural_practices,
                    " ".join(s.symptom_title + " " + s.symptom_detail for s in d.symptoms),
                    " ".join(t.title + " " + t.description for t in d.treatments),
                ],
            )
        ).lower()

        score = 0
        if disease_name in q_lower:
            score += 12
        if plant_name and plant_name in q_lower:
            score += 8

        for kw in keywords:
            if plant_name and kw == plant_name:
                score += 6
            elif kw in disease_name:
                score += 5
            elif kw in haystack:
                score += 2

        # If a query explicitly mentions another crop not in our DB, weak body matches (< 8)
        # should not masquerade as strong matches.
        min_score = 5 if len(keywords) >= 2 else 3
        if score >= min_score:
            scored.append((score, d))

    scored.sort(key=lambda pair: (-pair[0], pair[1].is_healthy, pair[1].name))
    top_score = scored[0][0] if scored else 0
    return [d for _, d in scored[:limit]], top_score


def search_local_knowledge(question: str, limit: int = 5) -> List[Disease]:
    """Convenience wrapper returning matched Disease records."""
    matches, _ = search_local_knowledge_scored(question, limit=limit)
    return matches


def _fetch_wikipedia_sources(query: str, timeout: float = 6.0) -> List[WebSourceResult]:
    """Query Wikipedia Search + REST Summary APIs in real time."""
    results: List[WebSourceResult] = []
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    keywords = _extract_keywords(query)
    search_term = " ".join(keywords) if keywords else query.strip()
    if not search_term:
        return results

    candidate_queries = [search_term, f"{search_term} plant"]
    hits = []
    try:
        for q_str in candidate_queries:
            search_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": q_str,
                    "srlimit": 3,
                    "format": "json",
                    "utf8": 1,
                },
                headers=headers,
                timeout=timeout,
            )
            if search_resp.status_code == 200:
                hits = search_resp.json().get("query", {}).get("search", [])
                if hits:
                    break

        for hit in hits[:3]:
            title = hit.get("title", "").strip()
            if not title:
                continue
            slug = title.replace(" ", "_")
            sum_resp = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(slug)}",
                headers=headers,
                timeout=timeout,
            )
            if sum_resp.status_code == 200:
                payload = sum_resp.json()
                extract = (payload.get("extract") or "").strip()
                page_url = (
                    payload.get("content_urls", {}).get("desktop", {}).get("page")
                    or f"https://en.wikipedia.org/wiki/{slug}"
                )
                if extract:
                    results.append(
                        WebSourceResult(
                            title=payload.get("title", title),
                            summary=extract,
                            url=page_url,
                            provider="Wikipedia Live API",
                        )
                    )
    except requests.RequestException:
        pass

    return results


def _fetch_duckduckgo_instant(query: str, timeout: float = 5.0) -> List[WebSourceResult]:
    """Query DuckDuckGo Instant Answer API for real-time factual summaries."""
    results: List[WebSourceResult] = []
    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            headers=headers,
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            abstract = (data.get("AbstractText") or "").strip()
            abstract_url = (data.get("AbstractURL") or "").strip()
            heading = (data.get("Heading") or query).strip()
            if abstract and abstract_url:
                results.append(
                    WebSourceResult(
                        title=heading,
                        summary=abstract,
                        url=abstract_url,
                        provider=data.get("AbstractSource") or "DuckDuckGo Instant Answer",
                    )
                )
            else:
                for topic in data.get("RelatedTopics", [])[:2]:
                    txt = (topic.get("Text") or "").strip()
                    first_url = (topic.get("FirstURL") or "").strip()
                    if txt and first_url:
                        results.append(
                            WebSourceResult(
                                title=txt.split(" - ")[0][:80],
                                summary=txt,
                                url=first_url,
                                provider="DuckDuckGo Related Topic",
                            )
                        )
    except requests.RequestException:
        pass
    return results


def _fetch_gemini_optional(question: str, context_text: str, timeout: float = 8.0) -> Optional[str]:
    """Optionally synthesize an agronomic response via Gemini REST API if GEMINI_API_KEY is set."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    prompt = (
        "You are an agricultural plant pathology assistant for AgroVision AI. "
        "Answer the user's plant health question concisely and accurately based on the provided context. "
        "Include symptoms, causes, and cultural/preventive care, and remind the user to verify chemical treatments "
        "against local agricultural extension labels.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved Context:\n{context_text[:3000]}"
    )
    try:
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=timeout,
        )
        if resp.status_code == 200:
            candidates = resp.json().get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text
    except requests.RequestException:
        pass
    return None


def answer_plant_question(question: str, force_web: bool = False) -> LiveAnswerResult:
    """Answer any crop/disease question using MySQL knowledge base plus real-time web retrieval."""
    clean_q = (question or "").strip()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if not clean_q:
        return LiveAnswerResult(query="", answered_at=now_str)

    local_matches, top_score = search_local_knowledge_scored(clean_q, limit=4)
    web_sources: List[WebSourceResult] = []
    used_web = False
    error_note = None

    # Trigger real-time web collection when local DB has no strong match (score < 8) or requested
    if force_web or not local_matches or top_score < 8:
        used_web = True
        web_sources.extend(_fetch_wikipedia_sources(clean_q))
        if not web_sources:
            web_sources.extend(_fetch_duckduckgo_instant(clean_q))
        if not web_sources and not local_matches:
            error_note = (
                "No local database matches were found and live web lookup could not reach "
                "external knowledge APIs right now. Check internet connectivity or try simpler keywords."
            )

    context_snippets = []
    for d in local_matches[:2]:
        context_snippets.append(
            f"[{d.plant.name} — {d.name}] {d.description} Causes: {d.causes} Prevention: {d.prevention}"
        )
    for ws in web_sources[:2]:
        context_snippets.append(f"[{ws.provider}: {ws.title}] {ws.summary}")

    from utils.vision_api import ask_vision_chat_text, get_live_vision_config

    cfg_obj = {}
    try:
        from flask import current_app

        cfg_obj = current_app.config
    except RuntimeError:
        pass
    vis_key, vis_url, vis_model = get_live_vision_config(cfg_obj)
    llm_answer = None
    if vis_key:
        llm_answer = ask_vision_chat_text(
            clean_q,
            "\n".join(context_snippets) if context_snippets else f"Plant health question: {clean_q}",
            api_key=vis_key,
            base_url=vis_url,
            model=vis_model,
        )
    if not llm_answer and context_snippets:
        llm_answer = _fetch_gemini_optional(clean_q, "\n".join(context_snippets))

    if llm_answer:
        synthesized = llm_answer
    elif local_matches and top_score >= 8:
        top = local_matches[0]
        synthesized = (
            f"Based on the AgroVision knowledge base, {top.name} ({top.plant.name}) is a "
            f"{top.disease_category.lower()} condition. {top.description} "
            f"Causes: {top.causes} Prevention: {top.prevention}"
        )
    elif web_sources:
        top_ws = web_sources[0]
        synthesized = f"Real-time lookup ({top_ws.provider} — {top_ws.title}): {top_ws.summary}"
    elif local_matches:
        top = local_matches[0]
        synthesized = (
            f"Closest local profile: {top.name} ({top.plant.name}) — {top.description} "
            f"Prevention: {top.prevention}"
        )
    else:
        synthesized = (
            "We could not find a matching profile in the local database or retrieve a live external summary "
            "for that query. Try including the crop name and symptom (e.g., 'Onion purple blotch' or 'Tomato leaf curl')."
        )

    return LiveAnswerResult(
        query=clean_q,
        answered_at=now_str,
        local_matches=local_matches,
        web_sources=web_sources,
        synthesized_answer=synthesized,
        used_realtime_web=used_web,
        error_note=error_note,
    )


def _lookup_live_pathology_cached(query: str) -> Optional[dict]:
    """Fetch and briefly cache Wikipedia/DuckDuckGo pathology summaries for uploaded leaves."""
    key = query.strip().lower()
    if not key:
        return None
    now = time.time()
    cached = _LIVE_PATHOLOGY_CACHE.get(key)
    if cached and (now - cached[0]) < _LIVE_CACHE_TTL_SEC:
        return cached[1]

    sources = _fetch_wikipedia_sources(key, timeout=4.0)
    if not sources:
        sources = _fetch_duckduckgo_instant(key, timeout=4.0)

    payload = (
        {
            "live_title": sources[0].title,
            "live_summary": sources[0].summary,
            "live_url": sources[0].url,
        }
        if sources
        else None
    )
    _LIVE_PATHOLOGY_CACHE[key] = (now, payload)
    return payload


def build_detection_visual_context(detection, fetch_live: bool = True) -> dict:
    """Build pixel-morphology and optional live-web pathology analysis for a DetectionHistory row."""
    if not detection or not detection.uploaded_image:
        return {}
    file_path = detection.uploaded_image.file_path
    if not file_path or not os.path.exists(file_path):
        return {}

    top0 = detection.top_predictions[0] if detection.top_predictions else {}
    detected_crop = (top0.get("detected_crop") or "").strip()
    if not detected_crop and detection.predicted_plant_name and "unsupported" not in detection.predicted_plant_name.lower():
        detected_crop = detection.predicted_plant_name.split("(")[0].strip()

    ctx = {
        "detected_plant": detected_crop,
        "detected_species": (top0.get("botanical_species") or "").strip(),
        "segformer_label": (top0.get("segformer_label") or "").strip(),
    }
    visual = analyze_leaf_visual_pathology(file_path, botanical_context=ctx)

    va = top0.get("vision_analysis")
    if isinstance(va, dict) and va.get("plant_name"):
        sci_part = f" ({va['scientific_name']})" if va.get("scientific_name") else ""
        path_part = f" — Causal agent: {va['scientific_pathogen']}" if va.get("scientific_pathogen") else ""
        visual["vision_provider"] = va.get("provider", "VISION AI")
        visual["vision_model"] = va.get("model", "")
        visual["disease_category"] = va.get("disease_category", "")
        visual["severity"] = va.get("severity", "")
        if va.get("description"):
            visual["description"] = va["description"]
        if va.get("symptoms"):
            visual["symptoms"] = va["symptoms"]
        if va.get("causes"):
            visual["causes"] = va["causes"]
        if va.get("impact"):
            visual["impact"] = va["impact"]
        if va.get("care_steps"):
            visual["care_steps"] = va["care_steps"]
        if va.get("prevention"):
            visual["prevention"] = va["prevention"]
        visual["possible_identification"] = (
            f"{va['plant_name']}{sci_part} — {va.get('disease_name', 'Condition')}{path_part}"
        )
        return visual

    if fetch_live and visual and detection.disease is None:
        syndrome = visual.get("syndrome", "leaf disease")
        sf_lbl = ctx["segformer_label"]
        if sf_lbl and detected_crop and detected_crop.lower() in sf_lbl.lower():
            live_query = sf_lbl
        elif detected_crop.lower() == "rose" and "spot" in syndrome:
            live_query = "Rose black spot Diplocarpon rosae"
        elif detected_crop:
            live_query = f"{detected_crop} {syndrome}"
        elif sf_lbl:
            live_query = f"{sf_lbl} leaf disease"
        else:
            live_query = f"plant leaf {syndrome}"

        live_info = _lookup_live_pathology_cached(live_query)
        if live_info:
            ctx.update(live_info)
            visual = analyze_leaf_visual_pathology(file_path, botanical_context=ctx)

    return visual


def fetch_realtime_online_agronomy(
    plant_name: str,
    disease_name: str,
    botanical_species: str = "",
    scientific_pathogen: str = "",
    is_healthy: bool = False,
) -> Optional[dict]:
    """Fetch real-time online botanical taxonomy/photo (iNaturalist) and Wikipedia pathology summary."""
    clean_plant = (plant_name or "").split("(")[0].strip()
    if not clean_plant or "unsupported" in clean_plant.lower():
        return None

    cache_key = f"{clean_plant}|{disease_name}|{botanical_species}".lower()
    now = time.time()
    cached = _ONLINE_AGRONOMY_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _LIVE_CACHE_TTL_SEC:
        return cached[1]

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    taxon_info: dict = {}

    # 1. iNaturalist Public Taxa API (free, no key required)
    taxon_query = (botanical_species or clean_plant).strip()
    try:
        r_inat = requests.get(
            "https://api.inaturalist.org/v1/taxa",
            params={"q": taxon_query, "per_page": 1, "is_active": "true"},
            headers=headers,
            timeout=4.5,
        )
        if r_inat.status_code == 200:
            results = r_inat.json().get("results", [])
            if not results and botanical_species and botanical_species.lower() != clean_plant.lower():
                r_inat2 = requests.get(
                    "https://api.inaturalist.org/v1/taxa",
                    params={"q": clean_plant, "per_page": 1, "is_active": "true"},
                    headers=headers,
                    timeout=4.5,
                )
                if r_inat2.status_code == 200:
                    results = r_inat2.json().get("results", [])
            if results:
                t = results[0]
                photo = t.get("default_photo") or {}
                taxon_info = {
                    "scientific_name": t.get("name") or taxon_query,
                    "common_name": (t.get("preferred_common_name") or clean_plant).title(),
                    "rank": (t.get("rank") or "species").title(),
                    "observations_count": t.get("observations_count") or 0,
                    "photo_url": photo.get("medium_url") or photo.get("square_url") or "",
                    "photo_attribution": photo.get("attribution") or "",
                    "inat_url": f"https://www.inaturalist.org/taxa/{t.get('id')}" if t.get("id") else "",
                    "taxon_wiki_url": t.get("wikipedia_url") or "",
                }
    except requests.RequestException:
        pass

    # 2. Wikipedia Live REST / Search API for real-time disease/plant guide
    wiki_queries = []
    if scientific_pathogen:
        wiki_queries.append(scientific_pathogen)
    if not is_healthy and disease_name and "uncertain" not in disease_name.lower():
        clean_dis = disease_name.split("(")[0].strip()
        wiki_queries.append(clean_dis if clean_plant.lower() in clean_dis.lower() else f"{clean_plant} {clean_dis}")
    wiki_queries.append(f"{clean_plant} plant")

    web_sources: List[WebSourceResult] = []
    for wq in wiki_queries:
        web_sources = _fetch_wikipedia_sources(wq, timeout=4.5)
        if web_sources:
            break
    if not web_sources:
        web_sources = _fetch_duckduckgo_instant(wiki_queries[0], timeout=4.0)

    if not taxon_info and not web_sources:
        _ONLINE_AGRONOMY_CACHE[cache_key] = (now, None)
        return None

    payload = {
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "taxon": taxon_info,
        "wiki_sources": [
            {"title": ws.title, "summary": ws.summary, "url": ws.url, "provider": ws.provider}
            for ws in web_sources[:2]
        ],
    }
    _ONLINE_AGRONOMY_CACHE[cache_key] = (now, payload)
    return payload
