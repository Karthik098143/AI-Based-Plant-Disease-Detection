"""Structured Disease Prevention & Actionable Care Plan generator."""

from typing import Dict, Optional


CATEGORY_PREVENTION_PLAYBOOKS: Dict[str, Dict] = {
    "Fungal": {
        "urgency": "Moderate to High — Act within 48 hours to halt spore spread",
        "badge_class": "badge-warning-soft",
        "immediate": [
            "Prune and bag visibly spotted or yellowing lower leaves; do not compost infected debris.",
            "Stop overhead sprinklers immediately and switch to morning root-zone watering so leaves dry rapidly.",
            "Increase spacing or prune dense shoots to maximize sunlight and canopy airflow.",
        ],
        "cultural": [
            "Apply clean organic straw or plastic mulch around plant bases to block rain-splash of soil spores.",
            "Rotate away from susceptible host families for 2–3 growing seasons.",
            "Remove fallen leaves and post-harvest crop residue thoroughly before winter/off-season.",
        ],
        "nutrition_water": [
            "Avoid excessive quick-release nitrogen fertilization, which produces soft tissue susceptible to fungal penetration.",
            "Maintain adequate potassium and calcium levels to strengthen cell walls against lesion expansion.",
        ],
        "next_season": [
            "Select disease-resistant cultivars or hybrids rated for fungal leaf spot/blight tolerance.",
            "Use certified disease-free seed or treated planting material.",
        ],
    },
    "Oomycete": {
        "urgency": "CRITICAL — Rapid epidemic risk in cool, wet weather; act today",
        "badge_class": "badge-diseased",
        "immediate": [
            "Isolate and remove severely blighted plants immediately in sealed bags to protect neighboring crops.",
            "Monitor local late-blight forecast advisories and inspect shaded lower canopies daily.",
            "Avoid working in fields while foliage is wet with dew or rain.",
        ],
        "cultural": [
            "Destroy cull piles and volunteer host plants (potato/tomato) before planting.",
            "Hill soil well over root/tuber zones and ensure fast surface drainage to prevent waterlogging.",
        ],
        "nutrition_water": [
            "Irrigate strictly in early morning at soil level; eliminate evening foliage wetness.",
            "Ensure balanced potassium and phosphorus nutrition to support tissue resilience.",
        ],
        "next_season": [
            "Plant certified pathogen-free seed tubers or late-blight-resistant varieties.",
            "Maintain wide row spacing aligned with prevailing winds for rapid drying.",
        ],
    },
    "Bacterial": {
        "urgency": "High — Contagious via water splash and handling; enforce strict hygiene",
        "badge_class": "badge-diseased",
        "immediate": [
            "Never prune, tie, or harvest plants while foliage is wet—bacteria spread rapidly on hands and tools.",
            "Disinfect pruning shears, stakes, and trays between plants using an approved sanitizer.",
            "Rogue out heavily infected transplants early before wind-driven rain spreads bacteria.",
        ],
        "cultural": [
            "Use drip irrigation with mulch to eliminate soil-to-leaf splash.",
            "Control leaf-wounding insects and wind-blown sand damage with orchard/field windbreaks.",
            "Rotate out of host crops for at least 2–3 years and control solanaceous/grassy weeds.",
        ],
        "nutrition_water": [
            "Avoid excess nitrogen top-dressing during active bacterial outbreaks.",
            "Maintain steady root moisture without overhead misting.",
        ],
        "next_season": [
            "Sow certified pathogen-tested or hot-water-treated seed and plant resistant cultivars.",
            "Keep nursery seedlings protected from wind-driven rain.",
        ],
    },
    "Viral": {
        "urgency": "High — No chemical cure exists; focus on vector exclusion & rogueing",
        "badge_class": "badge-warning-soft",
        "immediate": [
            "Uproot and bag severely symptomatic young plants immediately to remove virus reservoirs.",
            "Inspect leaf undersides for insect vectors (whiteflies, aphids, thrips) and manage early.",
            "Wash hands thoroughly with soap/milk solution and sanitize cutting tools before touching healthy plants.",
        ],
        "cultural": [
            "Install 50-mesh insect-exclusion netting in nurseries and seedling screenhouses.",
            "Use reflective silver mulches to repel incoming whiteflies and aphids.",
            "Remove volunteer host crops and perennial reservoir weeds around field borders.",
        ],
        "nutrition_water": [
            "Support healthy plant vigor with balanced nutrition so early mild stress is minimized.",
            "Avoid tobacco handling near solanaceous crops (prevents mechanical Tobamovirus transmission).",
        ],
        "next_season": [
            "Choose varieties carrying verified viral resistance genes (e.g., TYLCV / Tm-2^2).",
            "Source planting setts/seedlings exclusively from virus-indexed foundation nurseries.",
        ],
    },
    "Pest / Mite": {
        "urgency": "Moderate — Manage early before hot, dry conditions trigger outbreaks",
        "badge_class": "badge-warning-soft",
        "immediate": [
            "Inspect leaf undersides with a 10x hand lens for mites, webbing, or sap-sucking pests.",
            "Remove and bag heavily infested leaves; rinse undersides gently with water where practical.",
        ],
        "cultural": [
            "Suppress field/road dust near crop rows (dusty leaves favor spider mite outbreaks).",
            "Conserve natural beneficial predators (predatory mites, lady beetles) by avoiding disruptive broad-spectrum sprays.",
        ],
        "nutrition_water": [
            "Eliminate drought stress through steady drip irrigation; water-stressed plants attract mites.",
            "Avoid over-fertilizing with excessive soluble nitrogen.",
        ],
        "next_season": [
            "Keep field borders clean of overwintering weed hosts between cropping cycles.",
            "Establish preventive biological IPM monitoring from early vegetative growth.",
        ],
    },
    "Healthy": {
        "urgency": "Preventive Routine — Maintain current protective practices",
        "badge_class": "badge-healthy",
        "immediate": [
            "Continue weekly scouting of upper and lower leaf surfaces—no curative treatment needed.",
            "Keep foliage dry overnight by watering at soil level in the morning.",
        ],
        "cultural": [
            "Maintain clean organic mulch, weed-free borders, and good plant spacing for airflow.",
            "Sanitize pruning tools when moving between different crop blocks.",
        ],
        "nutrition_water": [
            "Follow soil-test-based balanced NPK + micronutrient fertilization.",
            "Keep soil moisture steady to avoid blossom-end rot, cracking, or abiotic stress.",
        ],
        "next_season": [
            "Practice seasonal crop rotation and clear post-harvest crop debris.",
            "Keep records of healthy blocks to guide next year's seed/variety selection.",
        ],
    },
    "Nutrient / Abiotic": {
        "urgency": "Moderate — Inspect soil nutrition, drainage, and leaf-spot progression",
        "badge_class": "badge-warning-soft",
        "immediate": [
            "Check soil moisture 5–10 cm below the surface to rule out overwatering or drought stress.",
            "Remove severely dried or necrotic leaves and monitor whether yellowing spreads from old to new growth.",
        ],
        "cultural": [
            "Test soil pH (target ~6.0–6.8 for most crops) since extreme pH locks out Magnesium, Iron, and Potassium.",
            "Improve soil aeration and drainage in compacted or waterlogged beds.",
        ],
        "nutrition_water": [
            "If interveinal chlorosis (green veins with yellow tissue) is present, verify Magnesium and Potassium availability via a soil/foliar test.",
            "Apply balanced organic compost and follow local agronomist micronutrient rates.",
        ],
        "next_season": [
            "Perform pre-plant soil testing before basal fertilizer application.",
            "Incorporate organic matter and rotate deep-rooted cover crops to sustain soil structure.",
        ],
    },
}


def build_prevention_plan(
    disease=None,
    visual_analysis: Optional[dict] = None,
    category_override: Optional[str] = None,
    severity_override: Optional[str] = None,
) -> Dict:
    """Build a structured 4-pillar disease prevention and care plan."""
    if category_override:
        category = category_override
    elif disease is not None:
        category = disease.disease_category
    elif visual_analysis and visual_analysis.get("disease_category"):
        raw_cat = str(visual_analysis["disease_category"]).strip()
        if "nutrient" in raw_cat.lower() or "abiotic" in raw_cat.lower():
            category = "Nutrient / Abiotic"
        elif "pest" in raw_cat.lower() or "mite" in raw_cat.lower():
            category = "Pest / Mite"
        elif raw_cat in CATEGORY_PREVENTION_PLAYBOOKS:
            category = raw_cat
        else:
            category = "Fungal"
    elif visual_analysis:
        m = visual_analysis.get("metrics", {})
        if m.get("yellow_pct", 0) >= 8.0 and m.get("brown_pct", 0) < 12.0:
            category = "Nutrient / Abiotic"
        elif m.get("brown_pct", 0) >= 5.0 or m.get("white_pct", 0) >= 10.0:
            category = "Fungal"
        else:
            category = "Healthy"
    else:
        category = "Fungal"

    playbook = CATEGORY_PREVENTION_PLAYBOOKS.get(
        category, CATEGORY_PREVENTION_PLAYBOOKS["Fungal"]
    )
    severity = severity_override or (
        disease.severity_level if disease else (visual_analysis.get("severity") if visual_analysis else None) or "Moderate"
    )

    immediate = list(playbook["immediate"])
    cultural = list(playbook["cultural"])
    nutrition_water = list(playbook["nutrition_water"])
    next_season = list(playbook["next_season"])

    # Prepend disease-specific prevention & agricultural practices from MySQL when available
    if disease is not None:
        if disease.prevention:
            cultural.insert(0, disease.prevention)
        if disease.agricultural_practices:
            nutrition_water.insert(0, disease.agricultural_practices)
    elif visual_analysis:
        for step in reversed(visual_analysis.get("care_steps") or []):
            immediate.insert(0, step)
        for prev in reversed(visual_analysis.get("prevention") or []):
            cultural.insert(0, prev)
        m = visual_analysis.get("metrics", {})
        if m.get("yellow_pct", 0) >= 8.0:
            nutrition_water.insert(
                0,
                f"Detected {m['yellow_pct']}% yellowing (chlorosis): verify soil pH and Magnesium/Potassium levels before applying corrective nutrients.",
            )
        if m.get("brown_pct", 0) >= 5.0:
            immediate.insert(
                0,
                f"Detected {m['brown_pct']}% necrotic spotting: remove heavily spotted leaves cleanly to reduce potential fungal/bacterial inoculum.",
            )

    checklist_items = [
        {"id": "chk_1", "label": immediate[0], "phase": "Immediate (24–48h)"},
        {"id": "chk_2", "label": cultural[0], "phase": "Field Hygiene"},
        {"id": "chk_3", "label": nutrition_water[0], "phase": "Water & Nutrition"},
        {"id": "chk_4", "label": next_season[0], "phase": "Long-Term Prevention"},
    ]

    return {
        "category": category,
        "severity": severity,
        "urgency": playbook["urgency"],
        "badge_class": playbook["badge_class"],
        "immediate": immediate,
        "cultural": cultural,
        "nutrition_water": nutrition_water,
        "next_season": next_season,
        "checklist_items": checklist_items,
        "chemical_disclaimer": (
            "Prioritize cultural, biological, and hygiene prevention first. Only use crop-protection chemicals "
            "registered for your specific crop and region, following local agricultural extension advice and label rates."
        ),
    }
