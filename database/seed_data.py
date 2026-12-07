"""Comprehensive, evidence-based agricultural disease knowledge base and idempotent seeder."""

from typing import Dict, List, Tuple
from models import db
from models.user import Role, User
from models.disease import Plant, Disease, DiseaseSymptom, DiseaseTreatment
from models.detection import SystemLog
from database.extended_crops import EXTENDED_DISEASES_DATA, EXTENDED_PLANTS_DATA
from database.trees_and_plants import ADDITIONAL_DISEASES_DATA, ADDITIONAL_PLANTS_DATA


ROLES_DATA = [
    ("admin", "System administrator with full access to users, diseases, analytics, and logs"),
    ("user", "Registered grower, student, or researcher able to scan leaves and download reports"),
    ("guest", "Unauthenticated visitor with read-only access to public pages and supported plants"),
]

PLANTS_DATA = [
    {
        "name": "Tomato",
        "scientific_name": "Solanum lycopersicum",
        "category": "Vegetable",
        "description": (
            "Widely cultivated warm-season solanaceous crop sensitive to foliar blights, "
            "bacterial spots, fungal molds, spider mites, and viral complexes."
        ),
    },
    {
        "name": "Potato",
        "scientific_name": "Solanum tuberosum",
        "category": "Vegetable",
        "description": (
            "Major staple tuber crop susceptible to Alternaria early blight and Phytophthora "
            "late blight, especially in cool, humid, or rain-fed growing seasons."
        ),
    },
    {
        "name": "Pepper Bell",
        "scientific_name": "Capsicum annuum",
        "category": "Vegetable",
        "description": (
            "Sweet bell pepper cultivated in open fields and protected greenhouses, prone to "
            "bacterial leaf spot under warm, overhead-irrigated conditions."
        ),
    },
    {
        "name": "Apple",
        "scientific_name": "Malus domestica",
        "category": "Fruit",
        "description": (
            "Temperate orchard fruit crop commonly affected by apple scab, cedar-apple rust, "
            "and black rot depending on spring moisture and orchard sanitation."
        ),
    },
    {
        "name": "Grape",
        "scientific_name": "Vitis vinifera",
        "category": "Fruit",
        "description": (
            "High-value perennial vine crop affected by black rot, esca grapevine trunk disease, "
            "and Isariopsis leaf blight when canopy airflow is restricted."
        ),
    },
    {
        "name": "Corn",
        "scientific_name": "Zea mays",
        "category": "Cereal",
        "description": (
            "Globally vital cereal grain crop whose photosynthetic leaf area can be reduced by "
            "gray leaf spot, common rust, and northern corn leaf blight."
        ),
    },
    {
        "name": "Strawberry",
        "scientific_name": "Fragaria x ananassa",
        "category": "Fruit",
        "description": (
            "Low-canopy perennial berry crop vulnerable to splash-borne fungal leaf scorch "
            "during wet spring and summer weather."
        ),
    },
]

# Each entry maps to an official PlantVillage class label so trained models match 1-to-1.
DISEASES_DATA: List[Dict] = [
    # ---------------- APPLE ----------------
    {
        "plant": "Apple",
        "class_label": "Apple___Apple_scab",
        "name": "Apple Scab",
        "scientific_name": "Venturia inaequalis",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "Apple scab is a widespread fungal disease affecting leaves, blossoms, and fruit, "
            "causing olive-green to dark velvety lesions that can lead to premature defoliation."
        ),
        "causes": (
            "Overwintering ascospores in fallen apple leaves germinate during wet spring weather "
            "(10-24 C with prolonged leaf wetness) and spread secondary conidia by rain splash."
        ),
        "prevention": (
            "Plant scab-resistant apple cultivars, rake and compost/destroy fallen leaves in autumn, "
            "and prune canopies to promote rapid drying after rain."
        ),
        "agricultural_practices": (
            "Monitor local degree-day and leaf-wetness infection models; avoid overhead irrigation "
            "during spring bud break and early fruit set."
        ),
        "expert_consultation_advice": (
            "Consult a local orchard extension specialist if lesions appear on young fruitlets or "
            "defoliation exceeds 20% early in the season."
        ),
        "symptoms": [
            ("Velvety Olive Lesions", "Dull olive-green to dark brown spots on upper and lower leaf surfaces.", "Leaf"),
            ("Leaf Puckering & Drop", "Severely infected leaves curl, yellow, and drop prematurely.", "Leaf"),
            ("Corky Fruit Scabs", "Dark, raised, corky lesions that may crack as apples expand.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Orchard Floor Sanitation", "Shred or remove fallen leaves post-harvest to reduce overwintering fungal inoculum.", "Perform before spring bud swell."),
            ("Cultural", "Canopy Pruning", "Thin dense branches to improve sunlight penetration and air circulation.", "Disinfect pruning shears between trees."),
            ("Chemical Guidance", "Protective Fungicide Program", "Where approved, apply registered protectant fungicides according to local extension timing.", "Always follow local agricultural label rates, FRAC rotation, and pre-harvest intervals."),
        ],
    },
    {
        "plant": "Apple",
        "class_label": "Apple___Black_rot",
        "name": "Apple Black Rot",
        "scientific_name": "Botryosphaeria obtusa",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "A fungal disease causing frog-eye leaf spots, limb cankers, and firm dark rot on maturing fruit."
        ),
        "causes": (
            "The fungus survives in mummified fruit, dead bark, and fire-blight cankers; warm "
            "rainy conditions release spores onto emerging foliage and wounded fruit."
        ),
        "prevention": (
            "Remove mummified fruits and prune out dead wood or cankered limbs during winter dormancy."
        ),
        "agricultural_practices": (
            "Maintain tree vigor through balanced fertilization and timely insect control to prevent "
            "entry wounds on fruit."
        ),
        "expert_consultation_advice": (
            "Seek horticultural advice if limb cankers girdle main scaffold branches."
        ),
        "symptoms": [
            ("Frog-Eye Leaf Spots", "Circular brown spots with distinct purple margins and tan centers.", "Leaf"),
            ("Branch Cankers", "Reddish-brown sunken bark areas that crack and peel over time.", "Stem"),
            ("Concentric Fruit Rot", "Firm brown-to-black decay with alternating dark rings near the calyx.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Prune Dead Wood & Mummies", "Cut out infected twigs at least 15 cm below visible cankers and remove mummified apples.", "Burn or dispose of infected wood away from the orchard."),
            ("Chemical Guidance", "Registered Orchard Fungicides", "Consult local extension schedules for early-season protectants if inoculum pressure is high.", "Follow local regulatory labels and pollinator safety restrictions."),
        ],
    },
    {
        "plant": "Apple",
        "class_label": "Apple___Cedar_apple_rust",
        "name": "Cedar Apple Rust",
        "scientific_name": "Gymnosporangium juniperi-virginianae",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "A heteroecious fungal rust requiring both apple/crabapple and Eastern red cedar (Juniperus) hosts to complete its life cycle."
        ),
        "causes": (
            "Spring rains cause gelatinous orange telial horns on nearby cedar galls to release "
            "wind-borne basidiospores that infect young apple leaves."
        ),
        "prevention": (
            "Select rust-resistant apple varieties and remove nearby juniper galls or alternate hosts where practical."
        ),
        "agricultural_practices": (
            "Inspect surrounding windbreaks in late winter for cedar galls prior to spring rains."
        ),
        "expert_consultation_advice": (
            "Contact an extension agent if rust lesions affect over 30% of foliage or cause fruit distortion."
        ),
        "symptoms": [
            ("Bright Yellow-Orange Spots", "Small pale yellow spots on upper leaf surfaces enlarging into bright orange lesions.", "Leaf"),
            ("Black Pycnia Dots", "Tiny black fruiting specks visible in the center of upper-leaf spots.", "Leaf"),
            ("Cup-Shaped Aecia", "Tube-like spore structures developing on the underside of leaves.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Alternate Host Management", "Prune galls from ornamental junipers in late winter before orange spore horns emerge.", "Check neighboring windbreaks within 300-500 m if feasible."),
            ("Chemical Guidance", "Pink-to-Petal-Fall Protection", "Use locally approved rust-active fungicides only during high-risk spore release windows.", "Verify local label approval and avoid spraying open blossoms during bee activity."),
        ],
    },
    {
        "plant": "Apple",
        "class_label": "Apple___healthy",
        "name": "Healthy Apple Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": (
            "The analyzed apple leaf displays uniform green coloration, intact serrated margins, and no visible lesions or fungal pustules."
        ),
        "causes": "No pathogen infection detected in the uploaded leaf sample.",
        "prevention": (
            "Continue routine orchard scouting, balanced irrigation, dormant pruning, and seasonal leaf sanitation."
        ),
        "agricultural_practices": (
            "Conduct weekly canopy inspections during spring and early summer to catch early infections."
        ),
        "expert_consultation_advice": (
            "If the broader tree shows wilting, stunting, or root symptoms despite healthy leaves, consult a local agronomist."
        ),
        "symptoms": [
            ("Uniform Leaf Blade", "Vibrant green lamina free of necrotic rings, velvety scabs, or rust pustules.", "Leaf"),
        ],
        "treatments": [
            ("Preventive", "Routine Orchard Maintenance", "Maintain soil organic matter, mulching, and balanced drip irrigation.", "Avoid unnecessary chemical sprays when no disease is present."),
        ],
    },

    # ---------------- CORN ----------------
    {
        "plant": "Corn",
        "class_label": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "name": "Corn Gray Leaf Spot",
        "scientific_name": "Cercospora zeae-maydis",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "A major foliar fungal disease of maize producing rectangular, vein-limited gray-tan lesions that reduce grain fill."
        ),
        "causes": (
            "Pathogen survives in surface corn residue and thrives under prolonged high humidity (>90%), fog, and warm temperatures (25-30 C)."
        ),
        "prevention": (
            "Plant hybrids with high gray leaf spot resistance scores and rotate away from continuous corn."
        ),
        "agricultural_practices": (
            "Manage crop residue through rotation or targeted tillage in high-pressure fields."
        ),
        "expert_consultation_advice": (
            "Consult an agronomist before tassel/silking (VT/R1) if lesions reach the ear leaf or above."
        ),
        "symptoms": [
            ("Rectangular Vein-Limited Lesions", "Long, narrow tan-to-gray lesions bounded sharply by parallel leaf veins.", "Leaf"),
            ("Lower-Canopy Progression", "Symptoms begin on lower leaves and advance upward toward the ear leaf.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Crop Rotation & Resistant Hybrids", "Rotate corn with soybeans or small grains for 1-2 years and choose resistant seed hybrids.", "Most effective long-term control strategy."),
            ("Chemical Guidance", "Targeted VT-R2 Foliar Fungicide", "Consider locally registered foliar fungicides only when susceptible hybrids exceed economic thresholds.", "Follow local extension threshold guidelines and product labels."),
        ],
    },
    {
        "plant": "Corn",
        "class_label": "Corn_(maize)___Common_rust_",
        "name": "Corn Common Rust",
        "scientific_name": "Puccinia sorghi",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Fungal rust forming brick-red to cinnamon-brown pustules scattered across both upper and lower corn leaf surfaces."
        ),
        "causes": (
            "Wind-blown urediniospores carried from warmer regions infect corn during cool-to-mild temperatures (16-23 C) and high moisture."
        ),
        "prevention": (
            "Select sweet corn or field corn hybrids carrying Rp resistance genes and plant early where appropriate."
        ),
        "agricultural_practices": (
            "Scout fields weekly from V6 through silking, especially in cool river-bottom microclimates."
        ),
        "expert_consultation_advice": (
            "Seek specialist guidance for sweet corn or seed-production fields where pustule density increases rapidly before tasseling."
        ),
        "symptoms": [
            ("Cinnamon-Brown Pustules", "Elongated, powdery brick-red pustules erupting through both leaf surfaces.", "Leaf"),
            ("Darkened Late Pustules", "Pustules turn dark brown to black as teliospores form later in the season.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Resistant Varieties", "Use rust-resistant hybrids to minimize yield loss without chemical intervention.", "Verify hybrid resistance ratings with seed supplier."),
            ("Chemical Guidance", "Threshold-Based Management", "Field corn rarely needs fungicide unless severe; sweet corn may use labeled options per extension guidance.", "Observe local pre-harvest intervals."),
        ],
    },
    {
        "plant": "Corn",
        "class_label": "Corn_(maize)___Northern_Leaf_Blight",
        "name": "Northern Corn Leaf Blight",
        "scientific_name": "Exserohilum turcicum",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "Fungal blight characterized by long, elliptical, cigar-shaped grayish-green lesions on maize leaves."
        ),
        "causes": (
            "Fungus overwinters on corn debris and produces spores during moderate temperatures (18-27 C) and prolonged dew."
        ),
        "prevention": (
            "Plant hybrids with Ht resistance genes or polygenic resistance and practice 1-2 year crop rotation."
        ),
        "agricultural_practices": (
            "Avoid excessive plant density that traps dew in the canopy."
        ),
        "expert_consultation_advice": (
            "Consult an agronomist if blight lesions exceed 5% area on the ear leaf prior to grain milk stage."
        ),
        "symptoms": [
            ("Cigar-Shaped Lesions", "Large (2.5-15 cm) elliptical gray-green to tan necrotic lesions.", "Leaf"),
            ("Dark Spore Dusting", "Olive-black fungal sporulation may appear in lesion centers under humid weather.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Residue & Rotation Management", "Rotate with non-host crops and incorporate infected residue where erosion permits.", "Reduces primary spore load next season."),
            ("Chemical Guidance", "Extension-Guided Fungicide", "If high-value or seed corn exceeds threshold at silking, consult local crop advisors on labeled fungicides.", "Follow local label instructions strictly."),
        ],
    },
    {
        "plant": "Corn",
        "class_label": "Corn_(maize)___healthy",
        "name": "Healthy Corn Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy maize foliage showing deep green color and clean parallel venation without blight or rust pustules.",
        "causes": "No foliar disease detected.",
        "prevention": "Maintain balanced nitrogen/potassium nutrition and scout weekly during vegetative and tasseling stages.",
        "agricultural_practices": "Use disease-resistant hybrids and proper row spacing.",
        "expert_consultation_advice": "Consult an agronomist if nutrient deficiency striping (e.g., nitrogen or zinc) appears.",
        "symptoms": [
            ("Healthy Lamina", "Even green coloration across leaf blade with intact midrib.", "Leaf"),
        ],
        "treatments": [
            ("Preventive", "Good Agronomic Practice", "Continue routine irrigation, weed management, and field scouting.", "No disease treatment required."),
        ],
    },

    # ---------------- GRAPE ----------------
    {
        "plant": "Grape",
        "class_label": "Grape___Black_rot",
        "name": "Grape Black Rot",
        "scientific_name": "Guignardia bidwellii",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "Destructive fungal disease of grapevines causing tan circular leaf spots with black pycnidia and shriveled black berry mummies."
        ),
        "causes": (
            "Overwintered mummified berries and cane lesions release spores during warm spring rains (20-27 C)."
        ),
        "prevention": (
            "Remove all mummified clusters during dormant pruning and train vines for maximum sunlight and airflow."
        ),
        "agricultural_practices": (
            "Perform shoot thinning and leaf pulling around fruit clusters to reduce drying time."
        ),
        "expert_consultation_advice": (
            "Contact a viticulture specialist if cluster infection is noticed right after bloom."
        ),
        "symptoms": [
            ("Reddish-Brown Leaf Spots", "Circular tan-brown spots bordered by dark margins containing tiny black pycnidia dots.", "Leaf"),
            ("Shriveled Berry Mummies", "Berries turn light brown, rapidly darken, shrivel into hard black raisin-like mummies.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Dormant Sanitation", "Strip and remove mummified berries and infected tendrils from trellis wires in winter.", "Eliminates primary overwintering inoculum."),
            ("Cultural", "Canopy Management", "Prune and position shoots vertically to speed drying of cluster zones.", "Avoid overhead watering."),
            ("Chemical Guidance", "Pre-Bloom to Post-Bloom Protection", "Follow local viticulture extension spray guides for registered protectants during critical bloom windows.", "Adhere to local agricultural labels and wine-grape harvest intervals."),
        ],
    },
    {
        "plant": "Grape",
        "class_label": "Grape___Esca_(Black_Measles)",
        "name": "Grape Esca (Black Measles)",
        "scientific_name": "Phaeomoniella chlamydospora / Phaeoacremonium spp.",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "A complex grapevine trunk disease causing distinctive tiger-stripe interveinal leaf necrosis and dark spotting on berries."
        ),
        "causes": (
            "Wood-colonizing fungi enter through large pruning wounds and produce toxins translocated to leaves during hot summer stress."
        ),
        "prevention": (
            "Prune late in dormancy during dry weather, avoid large pruning cuts when possible, and protect fresh pruning wounds."
        ),
        "agricultural_practices": (
            "Sanitize pruning tools when moving from symptomatic to healthy vines and prevent drought stress."
        ),
        "expert_consultation_advice": (
            "Consult a viticulturist immediately for apoplexy (sudden vine collapse) or trunk renewal training."
        ),
        "symptoms": [
            ("Tiger-Stripe Leaf Pattern", "Yellow (white cultivars) or reddish (red cultivars) interveinal bands turning necrotic while veins remain green.", "Leaf"),
            ("Berry Spotting", "Small dark-violet spots scattered on berry skin ('black measles').", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Pruning Wound Protection", "Prune in dry weather and apply locally approved wound sealants or Trichoderma-based biological protectants.", "Prevention at pruning is critical since trunk fungi cannot be cured once established."),
            ("Cultural", "Trunk Renewal", "Retrain a healthy basal sucker or remove severely affected cordons as advised by a viticulturist.", "Mark symptomatic vines during summer while symptoms are visible."),
        ],
    },
    {
        "plant": "Grape",
        "class_label": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "name": "Grape Leaf Blight (Isariopsis Leaf Spot)",
        "scientific_name": "Pseudocercospora vitis",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Late-season fungal leaf spot causing irregular dark-brown to reddish lesions that coalesce and cause premature defoliation."
        ),
        "causes": (
            "Fungus persists on fallen grape leaves and spreads during warm, humid mid-to-late summer conditions."
        ),
        "prevention": (
            "Maintain open canopy trellising, remove fallen foliage, and avoid excessive nitrogen vigor."
        ),
        "agricultural_practices": (
            "Combine canopy airflow management with drip irrigation rather than overhead sprinklers."
        ),
        "expert_consultation_advice": (
            "Seek viticulture guidance if premature defoliation threatens cane maturation before winter."
        ),
        "symptoms": [
            ("Irregular Dark Blotches", "Dull dark-brown to reddish angular blotches often bordered by yellow halos.", "Leaf"),
            ("Coalescing Necrosis", "Multiple lesions merge, browning large leaf areas and causing early drop.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Leaf Litter Removal", "Collect or incorporate fallen vineyard leaves after harvest to lower spore carryover.", "Improves general vineyard hygiene."),
            ("Chemical Guidance", "Registered Vineyard Fungicides", "Consult local extension viticulture guides if late-season blight pressure is high.", "Always observe local pre-harvest intervals."),
        ],
    },
    {
        "plant": "Grape",
        "class_label": "Grape___healthy",
        "name": "Healthy Grape Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy grapevine leaf with vibrant green lobes and no tiger-striping, black rot spots, or blight lesions.",
        "causes": "No pathogen detected.",
        "prevention": "Continue balanced canopy management, drip irrigation, and clean winter pruning.",
        "agricultural_practices": "Scout both sides of leaves and fruit clusters every 1-2 weeks.",
        "expert_consultation_advice": "Consult a viticulturist if shoot stunting or sudden wilting occurs.",
        "symptoms": [
            ("Healthy Palmate Leaf", "Clean green foliage without necrotic spots or interveinal chlorosis.", "Leaf"),
        ],
        "treatments": [
            ("Preventive", "Routine Vineyard Care", "Maintain balanced fertilization and trellis airflow.", "No treatment needed."),
        ],
    },

    # ---------------- PEPPER BELL ----------------
    {
        "plant": "Pepper Bell",
        "class_label": "Pepper,_bell___Bacterial_spot",
        "name": "Pepper Bell Bacterial Spot",
        "scientific_name": "Xanthomonas euvesicatoria / X. perforans",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "A serious bacterial disease causing water-soaked leaf spots that turn dark brown and papery, leading to severe leaf drop and fruit blemishes."
        ),
        "causes": (
            "Bacterium spreads via contaminated seed, transplants, wind-driven rain, overhead irrigation, and workers handling wet plants."
        ),
        "prevention": (
            "Use certified pathogen-free or hot-water treated seed, resistant cultivars, and a 2-3 year rotation away from peppers and tomatoes."
        ),
        "agricultural_practices": (
            "Switch from overhead sprinklers to drip irrigation and avoid entering fields when foliage is wet."
        ),
        "expert_consultation_advice": (
            "Consult a vegetable pathologist for race identification and resistance management if spread continues."
        ),
        "symptoms": [
            ("Water-Soaked Spots", "Small circular water-soaked lesions on lower leaves turning dark brown-black with yellow halos.", "Leaf"),
            ("Shot-Hole & Defoliation", "Centers of spots dry and crack; heavily spotted leaves turn yellow and drop.", "Leaf"),
            ("Raised Scabby Fruit Spots", "Warty, tan-brown raised blisters on pepper fruit surfaces.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Sanitation & Dry-Foliage Handling", "Remove severely infected transplants early and never work fields while leaves are wet with dew or rain.", "Bacterial cells spread rapidly on wet hands and tools."),
            ("Cultural", "Drip Irrigation & Rotation", "Use drip lines with plastic mulch to minimize soil splash and rotate out of Solanaceae.", "2-3 year rotation recommended."),
            ("Chemical Guidance", "Extension-Guided Bactericides", "Where locally permitted, copper-based bactericides (often combined per local label) may slow spread if resistance is absent.", "Follow local label guidance carefully to avoid phytotoxicity."),
        ],
    },
    {
        "plant": "Pepper Bell",
        "class_label": "Pepper,_bell___healthy",
        "name": "Healthy Bell Pepper Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy bell pepper leaf exhibiting glossy dark-green lamina without water-soaked or necrotic lesions.",
        "causes": "No pathogen detected.",
        "prevention": "Use clean transplants, drip irrigation, and balanced calcium/potassium nutrition.",
        "agricultural_practices": "Sanitize greenhouse benches and staking materials between crops.",
        "expert_consultation_advice": "Seek advice if blossom-end rot or viral mottling develops elsewhere on the plant.",
        "symptoms": [
            ("Glossy Intact Foliage", "Smooth, evenly colored green leaves with no halos or raised blisters.", "Leaf"),
        ],
        "treatments": [
            ("Preventive", "Preventive Crop Hygiene", "Maintain steady soil moisture and weed-free borders.", "No intervention needed."),
        ],
    },

    # ---------------- POTATO ----------------
    {
        "plant": "Potato",
        "class_label": "Potato___Early_blight",
        "name": "Potato Early Blight",
        "scientific_name": "Alternaria solani",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Common fungal disease creating dark brown target-like concentric ring lesions primarily on older, stressed potato foliage."
        ),
        "causes": (
            "Alternaria spores survive in soil debris and infect plants stressed by nutrient deficiency, drought, or aging under warm alternating wet/dry cycles."
        ),
        "prevention": (
            "Practice 3-year crop rotation, plant certified seed tubers, and maintain adequate nitrogen and potassium fertility."
        ),
        "agricultural_practices": (
            "Irrigate early in the day so foliage dries before nightfall; avoid tuber bruising at harvest."
        ),
        "expert_consultation_advice": (
            "Consult a potato agronomist if target spots rapidly climb above the lower third of the canopy."
        ),
        "symptoms": [
            ("Target-Board Concentric Rings", "Dark brown angular-to-circular spots with characteristic concentric 'bullseye' rings.", "Leaf"),
            ("Yellow Chlorotic Halos", "Affected older leaves turn yellow around lesions and senesce early.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Nutrition & Water Management", "Maintain optimal nitrogen and potassium levels so plants resist senescent Alternaria colonization.", "Avoid overhead evening watering."),
            ("Cultural", "Residue Management", "Remove or bury volunteer potatoes and post-harvest haulms.", "Rotate away from tomatoes and eggplants."),
            ("Chemical Guidance", "Registered Protectant Fungicides", "Apply locally approved early-blight fungicides only when disease monitoring thresholds are reached.", "Follow local agricultural labels and resistance rotation."),
        ],
    },
    {
        "plant": "Potato",
        "class_label": "Potato___Late_blight",
        "name": "Potato Late Blight",
        "scientific_name": "Phytophthora infestans",
        "disease_category": "Oomycete",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": (
            "An aggressive, fast-moving oomycete ('water mold') disease capable of destroying entire potato fields within days under cool, wet conditions."
        ),
        "causes": (
            "Survives in infected seed tubers and cull piles; spreads rapidly via wind-borne sporangia during cool (12-22 C), humid (>90% RH), overcast weather."
        ),
        "prevention": (
            "Plant certified disease-free seed tubers, destroy cull piles and volunteer potatoes, and select tolerant varieties."
        ),
        "agricultural_practices": (
            "Monitor regional late-blight forecast alerts daily during cool rainy spells and hill soil well over developing tubers."
        ),
        "expert_consultation_advice": (
            "URGENT: Contact your local agricultural extension office immediately to confirm late blight and protect neighboring fields."
        ),
        "symptoms": [
            ("Water-Soaked Irregular Blotches", "Large dark green-to-black greasy lesions expanding quickly across leaf margins and tips.", "Leaf"),
            ("White Velvety Mold Ring", "A faint white downy growth appears on the underside border of active lesions in humid mornings.", "Leaf"),
            ("Stem & Tuber Decay", "Dark brown stem lesions and firm granular reddish-brown rot beneath tuber skin.", "Whole Plant"),
        ],
        "treatments": [
            ("Cultural", "Immediate Rogueing & Cull Destruction", "Pull and bag isolated infected plants before sporangia spread; never leave discarded tubers in open piles.", "Prevent wind-borne regional outbreaks."),
            ("Cultural", "Pre-Harvest Vine Kill", "Kill vines 2-3 weeks before digging if foliar blight occurred to protect tubers from spore wash.", "Consult extension guidance on vine desiccation."),
            ("Chemical Guidance", "Oomycete-Specific Fungicide Program", "Standard fungicides often fail against oomycetes; use locally registered late-blight products per urgent extension advisories.", "Strict adherence to local labels and resistance management is vital."),
        ],
    },
    {
        "plant": "Potato",
        "class_label": "Potato___healthy",
        "name": "Healthy Potato Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy compound potato leaf with uniform green leaflets and no concentric rings or water-soaked blight.",
        "causes": "No foliar disease detected.",
        "prevention": "Use certified seed tubers, proper hilling, and morning irrigation.",
        "agricultural_practices": "Check lower shaded leaves twice weekly during cool rainy weather.",
        "expert_consultation_advice": "Consult an agronomist if leafroll curling or mosaic mottling is observed.",
        "symptoms": [
            ("Healthy Compound Leaflets", "Firm, unblemished green leaflets free of necrotic spots or white sporulation.", "Leaf"),
        ],
        "treatments": [
            ("Preventive", "Routine Field Scouting", "Continue balanced fertilization and weed control.", "No treatment required."),
        ],
    },

    # ---------------- STRAWBERRY ----------------
    {
        "plant": "Strawberry",
        "class_label": "Strawberry___Leaf_scorch",
        "name": "Strawberry Leaf Scorch",
        "scientific_name": "Diplocarpon earliana",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Fungal foliage disease producing numerous small dark-purple blotches that merge, making strawberry leaves appear scorched and dried."
        ),
        "causes": (
            "Overwintered mycelium on old strawberry leaves produces spores splashed onto new growth by rain and overhead sprinklers."
        ),
        "prevention": (
            "Plant scorch-resistant strawberry cultivars, renovate beds after harvest, and use straw mulch and drip irrigation."
        ),
        "agricultural_practices": (
            "Space plants properly for airflow and remove heavily infected older leaves."
        ),
        "expert_consultation_advice": (
            "Consult a berry specialist if scorch weakens crowns before winter or spreads to fruit calyxes."
        ),
        "symptoms": [
            ("Irregular Purplish Blotches", "Numerous small (1-5 mm) dark-purple to reddish blotches without white centers.", "Leaf"),
            ("Scorched Leaf Margins", "Blotches coalesce, turning entire leaves reddish-brown, dry, and curled upward.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Post-Harvest Bed Renovation", "Mow/remove old infected foliage after harvest in June-bearing beds and thin dense rows.", "Reduces overwintering fungal inoculum."),
            ("Cultural", "Drip Irrigation & Mulching", "Replace overhead watering with drip irrigation over clean straw mulch to stop spore splash.", "Avoid working wet berry rows."),
            ("Chemical Guidance", "Extension-Approved Protectants", "If severe in perennial beds, consult local berry extension guides for labeled protectants.", "Respect pre-harvest intervals carefully during fruiting."),
        ],
    },
    {
        "plant": "Strawberry",
        "class_label": "Strawberry___healthy",
        "name": "Healthy Strawberry Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy trifoliate strawberry leaf with bright green serrated leaflets and no purple scorch blotches.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain clean mulch, drip irrigation, and good spacing between crowns.",
        "agricultural_practices": "Inspect crowns and undersides of leaves weekly during bloom and fruiting.",
        "expert_consultation_advice": "Consult a specialist if plant wilting or crown rot is suspected.",
        "symptoms": [
            ("Healthy Trifoliate Leaf", "Clean green leaflets with sharp margins and no purple spotting.", "Leaf"),
        ],
        "treatments": [
            ("Preventive", "Good Berry Management", "Keep runners managed and beds weed-free.", "No treatment needed."),
        ],
    },

    # ---------------- TOMATO ----------------
    {
        "plant": "Tomato",
        "class_label": "Tomato___Bacterial_spot",
        "name": "Tomato Bacterial Spot",
        "scientific_name": "Xanthomonas spp.",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "Warm-weather bacterial disease causing small dark greasy spots on leaves and scabby raised spots on tomato fruits."
        ),
        "causes": (
            "Spread via contaminated seed, transplants, wind-driven rain, and physical handling of wet tomato foliage."
        ),
        "prevention": (
            "Start with certified pathogen-free seed/transplants, sanitize stakes/cages, and rotate away from peppers and tomatoes."
        ),
        "agricultural_practices": (
            "Use drip irrigation, plastic or straw mulch, and stake plants to keep foliage off the soil."
        ),
        "expert_consultation_advice": (
            "Consult local extension services if transplants show spotting prior to field planting."
        ),
        "symptoms": [
            ("Greasy Dark Spots", "Small (2-3 mm) dark brown-black water-soaked spots that may perforate or tear.", "Leaf"),
            ("Blossom & Fruit Lesions", "Raised black scabs bordered by white halos on green fruit.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Sanitation & Dry Handling", "Prune and stake only when plants are completely dry; discard symptomatic seedlings.", "Sanitize tools with approved disinfectant."),
            ("Chemical Guidance", "Copper/Biological Guidance", "Consult local extension recommendations for copper-based or biological bactericides.", "Follow local label instructions to prevent leaf burn."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Early_blight",
        "name": "Tomato Early Blight",
        "scientific_name": "Alternaria linariae (A. solani)",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Fungal disease beginning on older lower leaves with dark concentric target-ring spots surrounded by yellow halos."
        ),
        "causes": (
            "Overwinters in tomato debris and solanaceous weeds; favors warm temperatures (24-29 C) and heavy dew or rain splash."
        ),
        "prevention": (
            "Mulch soil base, prune lower 20-30 cm of leaves once staked, and rotate crops for 2-3 years."
        ),
        "agricultural_practices": (
            "Water at soil level in the morning and maintain steady nitrogen and calcium levels."
        ),
        "expert_consultation_advice": (
            "Seek agronomist input if stem collar rot develops on young transplants."
        ),
        "symptoms": [
            ("Concentric Target Lesions", "Brown-to-black spots showing distinct concentric rings on lower leaves.", "Leaf"),
            ("Yellowing & Lower Leaf Drop", "Surrounding leaf tissue yellows and leaves drop from the bottom upward.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Lower-Leaf Pruning & Mulching", "Remove affected lower leaves cleanly and apply organic or plastic mulch to block soil splash.", "Wash hands after pruning."),
            ("Chemical Guidance", "Extension-Guided Protectants", "Apply locally registered protectant fungicides only if weather favors rapid upward spread.", "Adhere to local product labels and harvest wait times."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Late_blight",
        "name": "Tomato Late Blight",
        "scientific_name": "Phytophthora infestans",
        "disease_category": "Oomycete",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": (
            "Rapidly destructive oomycete disease producing large dark water-soaked blotches on tomato leaves, stems, and green/ripe fruit."
        ),
        "causes": (
            "Airborne sporangia travel miles in cool, wet, cloudy weather; also spreads from infected potato cull piles."
        ),
        "prevention": (
            "Plant late-blight-resistant tomato cultivars, ensure wide spacing, and avoid wet foliage overnight."
        ),
        "agricultural_practices": (
            "Track regional late-blight alerts and inspect lower/shaded canopies after cool rain."
        ),
        "expert_consultation_advice": (
            "URGENT: Consult local agricultural extension immediately—infected plants can spread spores to nearby farms."
        ),
        "symptoms": [
            ("Greasy Purplish-Black Blotches", "Large irregular water-soaked lesions expanding rapidly across leaflets and petioles.", "Leaf"),
            ("White Downy Sporulation", "Delicate white mold ring visible at lesion margins on leaf undersides in high humidity.", "Leaf"),
            ("Dark Firm Fruit Rot", "Greasy olive-brown firm patches on tomato fruit.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Prompt Removal of Infected Plants", "Bag and remove isolated infected plants immediately rather than composting them.", "Prevents wind-borne spread across the crop."),
            ("Chemical Guidance", "Oomycete-Targeted Advisories", "Follow local extension warnings for registered oomycete-specific treatments before infection spreads.", "Follow local label instructions strictly."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Leaf_Mold",
        "name": "Tomato Leaf Mold",
        "scientific_name": "Passalora fulva (Fulvia fulva)",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "A fungal disease common in greenhouses and high tunnels under high relative humidity (>85%), producing yellow upper-leaf spots and olive-purple underside mold."
        ),
        "causes": (
            "Fungal conidia thrive in stagnant, humid protected environments and survive on greenhouse structures and crop residue."
        ),
        "prevention": (
            "Keep greenhouse relative humidity below 85% via ventilation and heating, space plants generously, and choose Cf-resistant cultivars."
        ),
        "agricultural_practices": (
            "Prune suckers for airflow and water early in the day."
        ),
        "expert_consultation_advice": (
            "Consult a protected-crop advisor if mold persists despite ventilation upgrades."
        ),
        "symptoms": [
            ("Pale Green/Yellow Upper Blotches", "Diffuse pale-yellow patches on upper leaf surfaces without crisp borders.", "Leaf"),
            ("Olive-Velvet Underside Mold", "Velvety olive-green to grayish-purple fungal growth directly beneath upper yellow spots.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Humidity & Ventilation Control", "Increase greenhouse air exchange, use horizontal airflow fans, and vent warm moist air at dusk.", "Lowering RH below 85% halts spore germination."),
            ("Chemical Guidance", "Protected-Crop Fungicide Rules", "Check whether products are explicitly labeled for greenhouse/high-tunnel tomatoes before use.", "Follow local agricultural label restrictions strictly."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Septoria_leaf_spot",
        "name": "Tomato Septoria Leaf Spot",
        "scientific_name": "Septoria lycopersici",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Fungal leaf spot causing numerous small circular lesions with dark borders and tan-gray centers speckled with tiny black pycnidia."
        ),
        "causes": (
            "Fungus overwinters on infected tomato debris and nightshade weeds; splashed upward by rain or watering."
        ),
        "prevention": (
            "Control horsenettle and nightshade weeds, mulch soil, stake plants, and rotate away from tomatoes."
        ),
        "agricultural_practices": (
            "Remove lower infected leaves early and avoid overhead sprinklers."
        ),
        "expert_consultation_advice": (
            "Seek extension guidance if defoliation exposes developing fruit to sunscald."
        ),
        "symptoms": [
            ("Small Speckled Circular Spots", "Numerous 2-5 mm circular spots with dark brown margins and light gray centers.", "Leaf"),
            ("Black Pinpoint Pycnidia", "Tiny black fungal fruiting dots visible inside the tan centers with a hand lens.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Weed Control & Mulching", "Eliminate solanaceous weeds, mulch around stems, and trim bottom leaves touching soil.", "Slows splash dispersal dramatically."),
            ("Chemical Guidance", "Registered Foliar Protectants", "Consult local extension guides for approved organic or synthetic protectants if lower canopy pressure rises.", "Observe local label directions."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Spider_mites Two-spotted_spider_mite",
        "name": "Two-Spotted Spider Mite Damage",
        "scientific_name": "Tetranychus urticae",
        "disease_category": "Pest / Mite",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Piercing-sucking arachnid pest feeding on leaf undersides, producing fine pale stippling, bronzing, and delicate silk webbing under hot, dry conditions."
        ),
        "causes": (
            "Hot, dry, dusty conditions and broad-spectrum insecticide overuse (which kills predatory mites) trigger rapid mite outbreaks."
        ),
        "prevention": (
            "Avoid drought stress, suppress field dust, and conserve natural predatory mites (Phytoseiulus persimilis)."
        ),
        "agricultural_practices": (
            "Inspect leaf undersides with a 10x hand lens for tiny moving mites and webbing."
        ),
        "expert_consultation_advice": (
            "Consult an IPM specialist on biological predator releases or selective miticides if bronzing spreads."
        ),
        "symptoms": [
            ("Fine Yellow Stippling", "Pinpoint pale-yellow dots scattered on upper leaf surfaces from chlorophyll feeding.", "Leaf"),
            ("Leaf Bronzing & Webbing", "Leaves turn bronze/silvery with fine silk webs on undersides and shoot tips.", "Leaf"),
        ],
        "treatments": [
            ("Biological", "Predatory Mite Conservation", "Release or conserve beneficial predatory mites and avoid disruptive pyrethroid sprays.", "Wait-free biological IPM option."),
            ("Cultural", "Water Spray & Dust Control", "Gentle underside water misting and proper plant hydration slow spider mite reproduction.", "Remove heavily infested leaves in bags."),
            ("Chemical Guidance", "Selective Miticide Guidance", "If economic thresholds are exceeded, use locally registered selective miticides (not broad insecticides).", "Rotate modes of action per local label."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Target_Spot",
        "name": "Tomato Target Spot",
        "scientific_name": "Corynespora cassiicola",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": (
            "Fungal disease causing brown necrotic lesions with faint concentric rings that can affect leaves, stems, and tomato fruit."
        ),
        "causes": (
            "Warm temperatures (20-30 C) combined with prolonged leaf wetness favor spore germination and canopy spread."
        ),
        "prevention": (
            "Improve plant spacing and trellising airflow; remove old crop residue and rotate crops."
        ),
        "agricultural_practices": (
            "Avoid prolonged greenhouse condensation and irrigate at root level early in the morning."
        ),
        "expert_consultation_advice": (
            "Consult a plant diagnostic lab if target spot is hard to distinguish from early blight."
        ),
        "symptoms": [
            ("Target-Like Leaf Lesions", "Small brown specks enlarging into circular lesions with faint concentric rings and yellow halos.", "Leaf"),
            ("Sunken Fruit Spots", "Dark sunken lesions on fruit skin near the stem scar or shoulders.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Canopy Pruning & Sanitation", "Prune lower crowded leaves to increase airflow and remove post-harvest plant debris.", "Reduces humidity inside the canopy."),
            ("Chemical Guidance", "Extension-Guided Fungicides", "Verify diagnosis before applying locally registered fungicides; follow FRAC group rotation.", "Follow all local label guidelines."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "scientific_name": "Begomovirus (TYLCV)",
        "disease_category": "Viral",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": (
            "A devastating whitefly-transmitted DNA virus causing severe stunting, upward leaf curling, yellowing margins, and flower drop."
        ),
        "causes": (
            "Transmitted persistently by silverleaf whiteflies (Bemisia tabaci); NOT spread by simple leaf contact or seed."
        ),
        "prevention": (
            "Plant TYLCV-resistant varieties, use 50-mesh insect exclusion nets in nurseries, and control whiteflies early."
        ),
        "agricultural_practices": (
            "Use reflective silver mulches to repel whiteflies and eliminate volunteer tomatoes between seasons."
        ),
        "expert_consultation_advice": (
            "Consult an extension entomologist/virologist to manage regional whitefly vectors and select resistant hybrids."
        ),
        "symptoms": [
            ("Upward Cupping & Curling", "Young upper leaves curl sharply upward into cup or spoon shapes.", "Leaf"),
            ("Yellow Leaf Margins", "Leaf edges turn bright yellow while leaf size stays severely stunted.", "Leaf"),
            ("Blossom Drop & Stunting", "Plants remain bushy and stunted with dramatic yield reduction.", "Whole Plant"),
        ],
        "treatments": [
            ("Cultural", "Rogue Infected Plants Early", "Uproot and bag symptomatic young plants immediately to eliminate virus reservoirs for whiteflies.", "Cannot be cured chemically once infected."),
            ("Cultural", "Vector Exclusion & Mulch", "Install insect-proof seedling screenhouses and reflective mulches.", "Most effective preventive measure."),
            ("Chemical Guidance", "Targeted Whitefly IPM", "Consult local extension IPM programs for selective vector management if whitefly counts rise.", "Rotate insecticidal modes per local labels."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___Tomato_mosaic_virus",
        "name": "Tomato Mosaic Virus (ToMV)",
        "scientific_name": "Tobamovirus (Tomato mosaic virus)",
        "disease_category": "Viral",
        "is_healthy": False,
        "severity_level": "High",
        "description": (
            "Highly contagious mechanically transmitted virus causing light-and-dark green mottling, fern-leaf distortion, and reduced fruit quality."
        ),
        "causes": (
            "Extremely stable virus spread via hands, pruning knives, stakes, contaminated seed coats, and tobacco products."
        ),
        "prevention": (
            "Select Tm-2^2 resistant cultivars, use certified virus-tested seed, and enforce strict tool and hand sanitation."
        ),
        "agricultural_practices": (
            "Wash hands thoroughly with soap or skim-milk/TSP solutions per extension protocols before handling plants; prohibit tobacco use in greenhouses."
        ),
        "expert_consultation_advice": (
            "Confirm viral strain via ELISA or lateral-flow strip test through a plant diagnostic clinic."
        ),
        "symptoms": [
            ("Light/Dark Green Mosaic", "Alternating pale yellow-green and dark green mottled patches across leaflets.", "Leaf"),
            ("Fern-Leaf Distortion", "Narrow, malformed, or blistered young leaflets.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Strict Hygiene & Rogueing", "Remove symptomatic plants carefully without brushing neighbors; sanitize stakes, pots, and shears.", "There is no chemical cure for plant viruses."),
            ("Preventive", "Resistant Cultivars", "Replant subsequent crops with ToMV-resistant tomato hybrids.", "Check seed packets for Tm resistance codes."),
        ],
    },
    {
        "plant": "Tomato",
        "class_label": "Tomato___healthy",
        "name": "Healthy Tomato Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy compound tomato leaf with uniform deep-green leaflets and no spots, curling, mottling, or webbing.",
        "causes": "No pathogen or pest damage detected.",
        "prevention": "Maintain drip irrigation, staking, mulching, and regular field scouting.",
        "agricultural_practices": "Prune lower leaves lightly as plants mature to maintain airflow.",
        "expert_consultation_advice": "Consult a specialist if flower drop, wilting, or root galls appear elsewhere on the plant.",
        "symptoms": [
            ("Healthy Compound Foliage", "Even green leaflets without rings, halos, curl, or mosaic patterns.", "Leaf"),
        ],
        "treatments": [
            ("Preventive", "Consistent Cultural Care", "Continue balanced watering and weekly scouting.", "No treatment required."),
        ],
    },
]


def seed_database() -> Tuple[int, int]:
    """Idempotently populate roles, default users, plants, diseases, symptoms, and treatments.

    Returns:
        Tuple of (plants_count, diseases_count) after seeding.
    """
    # 1. Seed roles
    role_map: Dict[str, Role] = {}
    for role_name, role_desc in ROLES_DATA:
        role = Role.query.filter_by(name=role_name).first()
        if not role:
            role = Role(name=role_name, description=role_desc)
            db.session.add(role)
        else:
            role.description = role_desc
        db.session.flush()
        role_map[role_name] = role

    # 2. Seed default admin & demo user accounts if missing
    default_accounts = [
        {
            "email": "admin@agrovision.local",
            "full_name": "Dr. Aravind Nair (System Admin)",
            "password": "Admin@123",
            "role": "admin",
            "phone": "+91-9876543210",
            "location": "Agricultural Research Station",
        },
        {
            "email": "user@agrovision.local",
            "full_name": "Karthik Farmer (Demo User)",
            "password": "Farmer@123",
            "role": "user",
            "phone": "+91-9123456780",
            "location": "Coimbatore, Tamil Nadu",
        },
    ]
    for acct in default_accounts:
        if not User.query.filter_by(email=acct["email"]).first():
            u = User(
                role_id=role_map[acct["role"]].id,
                full_name=acct["full_name"],
                email=acct["email"],
                phone=acct["phone"],
                location=acct["location"],
                is_active=True,
            )
            u.set_password(acct["password"])
            db.session.add(u)

    # 3. Seed plants & trees
    all_plants = PLANTS_DATA + EXTENDED_PLANTS_DATA + ADDITIONAL_PLANTS_DATA
    plant_map: Dict[str, Plant] = {}
    for p_data in all_plants:
        plant = Plant.query.filter_by(name=p_data["name"]).first()
        if not plant:
            plant = Plant(**p_data, is_active=True)
            db.session.add(plant)
            db.session.flush()
        else:
            plant.scientific_name = p_data["scientific_name"]
            plant.category = p_data["category"]
            plant.description = p_data["description"]
        plant_map[p_data["name"]] = plant

    # 4. Seed diseases, symptoms, and treatments
    all_diseases = DISEASES_DATA + EXTENDED_DISEASES_DATA + ADDITIONAL_DISEASES_DATA
    for d_data in all_diseases:
        plant = plant_map[d_data["plant"]]
        disease = Disease.query.filter_by(class_label=d_data["class_label"]).first()
        if not disease:
            disease = Disease(
                plant_id=plant.id,
                class_label=d_data["class_label"],
                name=d_data["name"],
                scientific_name=d_data["scientific_name"],
                disease_category=d_data["disease_category"],
                is_healthy=d_data["is_healthy"],
                severity_level=d_data["severity_level"],
                description=d_data["description"],
                causes=d_data["causes"],
                prevention=d_data["prevention"],
                agricultural_practices=d_data["agricultural_practices"],
                expert_consultation_advice=d_data["expert_consultation_advice"],
            )
            db.session.add(disease)
            db.session.flush()

            for idx, (s_title, s_detail, s_part) in enumerate(d_data["symptoms"], start=1):
                db.session.add(
                    DiseaseSymptom(
                        disease_id=disease.id,
                        symptom_title=s_title,
                        symptom_detail=s_detail,
                        affected_part=s_part,
                        sort_order=idx,
                    )
                )

            for idx, (t_type, t_title, t_desc, t_note) in enumerate(d_data["treatments"], start=1):
                db.session.add(
                    DiseaseTreatment(
                        disease_id=disease.id,
                        treatment_type=t_type,
                        title=t_title,
                        description=t_desc,
                        precaution_note=t_note,
                        sort_order=idx,
                    )
                )

    if SystemLog.query.count() == 0:
        db.session.add(
            SystemLog(
                action="DB_SEED_INIT",
                entity_type="system",
                details="Initialized AgroVision AI roles, default accounts, 7 crops, and 29 disease knowledge profiles.",
                status="INFO",
            )
        )

    db.session.commit()
    return Plant.query.count(), Disease.query.count()
