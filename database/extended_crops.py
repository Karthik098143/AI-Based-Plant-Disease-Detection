"""Extended agricultural crops and disease knowledge profiles across Cereals, Fruits, Pulses, Oilseeds, Cash & Plantation crops."""

from typing import Dict, List

EXTENDED_PLANTS_DATA: List[Dict] = [
    {
        "name": "Rice",
        "scientific_name": "Oryza sativa",
        "category": "Cereal",
        "description": (
            "Primary staple paddy cereal crop vulnerable to fungal blast, brown spot, and "
            "bacterial leaf blight under flooded and humid monsoon conditions."
        ),
    },
    {
        "name": "Wheat",
        "scientific_name": "Triticum aestivum",
        "category": "Cereal",
        "description": (
            "Cool-season staple cereal crop commonly affected by wind-borne leaf rust and "
            "yellow stripe rust that reduce grain filling."
        ),
    },
    {
        "name": "Soybean",
        "scientific_name": "Glycine max",
        "category": "Pulse / Oilseed",
        "description": (
            "High-protein legume and oilseed crop susceptible to frogeye leaf spot and "
            "bacterial blight during warm, rainy vegetative and pod stages."
        ),
    },
    {
        "name": "Peach",
        "scientific_name": "Prunus persica",
        "category": "Fruit",
        "description": (
            "Stone fruit orchard tree sensitive to Xanthomonas bacterial spot causing shot-hole "
            "leaf lesions and pitted fruit."
        ),
    },
    {
        "name": "Cherry",
        "scientific_name": "Prunus cerasus",
        "category": "Fruit",
        "description": (
            "Temperate stone fruit prone to powdery mildew on young shoots and leaves during "
            "warm days and cool humid nights."
        ),
    },
    {
        "name": "Orange",
        "scientific_name": "Citrus sinensis",
        "category": "Fruit",
        "description": (
            "Perennial citrus tree susceptible to Huanglongbing (citrus greening) and citrus "
            "bacterial canker."
        ),
    },
    {
        "name": "Banana",
        "scientific_name": "Musa acuminata",
        "category": "Fruit",
        "description": (
            "Tropical perennial fruit crop threatened by Sigatoka foliar streak and soil-borne "
            "Fusarium (Panama) wilt."
        ),
    },
    {
        "name": "Mango",
        "scientific_name": "Mangifera indica",
        "category": "Fruit",
        "description": (
            "Subtropical orchard tree affected by anthracnose black leaf/panicle spots and "
            "flowering powdery mildew."
        ),
    },
    {
        "name": "Cotton",
        "scientific_name": "Gossypium hirsutum",
        "category": "Cash Crop",
        "description": (
            "Major fiber cash crop affected by angular bacterial blight and Alternaria foliar "
            "leaf spot during monsoon boll development."
        ),
    },
    {
        "name": "Sugarcane",
        "scientific_name": "Saccharum officinarum",
        "category": "Cash Crop",
        "description": (
            "Tall perennial grass grown for sucrose, vulnerable to red rot stalk/midrib "
            "infection and sugarcane mosaic virus."
        ),
    },
    {
        "name": "Squash",
        "scientific_name": "Cucurbita pepo",
        "category": "Vegetable",
        "description": (
            "Fast-growing cucurbit vegetable highly prone to powdery mildew white fungal "
            "colonies on upper and lower leaves."
        ),
    },
    {
        "name": "Groundnut",
        "scientific_name": "Arachis hypogaea",
        "category": "Pulse / Oilseed",
        "description": (
            "Warm-season oilseed legume prone to Cercospora early leaf spot and Puccinia rust "
            "causing premature defoliation."
        ),
    },
    {
        "name": "Coffee",
        "scientific_name": "Coffea arabica",
        "category": "Plantation",
        "description": (
            "Shade-grown plantation beverage crop historically impacted by orange powdery "
            "coffee leaf rust on leaf undersides."
        ),
    },
    {
        "name": "Blueberry",
        "scientific_name": "Vaccinium corymbosum",
        "category": "Fruit",
        "description": (
            "Acid-loving perennial berry shrub cultivated in temperate orchards and prone "
            "to fungal leaf spots under prolonged wetness."
        ),
    },
    {
        "name": "Raspberry",
        "scientific_name": "Rubus idaeus",
        "category": "Fruit",
        "description": (
            "Caneberry fruit crop requiring good trellis airflow to avoid foliar rusts and "
            "cane blights."
        ),
    },
]

EXTENDED_DISEASES_DATA: List[Dict] = [
    # ---------------- RICE ----------------
    {
        "plant": "Rice",
        "class_label": "Rice___Leaf_blast",
        "name": "Rice Leaf Blast",
        "scientific_name": "Magnaporthe oryzae",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": "Destructive fungal disease of paddy producing spindle- or diamond-shaped lesions with gray-white centers and reddish-brown margins.",
        "causes": "Favored by high nitrogen fertilization, prolonged dew/fog, aerobic upland stress, and susceptible rice cultivars.",
        "prevention": "Plant blast-resistant rice varieties, avoid excessive split nitrogen doses, and maintain uniform flood water depth.",
        "agricultural_practices": "Destroy infected rice straw after harvest and avoid late-season dense transplanting.",
        "expert_consultation_advice": "URGENT: Consult a rice agronomist immediately if lesions approach the flag leaf or panicle neck.",
        "symptoms": [
            ("Diamond Spindle Lesions", "Elliptical spots tapering at both ends with ash-gray centers and brown borders.", "Leaf"),
            ("Neck & Node Rot", "Darkened panicle neck leading to empty chalky grains ('white heads').", "Stem"),
        ],
        "treatments": [
            ("Cultural", "Balanced Nitrogen & Water", "Split nitrogen applications conservatively and keep paddy fields flooded rather than moisture-stressed.", "Excessive lush growth dramatically worsens blast."),
            ("Chemical Guidance", "Extension-Guided Blast Fungicide", "Use locally approved systemic blast fungicides only at booting/heading thresholds per extension advisories.", "Follow local label dosage and harvest intervals."),
        ],
    },
    {
        "plant": "Rice",
        "class_label": "Rice___Brown_spot",
        "name": "Rice Brown Spot",
        "scientific_name": "Bipolaris oryzae",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": "Fungal leaf spot associated with nutrient-deficient or drought-stressed soils, producing oval sesame-seed-like brown spots.",
        "causes": "Seed-borne and debris-borne fungus thriving in potassium-, silicon-, or nitrogen-poor paddy soils.",
        "prevention": "Use certified clean seed, apply balanced NPK + silicate amendments, and correct soil nutrient deficiencies.",
        "agricultural_practices": "Perform soil testing prior to transplanting and manage irrigation steadily.",
        "expert_consultation_advice": "Consult a soil/crop extension specialist if brown spot recurs annually across the field.",
        "symptoms": [
            ("Sesame-Shaped Oval Spots", "Numerous dark brown oval spots with lighter gray centers and yellow halos.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Soil Fertility Correction", "Correct potassium and silicon deficiencies based on soil test recommendations.", "Healthy balanced rice resists Bipolaris infection."),
            ("Preventive", "Hot-Water / Clean Seed", "Sow healthy, treated certified seed from disease-free plots.", "Verify seed health before nursery sowing."),
        ],
    },
    {
        "plant": "Rice",
        "class_label": "Rice___Bacterial_leaf_blight",
        "name": "Rice Bacterial Leaf Blight",
        "scientific_name": "Xanthomonas oryzae pv. oryzae",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Vascular bacterial blight causing wavy yellow-white leaf tip drying and seedling wilting ('kresek') during typhoon/monsoon winds.",
        "causes": "Bacterium enters through leaf wounds or hydathodes during driving rain and high temperatures (25-34 C).",
        "prevention": "Grow Xa-gene resistant rice varieties, drain standing flood water temporarily during outbreaks, and control weeds.",
        "agricultural_practices": "Avoid clipping seedling leaf tips before transplanting and skip top-dressing nitrogen during active blight.",
        "expert_consultation_advice": "Contact paddy extension specialists to distinguish bacterial blight from physiological tip burn.",
        "symptoms": [
            ("Wavy Marginal Blight", "Water-soaked stripes along leaf edges turning pale yellow then straw-white with wavy borders.", "Leaf"),
            ("Milky Bacterial Ooze", "Turbid yellowish droplets visible on fresh morning lesions.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Field Drainage & Sanitation", "Drain excess water temporarily and remove infected weed hosts along bunds.", "Do not spray unnecessary fungicides—this is bacterial."),
        ],
    },
    {
        "plant": "Rice",
        "class_label": "Rice___healthy",
        "name": "Healthy Rice Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy erect green paddy leaf blade without diamond blast lesions, brown spots, or wavy marginal blight.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain balanced fertilization, clean bunds, and proper spacing.",
        "agricultural_practices": "Scout paddy fields weekly from tillering to booting stage.",
        "expert_consultation_advice": "Seek advice if stunting or yellowing suggests tungro or zinc deficiency.",
        "symptoms": [("Healthy Paddy Blade", "Uniform vibrant green leaf with intact margins.", "Leaf")],
        "treatments": [("Preventive", "Standard Paddy Care", "Continue scheduled irrigation and nutrient management.", "No treatment required.")],
    },

    # ---------------- WHEAT ----------------
    {
        "plant": "Wheat",
        "class_label": "Wheat___Leaf_rust",
        "name": "Wheat Leaf (Brown) Rust",
        "scientific_name": "Puccinia triticina",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Fungal rust producing small round orange-brown uredinial pustules scattered irregularly across upper wheat leaf surfaces.",
        "causes": "Wind-borne rust spores infect leaves at 15-22 C with evening dew.",
        "prevention": "Sow regionally adapted rust-resistant wheat varieties and eliminate volunteer wheat before planting.",
        "agricultural_practices": "Scout flag leaves from stem elongation through grain fill.",
        "expert_consultation_advice": "Consult a cereal agronomist if pustules exceed 5% severity on the flag leaf before milk stage.",
        "symptoms": [
            ("Orange-Brown Pustules", "Small circular powdery orange-red pustules scattered without forming stripes.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Resistant Wheat Cultivars", "Rotate diverse Lr-resistance varieties across seasons to prevent race breakdown.", "Primary sustainable defense."),
            ("Chemical Guidance", "Flag-Leaf Fungicide Timing", "If susceptible cultivars show early flag-leaf rust, follow extension guidance on labeled triazole/strobilurin options.", "Observe pre-harvest intervals strictly."),
        ],
    },
    {
        "plant": "Wheat",
        "class_label": "Wheat___Yellow_Stripe_rust",
        "name": "Wheat Yellow (Stripe) Rust",
        "scientific_name": "Puccinia striiformis",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": "Cool-weather fungal rust forming bright yellow-orange pustules arranged in long narrow stripes between leaf veins.",
        "causes": "Thrives in cool (10-16 C), damp spring or winter conditions and spreads rapidly via wind.",
        "prevention": "Select stripe-rust-resistant wheat cultivars and monitor early cold-season hotspots.",
        "agricultural_practices": "Destroy green-bridge volunteer wheat plants between harvest and autumn sowing.",
        "expert_consultation_advice": "URGENT: Notify regional cereal disease monitors upon observing yellow stripe rust hotspots.",
        "symptoms": [
            ("Linear Yellow Stripes", "Bright yellow powdery pustule rows aligned parallel to leaf veins.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Resistant Seeds & Green-Bridge Control", "Plant Yr-resistant varieties and remove off-season volunteer cereals.", "Reduces early epidemic onset."),
            ("Chemical Guidance", "Early Hotspot Treatment", "Consult local agricultural extension promptly for approved rust-active protectants if threshold is crossed.", "Adhere strictly to local label rates."),
        ],
    },
    {
        "plant": "Wheat",
        "class_label": "Wheat___healthy",
        "name": "Healthy Wheat Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy green cereal wheat leaf free of orange or yellow rust pustules.",
        "causes": "No foliar disease detected.",
        "prevention": "Continue routine scouting and balanced nitrogen/sulfur nutrition.",
        "agricultural_practices": "Inspect flag leaves weekly during heading.",
        "expert_consultation_advice": "Consult an agronomist if powdery mildew or head blight symptoms appear.",
        "symptoms": [("Healthy Flag Leaf", "Uniform green blade with clean parallel veins.", "Leaf")],
        "treatments": [("Preventive", "Routine Cereal Management", "Maintain optimal weed control and moisture.", "No treatment needed.")],
    },

    # ---------------- SOYBEAN ----------------
    {
        "plant": "Soybean",
        "class_label": "Soybean___Frogeye_leaf_spot",
        "name": "Soybean Frogeye Leaf Spot",
        "scientific_name": "Cercospora sojina",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": "Fungal disease producing circular-to-angular gray centers surrounded by distinct reddish-purple margins ('frogeye' pattern).",
        "causes": "Survives in soybean residue and seed; spreads during warm, humid weather onto young expanding upper leaves.",
        "prevention": "Plant Rcs-resistant soybean varieties, rotate with corn/cereals, and sow pathogen-free seed.",
        "agricultural_practices": "Scout upper canopy at R1-R3 reproductive stages.",
        "expert_consultation_advice": "Consult an agronomist because QoI (strobilurin) fungicide resistance is widespread in Cercospora sojina.",
        "symptoms": [
            ("Gray-Center Purple-Border Spots", "Distinct circular lesions with light gray centers and dark reddish-brown rims.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Rotation & Resistant Seed", "Rotate out of soybeans for 1-2 years and pick resistant genetics.", "Most reliable control."),
            ("Chemical Guidance", "Resistance-Aware Management", "If spraying at R3, check local extension advisories for non-resistant FRAC mode mixtures.", "Follow local labels carefully."),
        ],
    },
    {
        "plant": "Soybean",
        "class_label": "Soybean___Bacterial_blight",
        "name": "Soybean Bacterial Blight",
        "scientific_name": "Pseudomonas savastanoi pv. glycinea",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "Low",
        "description": "Common early-season bacterial spot producing angular brown lesions with yellow halos that tear in wind to give leaves a tattered appearance.",
        "causes": "Splashed from crop debris onto upper leaves during cool rainy thunderstorms.",
        "prevention": "Rotate crops, use clean seed, and avoid cultivating fields while foliage is wet.",
        "agricultural_practices": "Warm dry summer weather naturally halts upward progression.",
        "expert_consultation_advice": "Confirm if symptoms are bacterial blight before considering sprays—fungicides are ineffective.",
        "symptoms": [
            ("Angular Halos & Tattered Leaves", "Small water-soaked angular spots turning dark brown with bright yellow halos and ragged tears.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Avoid Wet-Field Cultivation", "Stay out of fields when dew or rain wets leaves; rotate crops.", "Usually outgrown in warm weather; fungicides do not work."),
        ],
    },
    {
        "plant": "Soybean",
        "class_label": "Soybean___healthy",
        "name": "Healthy Soybean Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy trifoliate soybean leaf displaying rich green color without frogeye spots or tattered blight.",
        "causes": "No pathogen detected.",
        "prevention": "Continue crop rotation and regular R1-R5 canopy scouting.",
        "agricultural_practices": "Monitor pod set and moisture stress.",
        "expert_consultation_advice": "Consult an extension advisor if sudden death syndrome or rust occurs.",
        "symptoms": [("Healthy Trifoliate Leaf", "Smooth, unblemished green leaflets.", "Leaf")],
        "treatments": [("Preventive", "Standard Legume Care", "Maintain soil pH and Rhizobium nodulation.", "No treatment required.")],
    },

    # ---------------- PEACH ----------------
    {
        "plant": "Peach",
        "class_label": "Peach___Bacterial_spot",
        "name": "Peach Bacterial Spot",
        "scientific_name": "Xanthomonas arboricola pv. pruni",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Serious stone-fruit bacterial disease causing angular purple-black spots that drop out ('shot-hole') and deep fruit pitting.",
        "causes": "Overwinters in twig cankers and spreads via wind-driven spring rain, especially in sandy orchard soils.",
        "prevention": "Plant resistant peach cultivars and establish windbreaks to reduce sand-blasting wounds.",
        "agricultural_practices": "Maintain balanced tree vigor and avoid excessive nitrogen.",
        "expert_consultation_advice": "Consult a stone-fruit extension specialist for delayed-dormant copper programs.",
        "symptoms": [
            ("Shot-Hole Leaf Perforations", "Small angular dark spots near leaf tips/midribs that turn yellow and drop out, leaving holes.", "Leaf"),
            ("Cracked Fruit Pits", "Sunken dark craters on developing peach skin.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Cultivar Selection & Windbreaks", "Choose resistant varieties and minimize wind-blown sand injury.", "Reduces bacterial entry points."),
            ("Chemical Guidance", "Dormant & Cover Guidance", "Follow local orchard extension schedules for registered dormant copper applications.", "Follow local label precautions to avoid leaf phytotoxicity."),
        ],
    },
    {
        "plant": "Peach",
        "class_label": "Peach___healthy",
        "name": "Healthy Peach Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy lance-shaped peach leaf with clean serrated edges and no shot-hole perforations.",
        "causes": "No pathogen detected.",
        "prevention": "Practice dormant pruning and orchard sanitation.",
        "agricultural_practices": "Monitor shoots in spring for curl or bacterial spots.",
        "expert_consultation_advice": "Consult an orchard advisor if leaf curl puckering appears early in spring.",
        "symptoms": [("Healthy Lanceolate Leaf", "Smooth vibrant green foliage without holes or lesions.", "Leaf")],
        "treatments": [("Preventive", "Routine Orchard Care", "Maintain mulching and drip irrigation.", "No intervention needed.")],
    },

    # ---------------- CHERRY ----------------
    {
        "plant": "Cherry",
        "class_label": "Cherry_(including_sour)___Powdery_mildew",
        "name": "Cherry Powdery Mildew",
        "scientific_name": "Podosphaera clandestina",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": "Fungal disease covering young cherry leaves and shoot tips with a white powdery mycelial coating and upward leaf curling.",
        "causes": "Overwinters in buds and spreads rapidly in warm days with high night humidity without requiring free rain.",
        "prevention": "Prune water sprouts and open orchard canopies for sunlight and airflow; avoid excessive summer nitrogen.",
        "agricultural_practices": "Control root suckers and inspect shaded inner canopy shoots weekly.",
        "expert_consultation_advice": "Contact an orchard advisor if mildew spreads onto ripening cherries.",
        "symptoms": [
            ("White Powdery Coating", "Talcum-like white fungal patches on leaf undersides and young shoots.", "Leaf"),
            ("Upward Leaf Curling", "Affected terminal leaves pucker, cup upward, and turn pale.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Sucker Removal & Pruning", "Prune out succulent water sprouts and open tree centers.", "Improves air circulation and spray coverage if needed."),
            ("Chemical Guidance", "Registered Mildew Protectants", "Rotate FRAC groups per local stone-fruit extension guides if shoots are heavily affected.", "Follow local agricultural labels strictly."),
        ],
    },
    {
        "plant": "Cherry",
        "class_label": "Cherry_(including_sour)___healthy",
        "name": "Healthy Cherry Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy glossy green cherry leaf free of white powdery mildew or leaf spot.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain open pruning and clean orchard floor.",
        "agricultural_practices": "Scout young shoot tips after petal fall.",
        "expert_consultation_advice": "Consult a specialist if gummosis or cherry leaf spot yellowing develops.",
        "symptoms": [("Healthy Glossy Leaf", "Flat dark-green serrated blade without white powder.", "Leaf")],
        "treatments": [("Preventive", "Orchard Maintenance", "Continue drip watering and annual pruning.", "No treatment needed.")],
    },

    # ---------------- ORANGE (CITRUS) ----------------
    {
        "plant": "Orange",
        "class_label": "Orange___Haunglongbing_(Citrus_greening)",
        "name": "Citrus Greening (Huanglongbing / HLB)",
        "scientific_name": "Candidatus Liberibacter asiaticus",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": "Quarantine vascular bacterial disease causing asymmetric blotchy mottling across citrus leaf veins, twig dieback, and bitter lopsided green fruit.",
        "causes": "Transmitted by Asian citrus psyllids (Diaphorina citri) or infected grafting budwood.",
        "prevention": "Use certified screenhouse-grown nursery trees and monitor/manage citrus psyllid vectors aggressively.",
        "agricultural_practices": "Do not move uncertified citrus budwood across regions; test suspicious trees via PCR.",
        "expert_consultation_advice": "URGENT REGULATORY NOTICE: Report suspected Citrus Greening immediately to state/national agriculture authorities.",
        "symptoms": [
            ("Asymmetric Blotchy Mottle", "Irregular pale-yellow patches that cross the midrib asymmetrically (unlike symmetric zinc deficiency).", "Leaf"),
            ("Lopsided Bitter Fruit", "Small poorly colored fruit remaining green at the stylar end.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Certified Nursery Stock & Vector Control", "Plant only certified HLB-free trees and manage psyllid insects per regional eradication protocols.", "There is no proven cure once a tree is systemically infected."),
        ],
    },
    {
        "plant": "Orange",
        "class_label": "Citrus___Canker",
        "name": "Citrus Bacterial Canker",
        "scientific_name": "Xanthomonas citri subsp. citri",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Contagious bacterial infection producing raised corky crater-like lesions surrounded by bright yellow halos on leaves, twigs, and citrus rind.",
        "causes": "Wind-driven rain and citrus leafminer feeding wounds rapidly spread bacteria across groves.",
        "prevention": "Install orchard windbreaks, control citrus leafminer, and sanitize harvesting equipment and crates.",
        "agricultural_practices": "Avoid pruning or picking citrus while canopies are wet.",
        "expert_consultation_advice": "Check local quarantine rules and consult citrus extension officers immediately.",
        "symptoms": [
            ("Corky Raised Halos", "Tan raised pustules visible on both sides of the leaf, encircled by water-soaked yellow rings.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Windbreaks & Leafminer IPM", "Reduce wind-driven rain splash and manage leafminer galleries on young flush.", "Sanitize tools between trees."),
            ("Chemical Guidance", "Protective Copper Advisories", "Follow local citrus extension guidance on copper-based protectants during young leaf flush.", "Observe local labels strictly."),
        ],
    },
    {
        "plant": "Orange",
        "class_label": "Orange___healthy",
        "name": "Healthy Citrus / Orange Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy glossy citrus leaf with winged petiole and uniform deep-green color free of blotchy mottling or corky cankers.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain micronutrient balance (zinc/iron/magnesium) and scout young flush for psyllids and leafminers.",
        "agricultural_practices": "Irrigate consistently and keep root zones mulched.",
        "expert_consultation_advice": "Consult a citrus specialist if symmetric interveinal chlorosis suggests micronutrient deficiency.",
        "symptoms": [("Healthy Citrus Foliage", "Waxy deep-green leaf without asymmetric yellow blotches or corky spots.", "Leaf")],
        "treatments": [("Preventive", "Citrus Orchard Hygiene", "Use clean tools and balanced fertigation.", "No treatment needed.")],
    },

    # ---------------- BANANA ----------------
    {
        "plant": "Banana",
        "class_label": "Banana___Sigatoka_leaf_spot",
        "name": "Banana Sigatoka Leaf Spot",
        "scientific_name": "Pseudocercospora fijiensis / P. musae",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Fungal foliar disease starting as tiny reddish-brown streaks parallel to leaf veins that expand into dark necrotic patches, reducing bunch weight.",
        "causes": "Spores spread by wind and rain splash under warm tropical temperatures (>25 C) and high humidity.",
        "prevention": "De-leaf severely necrotic lower leaves, improve field drainage, and maintain proper mat spacing.",
        "agricultural_practices": "Apply balanced potassium nutrition and avoid waterlogging.",
        "expert_consultation_advice": "Consult a tropical horticulturist if fewer than 8 functional green leaves remain at flowering.",
        "symptoms": [
            ("Parallel Rusty Streaks", "Narrow dark-reddish streaks running parallel to secondary leaf veins.", "Leaf"),
            ("Dry Scorched Leaf Margins", "Streaks coalesce into large black-brown dead areas bordered by yellow margins.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Sanitary De-Leafing & Drainage", "Trim and remove necrotic leaf portions promptly and keep drainage channels clear.", "Lowers local ascospore release."),
            ("Chemical Guidance", "Extension-Guided Spray Rotation", "Commercial plantations follow local banana board resistance-rotation schedules.", "Follow registered local labels strictly."),
        ],
    },
    {
        "plant": "Banana",
        "class_label": "Banana___Panama_wilt",
        "name": "Banana Panama (Fusarium) Wilt",
        "scientific_name": "Fusarium oxysporum f. sp. cubense",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": "Lethal soil-borne vascular wilt causing progressive yellowing from older outer leaves inward, petiole buckling, and reddish-brown pseudostem discoloration.",
        "causes": "Persistent chlamydospores survive decades in soil and spread on infected suckers, muddy boots, tools, and flood water.",
        "prevention": "Plant certified tissue-culture banana plantlets, enforce strict farm biosecurity footbaths, and choose resistant cultivars.",
        "agricultural_practices": "Never move soil or suckers from wilt-affected mats to clean blocks.",
        "expert_consultation_advice": "URGENT: Contact plant quarantine / extension services immediately to test for Tropical Race 4 (TR4).",
        "symptoms": [
            ("Outer-to-Inner Yellowing", "Bright yellow margins on oldest lower leaves collapsing around the pseudostem like a skirt.", "Leaf"),
            ("Pseudostem Splitting", "Longitudinal splitting near the base and internal brown vascular streaks.", "Stem"),
        ],
        "treatments": [
            ("Cultural", "Strict Quarantine & Tissue Culture", "Isolate affected mats, disinfect boots/tools, and replant only resistant tissue-culture varieties.", "Chemical fungicides cannot eradicate soil-borne Fusarium wilt."),
        ],
    },
    {
        "plant": "Banana",
        "class_label": "Banana___healthy",
        "name": "Healthy Banana Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy broad green banana lamina without Sigatoka streaks or Fusarium marginal yellowing.",
        "causes": "No disease detected.",
        "prevention": "Use disease-free tissue-culture suckers, drip irrigation, and good drainage.",
        "agricultural_practices": "Maintain 10-12 healthy leaves through bunch emergence.",
        "expert_consultation_advice": "Consult a specialist if bunchy top stunting or aphid colonies appear.",
        "symptoms": [("Healthy Broad Lamina", "Even green leaf surface with clean parallel venation.", "Leaf")],
        "treatments": [("Preventive", "Clean Mat Management", "Desucker excess shoots and mulch base.", "No treatment needed.")],
    },

    # ---------------- MANGO ----------------
    {
        "plant": "Mango",
        "class_label": "Mango___Anthracnose",
        "name": "Mango Anthracnose",
        "scientific_name": "Colletotrichum gloeosporioides",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Major fungal disease of humid mango regions causing dark sunken irregular spots on young leaves, blossom blight, and post-harvest fruit rot.",
        "causes": "Spores splash from dead twigs and infected foliage during warm rains and heavy morning dew.",
        "prevention": "Prune dead twigs and open tree canopies after harvest; avoid locating orchards in foggy low-lying pockets.",
        "agricultural_practices": "Clear fallen leaves and mummified panicles under trees.",
        "expert_consultation_advice": "Consult a fruit pathologist before flowering flush if blossom blight occurs frequently.",
        "symptoms": [
            ("Irregular Dark Necrotic Spots", "Brown-black irregular leaf spots that tear and drop out as leaves mature.", "Leaf"),
            ("Blossom & Fruit Tear-Stains", "Blackened panicles and dark sunken post-harvest spots on ripe mangoes.", "Fruit"),
        ],
        "treatments": [
            ("Cultural", "Post-Harvest Pruning & Sanitation", "Prune interior crossing branches and dead panicle stalks to boost sunlight and airflow.", "Reduces humidity inside the canopy."),
            ("Chemical Guidance", "Pre-Flowering to Fruit-Set Protection", "Consult local horticulture extension guides for approved protectants during flush/bloom rain events.", "Observe pre-harvest intervals strictly."),
        ],
    },
    {
        "plant": "Mango",
        "class_label": "Mango___Powdery_mildew",
        "name": "Mango Powdery Mildew",
        "scientific_name": "Pseudoidium anacardii (Oidium mangiferae)",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Fungal infection coating panicle flowers, young fruitlets, and tender leaves with white-gray powdery spores causing heavy flower and fruit drop.",
        "causes": "Cool nights followed by warm dry days and light misty weather during mango flowering favor rapid airborne spore spread.",
        "prevention": "Prune dense canopies for sunlight penetration and monitor orchards closely at panicle emergence.",
        "agricultural_practices": "Scout inflorescences twice weekly from bud burst through pea-sized fruit set.",
        "expert_consultation_advice": "Seek horticultural guidance immediately when white powder appears on flower panicles.",
        "symptoms": [
            ("White Floury Coating", "Grayish-white powdery fungal growth on young leaves and flower panicles.", "Leaf"),
            ("Premature Flower Drop", "Infected panicles brown, dry, and shed tiny developing fruits.", "Whole Plant"),
        ],
        "treatments": [
            ("Cultural", "Canopy Light Penetration", "Thin overcrowded limbs post-harvest to lower overnight panicle humidity.", "Improves spray uniformity if needed."),
            ("Chemical Guidance", "Extension-Guided Sulfur / Mildew Control", "Apply locally approved mildew protectants at flowering onset only per local extension timing and temperature safety.", "Avoid sulfur sprays in extreme midday heat to prevent scorch."),
        ],
    },
    {
        "plant": "Mango",
        "class_label": "Mango___healthy",
        "name": "Healthy Mango Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy leathery mango leaf free of dark anthracnose patches or white powdery mildew.",
        "causes": "No pathogen detected.",
        "prevention": "Continue annual structural pruning and orchard floor hygiene.",
        "agricultural_practices": "Inspect new bronze/green vegetative flushes and panicles regularly.",
        "expert_consultation_advice": "Consult a specialist if malformation of shoots or hoppers is observed.",
        "symptoms": [("Healthy Leathery Leaf", "Smooth, intact green blade without necrotic tears.", "Leaf")],
        "treatments": [("Preventive", "Orchard Hygiene", "Maintain balanced NPK and zinc/boron nutrition.", "No treatment needed.")],
    },

    # ---------------- COTTON ----------------
    {
        "plant": "Cotton",
        "class_label": "Cotton___Bacterial_blight",
        "name": "Cotton Bacterial Blight (Angular Leaf Spot)",
        "scientific_name": "Xanthomonas citri pv. malvacearum",
        "disease_category": "Bacterial",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Bacterial disease producing dark water-soaked angular spots bounded by leaf veins ('angular leaf spot') and black stem/boll rot ('black arm').",
        "causes": "Seed-borne and residue-borne bacteria spread rapidly during monsoon storms and hail/wind damage.",
        "prevention": "Plant blight-resistant cotton hybrids, use acid-delinted certified seed, and practice 2-year crop rotation.",
        "agricultural_practices": "Destroy post-harvest cotton stalks promptly and avoid excessive nitrogen.",
        "expert_consultation_advice": "Consult a cotton agronomist if black-arm stem lesions or boll rot appear.",
        "symptoms": [
            ("Vein-Bounded Angular Spots", "Translucent dark green angular patches turning black-brown and papery on leaf undersides.", "Leaf"),
            ("Black Arm Stem Lesions", "Elongated black sunken streaks along petioles and stems.", "Stem"),
        ],
        "treatments": [
            ("Cultural", "Clean Seed & Stalk Destruction", "Use certified resistant seed and shred/incorporate infected crop debris after harvest.", "Reduces overwintering inoculum."),
        ],
    },
    {
        "plant": "Cotton",
        "class_label": "Cotton___Alternaria_leaf_spot",
        "name": "Cotton Alternaria Leaf Spot",
        "scientific_name": "Alternaria macrospora",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": "Fungal spot forming circular brown lesions with concentric target rings and purple borders, especially on potassium-stressed mature cotton leaves.",
        "causes": "Warm humid conditions paired with heavy boll load and potassium deficiency accelerate lower-leaf infection.",
        "prevention": "Maintain adequate soil potassium fertility, rotate crops, and eliminate crop residue.",
        "agricultural_practices": "Avoid late-season drought stress and excessive canopy crowding.",
        "expert_consultation_advice": "Check leaf potassium status with an agronomist if premature defoliation begins before boll opening.",
        "symptoms": [
            ("Concentric Brown Rings", "Circular tan-to-brown spots with faint concentric rings and dark margins.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Potassium Fertility & Rotation", "Ensure adequate potash fertilization and rotate cotton with cereals.", "Strongly reduces Alternaria susceptibility."),
        ],
    },
    {
        "plant": "Cotton",
        "class_label": "Cotton___healthy",
        "name": "Healthy Cotton Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy lobed cotton leaf with clean green lamina and no angular bacterial spots or concentric Alternaria lesions.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain balanced nutrition, bollworm/sucking-pest IPM, and clean field borders.",
        "agricultural_practices": "Scout weekly during squaring and boll development.",
        "expert_consultation_advice": "Consult an agronomist if reddening or leaf curl (CLCuV) is noticed.",
        "symptoms": [("Healthy Lobed Leaf", "Intact green leaf surfaces with clean veins.", "Leaf")],
        "treatments": [("Preventive", "Standard Cotton IPM", "Continue balanced soil moisture and scouting.", "No treatment needed.")],
    },

    # ---------------- SUGARCANE ----------------
    {
        "plant": "Sugarcane",
        "class_label": "Sugarcane___Red_rot",
        "name": "Sugarcane Red Rot",
        "scientific_name": "Colletotrichum falcatum",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": "Known as the 'cancer of sugarcane', red rot causes dark reddish midrib lesions on leaves, third-leaf yellowing/drying, and sour-smelling red internal stalk tissue with white cross-bands.",
        "causes": "Transmitted primarily through infected seed setts and irrigation water in waterlogged soils.",
        "prevention": "Plant certified disease-free seed setts from healthy nurseries, select resistant varieties, and rotate heavily infested fields.",
        "agricultural_practices": "Avoid ratooning fields where red rot appeared and ensure rapid field drainage.",
        "expert_consultation_advice": "URGENT: Split suspect stalks lengthwise and consult a sugarcane specialist immediately if internal red-with-white-bands tissue is seen.",
        "symptoms": [
            ("Reddish Midrib Lesions", "Dark red elongated streaks along the upper leaf midrib turning straw-colored with black fruiting dots.", "Leaf"),
            ("Internal Red & White Stalk Rot", "Dull red internal cane tissue interrupted by characteristic white transverse bands and alcoholic odor.", "Stem"),
        ],
        "treatments": [
            ("Cultural", "Healthy Seed Nursery & Rogueing", "Uproot and burn affected clumps; replant only certified heat/moist-air treated setts of resistant varieties.", "Never take seed setts from affected fields."),
        ],
    },
    {
        "plant": "Sugarcane",
        "class_label": "Sugarcane___Mosaic",
        "name": "Sugarcane Mosaic Virus",
        "scientific_name": "Sugarcane mosaic virus (Potyvirus)",
        "disease_category": "Viral",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": "Aphid- and sett-transmitted viral infection creating pale yellow-green streaks alternating with normal dark green islands on young sugarcane leaves.",
        "causes": "Spread by infected planting setts and sap-feeding aphid vectors from sorghum, maize, and grass weeds.",
        "prevention": "Plant mosaic-resistant cane cultivars, rogue symptomatic young shoots, and control grassy weeds.",
        "agricultural_practices": "Source planting material exclusively from virus-indexed foundation seed nurseries.",
        "expert_consultation_advice": "Consult a sugarcane breeder/pathologist when choosing replacement resistant varieties.",
        "symptoms": [
            ("Broken Chlorotic Streaks", "Irregular pale-green or yellowish mottling streaks parallel to leaf veins, clearest on youngest leaves.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Virus-Free Setts & Rogueing", "Remove symptomatic clumps early in seed nurseries and avoid planting near infected maize/sorghum.", "No chemical cure exists for plant viruses."),
        ],
    },
    {
        "plant": "Sugarcane",
        "class_label": "Sugarcane___healthy",
        "name": "Healthy Sugarcane Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy long green sugarcane blade with clean pale midrib and no red rot streaks or viral mosaic mottling.",
        "causes": "No pathogen detected.",
        "prevention": "Use clean foundation setts, trash mulching, and proper drainage.",
        "agricultural_practices": "Inspect young tillers and leaf midribs monthly.",
        "expert_consultation_advice": "Consult an agronomist if grassy shoot or smut whips appear.",
        "symptoms": [("Healthy Cane Blade", "Uniform green strap-like leaf with unblemished midrib.", "Leaf")],
        "treatments": [("Preventive", "Good Cane Agronomy", "Continue balanced fertilization and drainage.", "No treatment needed.")],
    },

    # ---------------- SQUASH ----------------
    {
        "plant": "Squash",
        "class_label": "Squash___Powdery_mildew",
        "name": "Squash Powdery Mildew",
        "scientific_name": "Podosphaera xanthii / Erysiphe cichoracearum",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Moderate",
        "description": "Widespread cucurbit fungal disease forming dusty white talcum-like spots on both upper and lower squash leaves, leading to premature senescence and sunscald.",
        "causes": "Wind-blown conidia thrive in warm, shaded, high-humidity canopies without needing free water on leaves.",
        "prevention": "Plant PM-resistant squash hybrids, space plants well, and eliminate cucurbit weeds.",
        "agricultural_practices": "Check undersides of older crown leaves weekly once vines begin to run.",
        "expert_consultation_advice": "Consult a vegetable specialist on fungicide resistance management if severe early defoliation occurs.",
        "symptoms": [
            ("White Powdery Patches", "Circular white talcum-like fungal colonies expanding to cover entire upper and lower leaf blades.", "Leaf"),
            ("Leaf Yellowing & Drying", "Heavily colonized leaves turn yellow, brittle, and collapse.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Resistant Varieties & Spacing", "Choose powdery-mildew-tolerant varieties and remove old post-harvest vines promptly.", "Avoid overcrowding vines."),
            ("Chemical Guidance", "Underside-Targeted Protectants", "Where approved, follow vegetable extension guides for approved organic (e.g., potassium bicarbonate/sulfur per label) or systemic options.", "Avoid spraying sulfur during hot weather (>32 C) to prevent leaf burn."),
        ],
    },
    {
        "plant": "Squash",
        "class_label": "Squash___healthy",
        "name": "Healthy Squash Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy broad cucurbit leaf free of white powdery mildew colonies or downy angular mosaic.",
        "causes": "No pathogen detected.",
        "prevention": "Use drip irrigation, good spacing, and morning watering.",
        "agricultural_practices": "Inspect lower shaded leaves weekly during fruiting.",
        "expert_consultation_advice": "Seek advice if silverleafing or viral distortion appears.",
        "symptoms": [("Healthy Cucurbit Leaf", "Rich green textured leaf without white powder.", "Leaf")],
        "treatments": [("Preventive", "Routine Vegetable Care", "Maintain consistent watering and pollinator-safe pest control.", "No treatment needed.")],
    },

    # ---------------- GROUNDNUT ----------------
    {
        "plant": "Groundnut",
        "class_label": "Groundnut___Early_leaf_spot",
        "name": "Groundnut (Peanut) Early Leaf Spot",
        "scientific_name": "Passalora arachidicola (Cercospora arachidicola)",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Fungal tikka leaf spot causing reddish-brown circular lesions surrounded by bright yellow halos on upper groundnut leaflets.",
        "causes": "Survives in peanut crop residue and spreads via rain splash and wind during warm humid growing seasons.",
        "prevention": "Practice 2-3 year crop rotation with cereals, bury crop debris after harvest, and plant tolerant cultivars.",
        "agricultural_practices": "Eliminate volunteer peanut plants before sowing.",
        "expert_consultation_advice": "Consult an oilseed agronomist if leaf spot reaches mid-canopy before pod filling.",
        "symptoms": [
            ("Yellow-Halo Brown Spots", "Dark brown to reddish-brown circular spots (1-10 mm) bordered by prominent yellow halos.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Crop Rotation & Residue Burial", "Rotate groundnut with maize, sorghum, or pearl millet to break spore survival.", "Reduces early tikka severity dramatically."),
            ("Chemical Guidance", "Extension-Timed Protectants", "Consult local oilseed extension advisories for threshold-based protectant schedules.", "Follow local product labels strictly."),
        ],
    },
    {
        "plant": "Groundnut",
        "class_label": "Groundnut___Rust",
        "name": "Groundnut Rust",
        "scientific_name": "Puccinia arachidis",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "High",
        "description": "Fungal rust forming orange-red raised pustules primarily on the underside of groundnut leaflets, causing leaves to curl and dry while remaining attached.",
        "causes": "Wind-borne urediniospores infect during warm (20-30 C) humid weather, frequently alongside late leaf spot.",
        "prevention": "Select rust-tolerant groundnut varieties and avoid overlapping sequential plantings nearby.",
        "agricultural_practices": "Destroy off-season volunteer groundnut plants.",
        "expert_consultation_advice": "Seek extension advice if rust pustules appear prior to 60 days after sowing.",
        "symptoms": [
            ("Orange Underside Pustules", "Tiny orange-red erumpent pustules turning dark cinnamon-brown on lower leaflet surfaces.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Tolerant Varieties & Time-Isolation", "Sow resistant varieties synchronously within a region to break continuous spore bridges.", "Limits airborne rust buildup."),
            ("Chemical Guidance", "Registered Rust Protectants", "Use locally recommended options only per extension advisories when disease pressure warrants.", "Follow local label instructions."),
        ],
    },
    {
        "plant": "Groundnut",
        "class_label": "Groundnut___healthy",
        "name": "Healthy Groundnut Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy tetrafoliate groundnut leaf free of tikka spots or orange rust pustules.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain crop rotation, gypsum/calcium availability at pegging, and clean borders.",
        "agricultural_practices": "Scout both upper and lower leaflet surfaces weekly.",
        "expert_consultation_advice": "Consult an agronomist if bud necrosis virus or collar rot is noticed.",
        "symptoms": [("Healthy Tetrafoliate Leaf", "Clean oval green leaflets without halos or pustules.", "Leaf")],
        "treatments": [("Preventive", "Standard Oilseed Agronomy", "Continue balanced nutrition and weed control.", "No treatment needed.")],
    },

    # ---------------- COFFEE ----------------
    {
        "plant": "Coffee",
        "class_label": "Coffee___Leaf_rust",
        "name": "Coffee Leaf Rust",
        "scientific_name": "Hemileia vastatrix",
        "disease_category": "Fungal",
        "is_healthy": False,
        "severity_level": "Critical",
        "description": "Historically devastating fungal disease of Arabica coffee producing pale yellow upper spots and bright orange powdery spore masses on leaf undersides.",
        "causes": "Splash-dispersed spores germinate in leaf-underside moisture films at 21-25 C, exacerbated by heavy crop loads and poor shade airflow.",
        "prevention": "Plant rust-resistant Arabica/Robusta hybrids, manage shade canopy density, and prune suckers for airflow.",
        "agricultural_practices": "Maintain balanced tree nutrition so heavy fruiting trees do not exhaust reserves.",
        "expert_consultation_advice": "Consult a coffee board agronomist before monsoon onset for preventive estate management.",
        "symptoms": [
            ("Yellow Upper Chlorotic Spots", "Small pale yellow spots on upper leaves that enlarge and coalesce.", "Leaf"),
            ("Orange Powdery Underside Dust", "Powdery yellow-orange urediniospore clusters strictly on the lower leaf surface.", "Leaf"),
        ],
        "treatments": [
            ("Cultural", "Shade & Pruning Management", "Regulate shade trees and prune interior suckers to speed foliar drying.", "Avoid heavy over-bearing stress."),
            ("Chemical Guidance", "Estate Extension Copper/Systemic Guidance", "Follow regional coffee research institute advisories for timed pre-/post-monsoon protection.", "Adhere strictly to export/local residue limits and labels."),
        ],
    },
    {
        "plant": "Coffee",
        "class_label": "Coffee___healthy",
        "name": "Healthy Coffee Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy glossy dark-green coffee leaf with wavy margins and clean undersides free of orange rust powder.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain regulated shade, organic mulching, and annual pruning.",
        "agricultural_practices": "Inspect lower shaded branches at the start of rainy seasons.",
        "expert_consultation_advice": "Consult a plantation advisor if berry disease or stem borer damage appears.",
        "symptoms": [("Healthy Glossy Coffee Leaf", "Deep green waxy leaf free of yellow spots or orange powder.", "Leaf")],
        "treatments": [("Preventive", "Estate Shade & Nutrition", "Continue balanced organic mulch and shade regulation.", "No treatment needed.")],
    },

    # ---------------- BLUEBERRY ----------------
    {
        "plant": "Blueberry",
        "class_label": "Blueberry___healthy",
        "name": "Healthy Blueberry Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy elliptical blueberry leaf with uniform green color and clean margins.",
        "causes": "No pathogen detected.",
        "prevention": "Maintain acidic soil pH (4.5-5.5), pine-bark mulch, and drip irrigation.",
        "agricultural_practices": "Prune old canes annually to promote canopy airflow.",
        "expert_consultation_advice": "Consult a berry specialist if interveinal iron chlorosis or mummy berry cup symptoms appear.",
        "symptoms": [("Healthy Elliptical Leaf", "Clean green leaf blade without scorch or necrotic spots.", "Leaf")],
        "treatments": [("Preventive", "Acidic Mulch & Pruning", "Maintain soil pH 4.5-5.5 and steady moisture.", "No treatment needed.")],
    },

    # ---------------- RASPBERRY ----------------
    {
        "plant": "Raspberry",
        "class_label": "Raspberry___healthy",
        "name": "Healthy Raspberry Leaf",
        "scientific_name": None,
        "disease_category": "Healthy",
        "is_healthy": True,
        "severity_level": "None",
        "description": "Healthy compound raspberry leaf with serrated leaflets and clean green veins.",
        "causes": "No pathogen detected.",
        "prevention": "Train canes on open trellises, remove spent floricanes, and irrigate at root level.",
        "agricultural_practices": "Maintain weed-free rows and inspect undersides for rust or mites.",
        "expert_consultation_advice": "Consult an extension advisor if cane spur lesions or crumbly berry symptoms occur.",
        "symptoms": [("Healthy Compound Leaflets", "Vibrant green serrated leaflets without rust pustules.", "Leaf")],
        "treatments": [("Preventive", "Trellis & Cane Hygiene", "Remove fruited canes post-harvest.", "No treatment needed.")],
    },
]
