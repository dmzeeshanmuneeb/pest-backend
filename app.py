import os
import requests
from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import tensorflow as tf
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# =========================
# DOWNLOAD MODEL FROM HUGGINGFACE
# =========================

HF_BASE = "https://huggingface.co/dm-zeeshan-muneeb-12/crop-disease-model/resolve/main"
MODEL_PATH  = "/tmp/crop_disease_model.tflite"
LABELS_PATH = "/tmp/classes.txt"

def download_file(url, dest):
    """Download a file from HuggingFace if it doesn't exist yet."""
    if not os.path.exists(dest):
        print(f"Downloading {url} → {dest} ...")
        r = requests.get(url, stream=True, timeout=120)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded {dest} ({os.path.getsize(dest):,} bytes)")
    else:
        print(f"Using cached {dest}")

download_file(f"{HF_BASE}/crop_disease_model.tflite", MODEL_PATH)
download_file(f"{HF_BASE}/classes.txt", LABELS_PATH)

# =========================
# LOAD TFLITE MODEL
# =========================

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# =========================
# LOAD LABELS FROM TXT FILE
# =========================

labels = []
with open(LABELS_PATH, "r") as f:
    for line in f.readlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(" ", 1)
        if len(parts) > 1:
            labels.append(parts[1].strip())

print(f"Loaded {len(labels)} labels")

# =========================
# DISEASE DATABASE
# =========================

DISEASE_DB = {

    # ── APPLE ──────────────────────────────────────────────────────────────────
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease": "Apple Scab",
        "type": "Fungal Disease",
        "health_score": 45,
        "cause": (
            "Caused by the fungus Venturia inaequalis. "
            "Spreads through infected fallen leaves during cool, wet spring weather. "
            "Spores are released during rain and carried by wind to new leaves."
        ),
        "symptoms": (
            "Olive-green to brown velvety spots on leaves and fruit. "
            "Infected fruit becomes deformed and cracked."
        ),
        "cure": (
            "Apply Mancozeb 75% WP (2 g/L) or Captan 50% WP (2.5 g/L) every 7–10 days "
            "starting at green-tip stage. Remove and destroy fallen leaves in autumn."
        ),
        "pesticide": "Mancozeb 75% WP @ 2 g/L  OR  Captan 50% WP @ 2.5 g/L",
        "fertilizer": "Balanced NPK 12:12:17 + Calcium Nitrate to strengthen cell walls",
        "avoid": [
            "Overhead irrigation — wet foliage promotes spore germination",
            "Dense planting — poor air circulation worsens spread",
            "Leaving infected debris on the ground",
        ],
        "changes": [
            "Switch to drip irrigation",
            "Prune for better canopy airflow",
            "Plant scab-resistant varieties (e.g., Liberty, Redfree) in future seasons",
        ],
        "insects": None,
        "insecticide": None,
        "best_planting_months": ["February", "March"],
        "harvest_days": "150–180 days after planting",
        "ideal_temp": "15°C – 24°C",
        "ideal_humidity": "60–70%",
        "severity": "Moderate",
    },

    "Apple___Black_rot": {
        "crop": "Apple",
        "disease": "Black Rot",
        "type": "Fungal Disease",
        "health_score": 40,
        "cause": (
            "Caused by Botryosphaeria obtusa fungus. Enters through wounds, "
            "pruning cuts, or insect injury. Spreads rapidly in warm, humid conditions (24–29°C)."
        ),
        "symptoms": (
            "Circular lesions with purple margins on leaves. "
            "Fruit develops brown rot starting at the calyx end and turns black and mummified."
        ),
        "cure": (
            "Apply Thiophanate-methyl 70% WP (1 g/L) or Captan 50% WP. "
            "Remove all mummified fruit and dead wood immediately."
        ),
        "pesticide": "Thiophanate-methyl 70% WP @ 1 g/L  OR  Captan 50% WP @ 2.5 g/L",
        "fertilizer": "Potassium-rich fertilizer (NPK 10:10:20) to improve disease resistance",
        "avoid": [
            "Leaving mummified fruit on the tree",
            "Pruning wounds left unprotected",
            "Excessive nitrogen — promotes soft, disease-susceptible tissue",
        ],
        "changes": [
            "Paint pruning wounds with fungicidal paste",
            "Remove and burn mummified fruit before spring",
            "Improve orchard sanitation practices",
        ],
        "insects": "Fire bugs (secondary invaders through wounds)",
        "insecticide": "Imidacloprid 17.8% SL @ 0.3 ml/L if insect damage observed",
        "best_planting_months": ["February", "March"],
        "harvest_days": "150–180 days",
        "ideal_temp": "15°C – 24°C",
        "ideal_humidity": "60–70%",
        "severity": "High",
    },

    "Apple___Cedar_apple_rust": {
        "crop": "Apple",
        "disease": "Cedar Apple Rust",
        "type": "Fungal Disease",
        "health_score": 50,
        "cause": (
            "Caused by Gymnosporangium juniperi-virginianae. Requires both apple and "
            "eastern red cedar/juniper to complete its life cycle. Spores travel from "
            "cedar galls during spring rains."
        ),
        "symptoms": (
            "Bright orange-yellow spots on upper leaf surface; "
            "tube-like structures on leaf undersides. Fruit develops sunken lesions."
        ),
        "cure": (
            "Apply Myclobutanil (Nova) 40% WP @ 0.6 g/L or Propiconazole 25% EC @ 1 ml/L "
            "from pink bud stage through petal fall."
        ),
        "pesticide": "Myclobutanil 40% WP @ 0.6 g/L  OR  Propiconazole 25% EC @ 1 ml/L",
        "fertilizer": "NPK 12:12:17 with micronutrients (Zinc + Boron)",
        "avoid": [
            "Planting apple trees near juniper or cedar trees",
            "Skipping protective sprays during wet spring weather",
        ],
        "changes": [
            "Remove nearby juniper/cedar trees if possible",
            "Plant rust-resistant apple varieties",
        ],
        "insects": None,
        "insecticide": None,
        "best_planting_months": ["February", "March"],
        "harvest_days": "150–180 days",
        "ideal_temp": "15°C – 24°C",
        "ideal_humidity": "60–70%",
        "severity": "Moderate",
    },

    "Apple___healthy": {
        "crop": "Apple", "disease": None, "type": "Healthy", "health_score": 97,
        "cause": None, "symptoms": "No symptoms detected. Plant appears healthy.",
        "cure": "No treatment needed. Continue regular monitoring.",
        "pesticide": None, "fertilizer": "NPK 12:12:17 as maintenance. Apply compost in autumn.",
        "avoid": ["Overwatering", "Excessive nitrogen"],
        "changes": ["Continue current good practices"], "insects": None, "insecticide": None,
        "best_planting_months": ["February", "March"], "harvest_days": "150–180 days",
        "ideal_temp": "15°C – 24°C", "ideal_humidity": "60–70%", "severity": "None",
    },

    # ── BLUEBERRY ──────────────────────────────────────────────────────────────
    "Blueberry___healthy": {
        "crop": "Blueberry", "disease": None, "type": "Healthy", "health_score": 96,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "Ammonium sulfate (acidifying) @ 50 g/plant. Maintain soil pH 4.5–5.5.",
        "avoid": ["High soil pH", "Overwatering"], "changes": ["Mulch with pine bark to maintain acidity"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["November", "December", "January"], "harvest_days": "60–90 days after flowering",
        "ideal_temp": "13°C – 24°C", "ideal_humidity": "60–75%", "severity": "None",
    },

    # ── CHERRY ─────────────────────────────────────────────────────────────────
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop": "Cherry", "disease": "Powdery Mildew", "type": "Fungal Disease", "health_score": 55,
        "cause": "Caused by Podosphaera clandestina. Spreads through airborne spores in warm, dry conditions with high humidity.",
        "symptoms": "White powdery coating on young leaves, shoots, and fruit. Leaves curl and distort.",
        "cure": "Apply Sulphur 80% WP @ 2.5 g/L or Hexaconazole 5% EC @ 1.5 ml/L. Spray on both sides of leaves every 10 days.",
        "pesticide": "Sulphur 80% WP @ 2.5 g/L  OR  Hexaconazole 5% EC @ 1.5 ml/L",
        "fertilizer": "Balanced NPK — avoid excessive nitrogen which encourages soft growth",
        "avoid": ["Excessive nitrogen fertilizer", "Dense canopy — prune for air circulation", "Late-evening irrigation"],
        "changes": ["Prune infected shoots immediately", "Plant resistant varieties in future"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["November", "December"], "harvest_days": "70–90 days after flowering",
        "ideal_temp": "15°C – 25°C", "ideal_humidity": "50–65%", "severity": "Moderate",
    },

    "Cherry_(including_sour)___healthy": {
        "crop": "Cherry", "disease": None, "type": "Healthy", "health_score": 96,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 8:8:16 annually. Foliar spray of calcium in June.",
        "avoid": ["Waterlogged soil", "Heavy pruning in autumn"], "changes": ["Continue regular monitoring"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["November", "December"], "harvest_days": "70–90 days after flowering",
        "ideal_temp": "15°C – 25°C", "ideal_humidity": "50–65%", "severity": "None",
    },

    # ── CORN (MAIZE) ───────────────────────────────────────────────────────────
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Maize / Corn", "disease": "Gray Leaf Spot (Cercospora)", "type": "Fungal Disease", "health_score": 48,
        "cause": "Caused by Cercospora zeae-maydis. Favored by warm temperatures (25–30°C), high humidity, and heavy dew.",
        "symptoms": "Rectangular, tan to gray lesions with yellow halos, parallel to leaf veins. Lesions merge and kill entire leaves.",
        "cure": "Apply Azoxystrobin 23% SC @ 1 ml/L or Propiconazole 25% EC @ 1 ml/L. Spray at early tassel stage.",
        "pesticide": "Azoxystrobin 23% SC @ 1 ml/L  OR  Propiconazole 25% EC @ 1 ml/L",
        "fertilizer": "NPK 120:60:40 kg/ha. Adequate potassium reduces severity.",
        "avoid": ["Continuous maize cropping on the same land", "Leaving infected crop residue", "Late planting in high-humidity areas"],
        "changes": ["Practice crop rotation (soybean, wheat)", "Bury or burn crop residue after harvest", "Use resistant hybrids"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July"], "harvest_days": "90–110 days",
        "ideal_temp": "21°C – 30°C", "ideal_humidity": "50–70%", "severity": "High",
    },

    "Corn_(maize)___Common_rust_": {
        "crop": "Maize / Corn", "disease": "Common Rust", "type": "Fungal Disease", "health_score": 52,
        "cause": "Caused by Puccinia sorghi. Airborne spores travel long distances. Develops rapidly in cool (16–23°C), humid conditions.",
        "symptoms": "Brick-red to brown oval pustules on both leaf surfaces. Pustules rupture releasing powdery rust-colored spores.",
        "cure": "Apply Mancozeb 75% WP @ 2 g/L or Tebuconazole 25.9% EC @ 1 ml/L at first sign. Repeat every 10 days.",
        "pesticide": "Mancozeb 75% WP @ 2 g/L  OR  Tebuconazole 25.9% EC @ 1 ml/L",
        "fertilizer": "Balanced NPK — high nitrogen worsens rust severity. Use potassium-rich fertilizer.",
        "avoid": ["Excessive nitrogen fertilizer", "Planting susceptible varieties in rust-prone areas"],
        "changes": ["Plant rust-resistant hybrids", "Early planting to avoid peak rust season"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July"], "harvest_days": "90–110 days",
        "ideal_temp": "21°C – 30°C", "ideal_humidity": "50–70%", "severity": "Moderate",
    },

    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Maize / Corn", "disease": "Northern Leaf Blight", "type": "Fungal Disease", "health_score": 44,
        "cause": "Caused by Exserohilum turcicum. Spreads via airborne conidia. Favored by moderate temperatures (18–27°C) and wet, cloudy weather.",
        "symptoms": "Long cigar-shaped tan lesions (5–15 cm) with wavy margins, starting on lower leaves and progressing upward.",
        "cure": "Apply Azoxystrobin 23% SC @ 1 ml/L or Propiconazole 25% EC @ 1 ml/L. Spray at whorl stage before tasseling.",
        "pesticide": "Azoxystrobin 23% SC @ 1 ml/L  OR  Propiconazole 25% EC @ 1 ml/L",
        "fertilizer": "NPK 120:60:40 kg/ha. Zinc supplementation helps reduce disease impact.",
        "avoid": ["Mono-cropping (continuous maize)", "Flood irrigation in late season", "Leaving crop debris in the field"],
        "changes": ["Rotate with non-host crops", "Deep plowing to bury infected residue", "Use certified disease-resistant seed"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July"], "harvest_days": "90–110 days",
        "ideal_temp": "21°C – 30°C", "ideal_humidity": "50–70%", "severity": "High",
    },

    "Corn_(maize)___healthy": {
        "crop": "Maize / Corn", "disease": None, "type": "Healthy", "health_score": 97,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 120:60:40 kg/ha. Top-dress urea at knee-height stage.",
        "avoid": ["Waterlogged fields", "Delayed sowing"], "changes": ["Continue good agronomic practices"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July"], "harvest_days": "90–110 days",
        "ideal_temp": "21°C – 30°C", "ideal_humidity": "50–70%", "severity": "None",
    },

    # ── GRAPE ──────────────────────────────────────────────────────────────────
    "Grape___Black_rot": {
        "crop": "Grape", "disease": "Black Rot", "type": "Fungal Disease", "health_score": 38,
        "cause": "Caused by Guignardia bidwellii. Primary infection from overwintering mummified fruit. Spores released during warm, wet spring weather.",
        "symptoms": "Reddish-brown circular lesions with dark border on leaves. Berries shrivel into black, hard mummies.",
        "cure": "Apply Mancozeb 75% WP @ 2 g/L or Myclobutanil 40% WP @ 0.6 g/L. Begin at bud break, continue every 7–10 days.",
        "pesticide": "Mancozeb 75% WP @ 2 g/L  OR  Myclobutanil 40% WP @ 0.6 g/L",
        "fertilizer": "NPK 10:10:20 — potassium strengthens berry skin",
        "avoid": ["Leaving mummified berries on vine or ground", "Dense canopy — prune aggressively", "Overhead sprinkler irrigation"],
        "changes": ["Remove all mummified fruit before bud break", "Train vines for maximum airflow", "Switch to drip irrigation"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["December", "January", "February"], "harvest_days": "150–180 days from bud break",
        "ideal_temp": "20°C – 30°C", "ideal_humidity": "55–65%", "severity": "High",
    },

    "Grape___Esca_(Black_Measles)": {
        "crop": "Grape", "disease": "Esca (Black Measles)", "type": "Fungal / Wood Disease", "health_score": 30,
        "cause": "A complex of wood-infecting fungi. Enters through pruning wounds. No complete cure exists.",
        "symptoms": "Tiger-stripe pattern of yellowing between leaf veins. Berries develop dark spots and shrivel. Internal wood shows dark streaking.",
        "cure": "No systemic cure. Protect pruning wounds with Trichoderma-based paste or Thiophanate-methyl. Remove and burn severely infected vines.",
        "pesticide": "Thiophanate-methyl 70% WP applied to pruning cuts as protective measure",
        "fertilizer": "Balanced nutrition to strengthen vine — avoid stress conditions",
        "avoid": ["Pruning in wet weather", "Large pruning wounds left unprotected", "Stressing vines with drought or nutrient deficiency"],
        "changes": ["Apply wound protectant paste after every pruning", "Prune during dry weather only", "Remove and destroy severely infected vines"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["December", "January", "February"], "harvest_days": "150–180 days from bud break",
        "ideal_temp": "20°C – 30°C", "ideal_humidity": "55–65%", "severity": "Very High",
    },

    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape", "disease": "Leaf Blight / Isariopsis Leaf Spot", "type": "Fungal Disease", "health_score": 50,
        "cause": "Caused by Pseudocercospora vitis. Spreads during warm, humid conditions. Overwinters in infected leaves.",
        "symptoms": "Dark brown angular spots on upper leaf surface, corresponding gray sporulation on underside. Leaves turn yellow and fall.",
        "cure": "Apply Copper oxychloride 50% WP @ 3 g/L or Mancozeb 75% WP @ 2 g/L every 10 days starting at first symptom.",
        "pesticide": "Copper oxychloride 50% WP @ 3 g/L  OR  Mancozeb 75% WP @ 2 g/L",
        "fertilizer": "Foliar spray of Zinc sulphate 0.5% to boost leaf immunity",
        "avoid": ["Leaving infected fallen leaves", "Overhead irrigation"],
        "changes": ["Collect and burn fallen leaves", "Improve vineyard drainage"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["December", "January", "February"], "harvest_days": "150–180 days from bud break",
        "ideal_temp": "20°C – 30°C", "ideal_humidity": "55–65%", "severity": "Moderate",
    },

    "Grape___healthy": {
        "crop": "Grape", "disease": None, "type": "Healthy", "health_score": 96,
        "cause": None, "symptoms": "No symptoms. Vine is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 10:10:20 + Boron foliar spray during flowering",
        "avoid": ["Overwatering", "Waterlogged soil"], "changes": ["Continue regular monitoring and good canopy management"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["December", "January", "February"], "harvest_days": "150–180 days from bud break",
        "ideal_temp": "20°C – 30°C", "ideal_humidity": "55–65%", "severity": "None",
    },

    # ── ORANGE ─────────────────────────────────────────────────────────────────
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop": "Orange / Citrus", "disease": "Huanglongbing (Citrus Greening)", "type": "Bacterial Disease", "health_score": 15,
        "cause": "Caused by Candidatus Liberibacter asiaticus, transmitted by the Asian citrus psyllid. No cure — infected trees must be removed.",
        "symptoms": "Asymmetric yellow blotching of leaves. Small, lopsided, bitter fruit that stays green at the bottom.",
        "cure": "No cure. Remove and destroy infected trees immediately. Treat remaining trees with systemic insecticide to control psyllid vector.",
        "pesticide": "Imidacloprid 17.8% SL @ 1 ml/L (trunk drench) to kill psyllid vector",
        "fertilizer": "Foliar nutritional sprays (Zinc, Manganese, Boron) to extend productive life of mildly affected trees",
        "avoid": ["Keeping infected trees", "Moving budwood from infected areas", "Planting without certified disease-free nursery stock"],
        "changes": ["Remove and burn ALL infected trees within 30 days", "Replant only with certified HLB-free nursery stock", "Maintain strict psyllid control program"],
        "insects": "Asian Citrus Psyllid (Diaphorina citri)",
        "insecticide": "Imidacloprid 17.8% SL @ 1 ml/L  OR  Dimethoate 30% EC @ 2 ml/L",
        "best_planting_months": ["June", "July", "August"], "harvest_days": "9–12 months after fruit set",
        "ideal_temp": "20°C – 30°C", "ideal_humidity": "60–75%", "severity": "Fatal — Remove Tree",
    },

    # ── PEACH ──────────────────────────────────────────────────────────────────
    "Peach___Bacterial_spot": {
        "crop": "Peach", "disease": "Bacterial Spot", "type": "Bacterial Disease", "health_score": 52,
        "cause": "Caused by Xanthomonas arboricola pv. pruni. Enters through stomata and wounds. Spreads rapidly in warm (24–29°C), wet, and windy conditions.",
        "symptoms": "Small water-soaked spots on leaves turning angular and dark brown with yellow halos. Fruit develops small pits and cracks.",
        "cure": "Apply Copper hydroxide 53.8% DF @ 2.5 g/L or Oxytetracycline 17% WP @ 1 g/L. Spray at petal fall and continue every 7–10 days.",
        "pesticide": "Copper hydroxide 53.8% DF @ 2.5 g/L  OR  Oxytetracycline 17% WP @ 1 g/L",
        "fertilizer": "Balanced NPK with adequate calcium to strengthen cell walls",
        "avoid": ["Overhead irrigation", "Pruning in wet weather", "Planting susceptible varieties in windy locations"],
        "changes": ["Plant windbreaks to reduce wind-driven rain spread", "Choose resistant or tolerant peach varieties", "Switch to drip irrigation"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["December", "January"], "harvest_days": "120–150 days after full bloom",
        "ideal_temp": "18°C – 25°C", "ideal_humidity": "55–65%", "severity": "Moderate–High",
    },

    "Peach___healthy": {
        "crop": "Peach", "disease": None, "type": "Healthy", "health_score": 97,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 10:5:10 annually. Zinc spray at bud swell.",
        "avoid": ["Waterlogged soil", "Late frost exposure"], "changes": ["Continue regular pruning and monitoring"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["December", "January"], "harvest_days": "120–150 days after full bloom",
        "ideal_temp": "18°C – 25°C", "ideal_humidity": "55–65%", "severity": "None",
    },

    # ── BELL PEPPER ────────────────────────────────────────────────────────────
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper", "disease": "Bacterial Spot", "type": "Bacterial Disease", "health_score": 48,
        "cause": "Caused by Xanthomonas campestris pv. vesicatoria. Spreads through infected seed, transplants, and rain splash.",
        "symptoms": "Water-soaked spots on leaves that turn brown with yellow halos. Raised, scab-like lesions on fruit surface.",
        "cure": "Apply Copper oxychloride 50% WP @ 3 g/L or Streptomycin sulphate @ 1 g/L every 5–7 days from early infection.",
        "pesticide": "Copper oxychloride 50% WP @ 3 g/L  OR  Streptomycin sulphate @ 1 g/L",
        "fertilizer": "NPK 75:50:50 kg/ha. Calcium foliar spray to strengthen fruit skin.",
        "avoid": ["Using infected seeds", "Overhead irrigation", "Working in wet fields"],
        "changes": ["Use certified disease-free seed", "Rotate with non-solanaceous crops for 2 years", "Drip irrigation only"],
        "insects": "Thrips (secondary vector)",
        "insecticide": "Spinosad 45% SC @ 0.3 ml/L to control thrips vector",
        "best_planting_months": ["June", "July", "January", "February"], "harvest_days": "70–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Moderate",
    },

    "Pepper,_bell___healthy": {
        "crop": "Bell Pepper", "disease": None, "type": "Healthy", "health_score": 97,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 75:50:50 kg/ha + Calcium Nitrate foliar @ 1 g/L",
        "avoid": ["Waterlogged soil", "High salinity"], "changes": ["Continue regular monitoring"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July", "January", "February"], "harvest_days": "70–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "None",
    },

    # ── POTATO ─────────────────────────────────────────────────────────────────
    "Potato___Early_blight": {
        "crop": "Potato", "disease": "Early Blight", "type": "Fungal Disease", "health_score": 50,
        "cause": "Caused by Alternaria solani. Affects older, stressed plants. Spreads by rain splash and wind.",
        "symptoms": "Dark brown concentric ring lesions (target-board pattern) on lower leaves. Leaves yellow and die from the bottom up.",
        "cure": "Apply Mancozeb 75% WP @ 2 g/L or Chlorothalonil 75% WP @ 2 g/L every 7–10 days.",
        "pesticide": "Mancozeb 75% WP @ 2 g/L  OR  Chlorothalonil 75% WP @ 2 g/L",
        "fertilizer": "NPK 120:60:100 kg/ha. Adequate potassium and balanced nitrogen reduces susceptibility.",
        "avoid": ["Water stress", "Planting infected seed tubers", "Leaving crop debris in the field"],
        "changes": ["Use certified disease-free seed potatoes", "Rotate with cereals or legumes", "Ensure balanced fertilization"],
        "insects": "Potato aphids (Macrosiphum euphorbiae) — secondary pest",
        "insecticide": "Imidacloprid 17.8% SL @ 0.5 ml/L if aphid infestation observed",
        "best_planting_months": ["October", "November"], "harvest_days": "90–120 days",
        "ideal_temp": "15°C – 25°C", "ideal_humidity": "65–75%", "severity": "Moderate",
    },

    "Potato___Late_blight": {
        "crop": "Potato", "disease": "Late Blight", "type": "Fungal Disease (Oomycete)", "health_score": 25,
        "cause": "Caused by Phytophthora infestans. Spreads rapidly in cool (10–20°C), wet, and foggy conditions. A whole field can be destroyed in days if untreated.",
        "symptoms": "Water-soaked, pale green spots on leaves that rapidly turn brown-black. White mold on underside in humid conditions. Tubers rot with foul smell.",
        "cure": "URGENT: Apply Metalaxyl-M 4% + Mancozeb 64% WP (Ridomil Gold) @ 2.5 g/L immediately. Also Cymoxanil 8% + Mancozeb 64% WP @ 3 g/L. Spray every 5–7 days.",
        "pesticide": "Metalaxyl-M + Mancozeb (Ridomil Gold) @ 2.5 g/L  [URGENT — apply within 24 hours]",
        "fertilizer": "Potassium sulphate @ 2 g/L foliar to strengthen cell walls and slow spread",
        "avoid": ["ANY delay in treatment", "Overhead irrigation", "Dense planting", "Storing infected tubers"],
        "changes": ["Apply fungicide IMMEDIATELY", "Remove and destroy heavily infected foliage", "Improve field drainage", "Use resistant varieties in future"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["October", "November"], "harvest_days": "90–120 days",
        "ideal_temp": "15°C – 25°C", "ideal_humidity": "65–75%", "severity": "CRITICAL — Act Immediately",
    },

    "Potato___healthy": {
        "crop": "Potato", "disease": None, "type": "Healthy", "health_score": 96,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 120:60:100 kg/ha in splits. Earth up at 30 and 45 days.",
        "avoid": ["Waterlogged fields", "Infected seed tubers"], "changes": ["Continue regular monitoring"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["October", "November"], "harvest_days": "90–120 days",
        "ideal_temp": "15°C – 25°C", "ideal_humidity": "65–75%", "severity": "None",
    },

    # ── RASPBERRY ──────────────────────────────────────────────────────────────
    "Raspberry___healthy": {
        "crop": "Raspberry", "disease": None, "type": "Healthy", "health_score": 96,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 10:10:10 + Sulphate of potash in spring",
        "avoid": ["Waterlogged soil", "Poor drainage"], "changes": ["Continue regular monitoring"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["October", "November"], "harvest_days": "Summer-bearing: June–July; Autumn-bearing: Aug–Oct",
        "ideal_temp": "15°C – 22°C", "ideal_humidity": "60–70%", "severity": "None",
    },

    # ── SOYBEAN ────────────────────────────────────────────────────────────────
    "Soybean___healthy": {
        "crop": "Soybean", "disease": None, "type": "Healthy", "health_score": 96,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "Phosphorus (60 kg/ha) and Potassium (40 kg/ha). Inoculate seed with Rhizobium.",
        "avoid": ["Waterlogged fields", "Excessive nitrogen"], "changes": ["Continue good crop rotation"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July"], "harvest_days": "90–120 days",
        "ideal_temp": "20°C – 30°C", "ideal_humidity": "60–70%", "severity": "None",
    },

    # ── SQUASH ─────────────────────────────────────────────────────────────────
    "Squash___Powdery_mildew": {
        "crop": "Squash", "disease": "Powdery Mildew", "type": "Fungal Disease", "health_score": 54,
        "cause": "Caused by Podosphaera xanthii and Erysiphe cichoracearum. Spreads via airborne spores in warm, dry conditions.",
        "symptoms": "White powdery coating initially on upper leaf surface, later covering whole leaf. Leaves curl, yellow, and die.",
        "cure": "Apply Sulphur 80% WP @ 2.5 g/L or Azoxystrobin 23% SC @ 1 ml/L. Alternatively, spray Potassium bicarbonate @ 5 g/L.",
        "pesticide": "Sulphur 80% WP @ 2.5 g/L  OR  Azoxystrobin 23% SC @ 1 ml/L",
        "fertilizer": "Reduce nitrogen. Use balanced NPK 15:15:15.",
        "avoid": ["Late-evening irrigation", "Dense planting", "Excessive nitrogen fertilizer"],
        "changes": ["Increase plant spacing for airflow", "Remove infected leaves and dispose off-field", "Plant resistant varieties"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["February", "March", "June", "July"], "harvest_days": "50–65 days",
        "ideal_temp": "18°C – 28°C", "ideal_humidity": "50–65%", "severity": "Moderate",
    },

    # ── STRAWBERRY ─────────────────────────────────────────────────────────────
    "Strawberry___Leaf_scorch": {
        "crop": "Strawberry", "disease": "Leaf Scorch", "type": "Fungal Disease", "health_score": 55,
        "cause": "Caused by Diplocarpon earlianum. Spreads through rain splash and infected plant material. Favored by wet, warm (20–25°C) conditions.",
        "symptoms": "Irregular purplish to reddish-brown blotches on leaves. Severely infected leaves turn brown and scorched.",
        "cure": "Apply Captan 50% WP @ 2.5 g/L or Myclobutanil 40% WP @ 0.6 g/L every 10–14 days.",
        "pesticide": "Captan 50% WP @ 2.5 g/L  OR  Myclobutanil 40% WP @ 0.6 g/L",
        "fertilizer": "NPK 10:10:10 with Boron foliar @ 0.2 g/L during fruiting",
        "avoid": ["Overhead irrigation", "Planting in poorly drained, low-lying areas", "Using infected planting stock"],
        "changes": ["Remove and destroy infected leaves immediately", "Use certified disease-free planting stock", "Mulch soil to prevent rain splash"],
        "insects": "Strawberry spider mite (secondary)",
        "insecticide": "Abamectin 1.9% EC @ 0.5 ml/L if spider mite infestation present",
        "best_planting_months": ["September", "October"], "harvest_days": "90–110 days after planting",
        "ideal_temp": "15°C – 22°C", "ideal_humidity": "60–75%", "severity": "Moderate",
    },

    "Strawberry___healthy": {
        "crop": "Strawberry", "disease": None, "type": "Healthy", "health_score": 96,
        "cause": None, "symptoms": "No symptoms. Plant is healthy.", "cure": "No treatment needed.",
        "pesticide": None, "fertilizer": "NPK 10:10:10 + Calcium Nitrate during fruiting",
        "avoid": ["Waterlogged soil", "High soil pH above 6.5"], "changes": ["Continue regular monitoring"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["September", "October"], "harvest_days": "90–110 days after planting",
        "ideal_temp": "15°C – 22°C", "ideal_humidity": "60–75%", "severity": "None",
    },

    # ── TOMATO ─────────────────────────────────────────────────────────────────
    "Tomato___Bacterial_spot": {
        "crop": "Tomato", "disease": "Bacterial Spot", "type": "Bacterial Disease", "health_score": 50,
        "cause": "Caused by Xanthomonas vesicatoria. Spreads through rain splash, wind, and infected seed.",
        "symptoms": "Small, water-soaked spots on leaves, turning brown with yellow halos. Raised scab-like lesions on fruit.",
        "cure": "Apply Copper oxychloride 50% WP @ 3 g/L or Kasugamycin 3% SL @ 2 ml/L every 5–7 days.",
        "pesticide": "Copper oxychloride 50% WP @ 3 g/L  OR  Kasugamycin 3% SL @ 2 ml/L",
        "fertilizer": "NPK 120:60:60 kg/ha + Calcium Nitrate foliar @ 1 g/L",
        "avoid": ["Overhead irrigation", "Using infected seeds", "Working in field when plants are wet"],
        "changes": ["Use certified treated seeds", "Rotate with non-solanaceous crops", "Switch to drip irrigation"],
        "insects": "Whiteflies (secondary vector of viruses)",
        "insecticide": "Thiamethoxam 25% WG @ 0.3 g/L to control whiteflies",
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Moderate",
    },

    "Tomato___Early_blight": {
        "crop": "Tomato", "disease": "Early Blight", "type": "Fungal Disease", "health_score": 52,
        "cause": "Caused by Alternaria solani. Affects older leaves first. Spreads via rain splash and wind.",
        "symptoms": "Brown concentric ring lesions (target pattern) starting on lower, older leaves. Yellow halo around lesions.",
        "cure": "Apply Mancozeb 75% WP @ 2 g/L or Chlorothalonil 75% WP @ 2 g/L every 7–10 days. Remove lower infected leaves.",
        "pesticide": "Mancozeb 75% WP @ 2 g/L  OR  Chlorothalonil 75% WP @ 2 g/L",
        "fertilizer": "NPK 120:60:60 kg/ha. Avoid nitrogen deficiency.",
        "avoid": ["Water stress followed by irrigation", "Planting in poorly drained fields", "Continuous tomato cultivation"],
        "changes": ["Remove and destroy lower infected leaves weekly", "Rotate with maize or legumes", "Apply mulch to prevent rain splash"],
        "insects": "Aphids — secondary pest",
        "insecticide": "Imidacloprid 17.8% SL @ 0.25 ml/L if aphid infestation observed",
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Moderate",
    },

    "Tomato___Late_blight": {
        "crop": "Tomato", "disease": "Late Blight", "type": "Fungal Disease (Oomycete)", "health_score": 20,
        "cause": "Caused by Phytophthora infestans. Spreads explosively in cool (10–20°C), wet, and cloudy conditions.",
        "symptoms": "Large, water-soaked dark green-brown patches on leaves. White sporulation on underside. Fruit shows dark greasy patches.",
        "cure": "URGENT: Apply Metalaxyl-M 4% + Mancozeb 64% WP @ 2.5 g/L or Cymoxanil 8% + Mancozeb 64% @ 3 g/L. Act within 24 hours.",
        "pesticide": "Metalaxyl-M + Mancozeb (Ridomil Gold) @ 2.5 g/L  [URGENT]",
        "fertilizer": "Potassium sulphate @ 2 g/L foliar to slow spread",
        "avoid": ["Any delay — this disease can destroy the whole crop in 3 days", "Overhead irrigation", "Dense planting"],
        "changes": ["Apply fungicide IMMEDIATELY", "Remove and burn severely infected plants", "Improve drainage", "Plant resistant varieties next season"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "CRITICAL — Act Immediately",
    },

    "Tomato___Leaf_Mold": {
        "crop": "Tomato", "disease": "Leaf Mold", "type": "Fungal Disease", "health_score": 55,
        "cause": "Caused by Passalora fulva. Primarily affects greenhouse tomatoes. Thrives in high humidity (85%+) and poor ventilation.",
        "symptoms": "Yellow spots on upper leaf surface with olive-green to grayish-brown velvety growth on the underside. Leaves curl and wither.",
        "cure": "Apply Chlorothalonil 75% WP @ 2 g/L or Copper hydroxide 53.8% DF @ 2 g/L every 7 days. Improve ventilation immediately.",
        "pesticide": "Chlorothalonil 75% WP @ 2 g/L  OR  Copper hydroxide 53.8% DF @ 2 g/L",
        "fertilizer": "Balanced NPK — avoid excessive nitrogen in humid conditions",
        "avoid": ["Poor greenhouse ventilation", "Watering late in the day", "Overhead watering"],
        "changes": ["Increase ventilation fans in greenhouse", "Space plants further apart", "Reduce night humidity by heating"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Moderate",
    },

    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato", "disease": "Septoria Leaf Spot", "type": "Fungal Disease", "health_score": 52,
        "cause": "Caused by Septoria lycopersici. Spreads through rain splash, infected tools, and clothing.",
        "symptoms": "Numerous small, circular spots with dark brown border and tan/gray center. Starts on lower leaves.",
        "cure": "Apply Mancozeb 75% WP @ 2 g/L or Chlorothalonil 75% WP @ 2 g/L every 7–10 days. Remove all infected lower leaves.",
        "pesticide": "Mancozeb 75% WP @ 2 g/L  OR  Chlorothalonil 75% WP @ 2 g/L",
        "fertilizer": "NPK 120:60:60 kg/ha. Mulch soil to prevent rain splash.",
        "avoid": ["Rain splash from soil to lower leaves", "Wet foliage during warm weather", "Using infected tools without sanitizing"],
        "changes": ["Mulch base of plants", "Remove and destroy infected lower leaves weekly", "Sanitize tools with 10% bleach solution", "Rotate crops"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Moderate",
    },

    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato", "disease": "Spider Mite Infestation", "type": "Pest (Arachnid)", "health_score": 48,
        "cause": "Caused by Tetranychus urticae (two-spotted spider mite). Thrives in hot, dry conditions (above 30°C).",
        "symptoms": "Fine webbing on leaf undersides. Tiny moving dots (mites) visible on undersides. Leaves have silvery-bronze stippling and become dry.",
        "cure": "Apply Abamectin 1.9% EC @ 0.5 ml/L or Spiromesifen 22.9% SC @ 1 ml/L. Spray on leaf undersides.",
        "pesticide": None,
        "fertilizer": "Balanced NPK — stressed plants are more vulnerable",
        "avoid": ["Broad-spectrum insecticides that kill predatory mites", "Dusty conditions", "Drought stress"],
        "changes": ["Spray water forcefully on leaf undersides", "Release predatory mites (Phytoseiulus persimilis)", "Maintain soil moisture"],
        "insects": "Two-spotted spider mite (Tetranychus urticae)",
        "insecticide": "Abamectin 1.9% EC @ 0.5 ml/L  OR  Spiromesifen 22.9% SC @ 1 ml/L",
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Moderate–High",
    },

    "Tomato___Target_Spot": {
        "crop": "Tomato", "disease": "Target Spot", "type": "Fungal Disease", "health_score": 50,
        "cause": "Caused by Corynespora cassiicola. Favored by high humidity (above 80%) and warm temperatures (24–32°C).",
        "symptoms": "Circular brown lesions with concentric rings (target pattern) on leaves, stems, and fruit.",
        "cure": "Apply Azoxystrobin 23% SC @ 1 ml/L or Difenoconazole 25% EC @ 1 ml/L every 7–10 days.",
        "pesticide": "Azoxystrobin 23% SC @ 1 ml/L  OR  Difenoconazole 25% EC @ 1 ml/L",
        "fertilizer": "NPK 120:60:60 kg/ha. Potassium helps plant resistance.",
        "avoid": ["Overhead irrigation during warm weather", "Dense planting", "Leaving infected debris in field"],
        "changes": ["Remove infected plant debris after harvest", "Improve spacing between plants", "Alternate fungicide groups"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Moderate",
    },

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato", "disease": "Yellow Leaf Curl Virus (TYLCV)", "type": "Viral Disease", "health_score": 20,
        "cause": "Caused by TYLCV, transmitted exclusively by whitefly (Bemisia tabaci). No cure once infected.",
        "symptoms": "Upward curling and yellowing of young leaves. Severe stunting. Flowers drop, little to no fruit set.",
        "cure": "No cure for infected plants. Remove and destroy infected plants immediately. Aggressively control whitefly population.",
        "pesticide": None,
        "fertilizer": "No specific fertilizer benefit — focus entirely on vector control",
        "avoid": ["Keeping infected plants in the field", "Transplanting during whitefly peak season", "Planting near cucurbit crops"],
        "changes": ["Remove infected plants within 48 hours", "Install yellow sticky traps", "Use insect-proof net houses for nursery", "Plant TYLCV-resistant varieties", "Apply reflective silver mulch"],
        "insects": "Whitefly — Bemisia tabaci (primary vector)",
        "insecticide": "Thiamethoxam 25% WG @ 0.3 g/L  OR  Spirotetramat 15% OD @ 1 ml/L",
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "Fatal — Remove Infected Plants",
    },

    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato", "disease": "Tomato Mosaic Virus (ToMV)", "type": "Viral Disease", "health_score": 25,
        "cause": "Caused by Tomato mosaic virus (ToMV) / Tobacco mosaic virus (TMV). Spreads mechanically through touch, infected tools, and seeds.",
        "symptoms": "Mosaic pattern of light and dark green on leaves. Leaves may be distorted, fern-like. Fruit shows color irregularities.",
        "cure": "No cure once infected. Remove infected plants. Disinfect all tools with 10% bleach or 70% alcohol.",
        "pesticide": None,
        "fertilizer": "No specific benefit — focus on prevention",
        "avoid": ["Touching healthy plants after handling infected ones", "Smoking near plants", "Using infected seeds"],
        "changes": ["Use certified virus-free seeds", "Disinfect tools with bleach between plants", "Control aphid vectors aggressively", "Plant resistant varieties"],
        "insects": "Aphids (secondary spread vector)",
        "insecticide": "Imidacloprid 17.8% SL @ 0.25 ml/L to control aphid vectors",
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "High — Remove Infected Plants",
    },

    "Tomato___healthy": {
        "crop": "Tomato", "disease": None, "type": "Healthy", "health_score": 97,
        "cause": None, "symptoms": "No symptoms detected. Plant appears healthy.",
        "cure": "No treatment needed. Continue regular monitoring.",
        "pesticide": None, "fertilizer": "NPK 120:60:60 kg/ha in splits. Top-dress urea at flowering.",
        "avoid": ["Overwatering", "Waterlogged soil", "Excessive nitrogen late in season"],
        "changes": ["Continue current good practices"],
        "insects": None, "insecticide": None,
        "best_planting_months": ["June", "July", "October", "November"], "harvest_days": "60–85 days after transplanting",
        "ideal_temp": "20°C – 27°C", "ideal_humidity": "60–70%", "severity": "None",
    },
}

DEFAULT_INFO = {
    "disease": "Analysis Complete", "type": "Under Review", "health_score": 60,
    "cause": "Detailed cause information for this specific condition is being prepared. Please consult your local agricultural extension officer.",
    "symptoms": "See detected label for symptoms.",
    "cure": "Please consult your local agricultural extension officer or Krishi Vigyan Kendra for specific treatment advice.",
    "pesticide": "Contact local agricultural officer for specific pesticide recommendation.",
    "fertilizer": "Balanced NPK fertilizer recommended. Consult soil test for exact dosage.",
    "avoid": ["Overwatering", "Poor drainage", "Using infected planting material"],
    "changes": ["Improve field sanitation", "Consult local agriculture department"],
    "insects": None, "insecticide": None,
    "best_planting_months": ["Consult local calendar"], "harvest_days": "Varies by crop and variety",
    "ideal_temp": "18°C – 30°C", "ideal_humidity": "60–70%", "severity": "Moderate",
}

# =========================
# IMAGE PREPROCESSING
# =========================

def preprocess(image):
    image = image.resize((180, 180))
    image = np.array(image)
    if len(image.shape) == 2:
        image = np.stack((image,) * 3, axis=-1)
    image = np.expand_dims(image, axis=0)
    return image.astype(np.float32)

# =========================
# PREDICTION ROUTE
# =========================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file  = request.files["image"]
        image = Image.open(file).convert("RGB")

        input_data = preprocess(image)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])[0]

        predicted_index = int(np.argmax(output))
        confidence      = float(output[predicted_index])
        predicted_label = labels[predicted_index]

        info = DISEASE_DB.get(predicted_label, {
            **DEFAULT_INFO,
            "crop": predicted_label.split("___")[0].replace("_", " ") if "___" in predicted_label else "Unknown",
        })

        print(f"\n========== PREDICTION ==========")
        print(f"Label     : {predicted_label}")
        print(f"Confidence: {confidence:.4f}")
        print(f"Severity  : {info.get('severity', 'Unknown')}")
        print(f"================================\n")

        return jsonify({
            "label":       predicted_label,
            "confidence":  confidence,
            "crop":        info.get("crop", "Unknown"),
            "disease":     info.get("disease") or "Healthy",
            "type":        info.get("type", "Unknown"),
            "health_score": info.get("health_score", 60),
            "severity":    info.get("severity", "Unknown"),
            "cause":       info.get("cause", ""),
            "symptoms":    info.get("symptoms", ""),
            "cure":        info.get("cure", ""),
            "pesticide":   info.get("pesticide"),
            "fertilizer":  info.get("fertilizer", ""),
            "insecticide": info.get("insecticide"),
            "avoid":       info.get("avoid", []),
            "changes":     info.get("changes", []),
            "insects":     info.get("insects"),
            "best_planting_months": info.get("best_planting_months", []),
            "harvest_days":         info.get("harvest_days", ""),
            "ideal_temp":           info.get("ideal_temp", ""),
            "ideal_humidity":       info.get("ideal_humidity", ""),
        })

    except Exception as e:
        print(f"ERROR: {str(e)}")
        return jsonify({"error": str(e)}), 500

# =========================
# HEALTH CHECK
# =========================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "labels_loaded": len(labels)})

# =========================
# START SERVER
# =========================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port)