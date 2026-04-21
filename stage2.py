
# ==========================================
# STEP 2: ENTITY + RELATION EXTRACTION (IMPROVED)
# ==========================================
# Uses expanded Ayurvedic ontology and context-aware extraction.
# Reads from sentences_structured.json (with category metadata).

import spacy
import json
import re

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# ============================================================
# EXPANDED AYURVEDIC ONTOLOGY
# ============================================================

DOSHAS = {
    "vata": ["vata", "vayu", "vatala", "vatika", "vattala", "vatavyadhi", "vatarakta"],
    "pitta": ["pitta", "pittala", "pittika", "paittika", "raktapitta"],
    "kapha": ["kapha", "slesman", "slesmala", "kaphaja"],
}

# Expanded symptom dictionary with normalized forms
# Key = canonical name, Values = all surface forms
SYMPTOM_LEXICON = {
    # Vata symptoms
    "pain": ["pain", "ache", "aching", "colic", "cramp", "cramps", "pricking pain", "churning pain"],
    "dryness": ["dry", "dryness", "roughness", "rough", "coarseness", "coarse"],
    "constipation": ["constipation", "obstruction of feces", "retention of feces"],
    "anxiety": ["anxiety", "fear", "restlessness", "worry", "nervousness"],
    "tremor": ["tremor", "trembling", "shaking", "tremors"],
    "stiffness": ["stiffness", "rigidity", "rigid", "contracture", "contractures"],
    "emaciation": ["emaciation", "wasting", "weight loss", "undeveloped", "thin"],
    "bloating": ["bloating", "distension", "flatulence", "gas", "tympanitis", "flatus"],
    "insomnia": ["insomnia", "vigils", "sleeplessness", "wakefulness"],
    "weakness": ["weakness", "debility", "fatigue", "exhaustion", "malaise"],
    "numbness": ["numbness", "narcosis"],
    "hoarseness": ["hoarseness", "hoarse voice", "hoarse"],

    # Pitta symptoms
    "burning": ["burning", "burning sensation", "heat", "pyrexia", "hotness"],
    "inflammation": ["inflammation", "swelling", "redness", "erysipelas"],
    "fever": ["fever", "temperature", "pyrexia", "hyperpyrexia"],
    "acidity": ["acidity", "acid", "gastritis", "heartburn", "acid gastritis"],
    "bleeding": ["bleeding", "hemorrhage", "raktapitta", "internal hemorrhage"],
    "thirst": ["thirst", "excessive thirst"],
    "diarrhea": ["diarrhea", "loose stool", "dysentery"],
    "skin_disorders": ["skin disease", "skin disorder", "eczema", "pimples",
                       "freckles", "moles", "wrinkle", "wrinkles", "alopecia",
                       "leucoderma", "ringworm", "urticarial", "itching"],
    "excessive_hunger": ["excessive hunger", "hunger"],
    "sweating": ["sweating", "perspiration", "excessive sweating"],
    "greying": ["greying", "falling of hairs", "greying of hair"],

    # Kapha symptoms
    "heaviness": ["heaviness", "heavy", "lethargy", "sluggish", "dull", "dullness"],
    "coldness": ["coldness", "cold", "chills", "excessive coldness"],
    "congestion": ["congestion", "mucus", "phlegm", "sputum", "mucous"],
    "nausea": ["nausea", "vomiting", "anorexia"],
    "edema": ["edema", "swelling", "water retention"],
    "poor_digestion": ["poor digestion", "indigestion", "weak digestion"],
    "respiratory": ["respiratory disorder", "cough", "asthma", "breathlessness",
                    "dispnea", "dyspnea", "hiccup", "sneezing"],
    "whiteness": ["whiteness", "pallor", "pale"],
    "obesity": ["obesity", "overweight"],
    "excessive_sleep": ["excessive sleep", "drowsiness", "somnolence"],

    # General/shared symptoms
    "headache": ["headache", "head pain", "pain in head"],
    "fainting": ["fainting", "giddiness", "unconsciousness", "syncope", "coma"],
    "urinary_disorders": ["urinary disorder", "retention of urine", "disorders of urine"],
    "cardiac_disorders": ["heart disease", "cardiac disorder", "heart failure"],
    "colic": ["colic", "abdominal pain", "pain in abdomen"],
    "sciatica": ["sciatica"],
    "epilepsy": ["epilepsy", "insanity"],
    "piles": ["piles", "hemorrhoids"],
    "jaundice": ["jaundice", "halimaka"],
    "splenomegaly": ["splenomegaly", "enlargement"],
    "horripilation": ["horripilation"],
}

# Expanded relation vocabulary
RELATION_LEXICON = {
    "causes": ["cause", "causes", "produce", "produces", "create", "creates", "induce", "induces",
               "give rise", "gives rise"],
    "leads_to": ["lead", "leads", "result", "results", "leading to"],
    "aggravates": ["aggravate", "aggravates", "vitiate", "vitiates", "increase", "increases",
                   "vitiated", "aggravated", "vitiation", "aggravation"],
    "alleviates": ["alleviate", "alleviates", "pacify", "pacifies", "decrease", "decreases",
                   "alleviated", "pacified", "diminished"],
    "associated_with": ["associated", "related", "characterized", "responsible for"],
    "manifests_as": ["manifest", "manifests", "appears as", "observed as"],
}

# Treatment context words - used to flag sentences describing remedies, not symptoms
TREATMENT_CONTEXT = [
    "enema", "paste", "decoction", "gruel", "oil", "ghee",
    "treatment", "remedy", "administered", "prescribed",
    "formula", "recipe", "powder", "prepare", "cook",
    "should be given", "should be used", "should be taken",
]


# ---------- Lemmatization ----------
def lemmatize(sentence):
    doc = nlp(sentence)
    return " ".join([token.lemma_ for token in doc])


# ---------- Detect Doshas ----------
def detect_doshas(sentence):
    """Detect all doshas mentioned in the sentence."""
    s_lower = sentence.lower()
    detected = set()

    for dosha, synonyms in DOSHAS.items():
        for syn in synonyms:
            if syn in s_lower:
                detected.add(dosha)

    # Single-letter abbreviation detection
    # Match " v " or " v," or " v." with word boundaries
    if re.search(r'\bv\b', s_lower) and len(s_lower) > 20:
        detected.add("vata")
    if re.search(r'\bp\b', s_lower) and len(s_lower) > 20:
        detected.add("pitta")
    if re.search(r'\bk\b', s_lower) and len(s_lower) > 20:
        detected.add("kapha")

    return list(detected)


# ---------- Extract Symptoms ----------
def extract_symptoms(sentence):
    """Extract normalized symptoms using multi-word matching."""
    s_lower = sentence.lower()
    found_symptoms = set()

    for canonical, surface_forms in SYMPTOM_LEXICON.items():
        for form in surface_forms:
            # Use word boundary matching for short words to avoid false positives
            if len(form) <= 4:
                if re.search(rf'\b{re.escape(form)}\b', s_lower):
                    found_symptoms.add(canonical)
                    break
            else:
                if form in s_lower:
                    found_symptoms.add(canonical)
                    break

    return list(found_symptoms)


# ---------- Extract Relations ----------
def extract_relations(sentence):
    """Extract the relationship type from the sentence."""
    s_lower = sentence.lower()
    doc = nlp(sentence.lower())

    found_relations = []

    for canonical, surface_forms in RELATION_LEXICON.items():
        for form in surface_forms:
            if form in s_lower:
                found_relations.append(canonical)
                break

    # Also check lemmas
    for token in doc:
        lemma = token.lemma_.lower()
        for canonical, surface_forms in RELATION_LEXICON.items():
            if lemma in surface_forms and canonical not in found_relations:
                found_relations.append(canonical)

    return found_relations if found_relations else ["associated_with"]


# ---------- Check if Treatment Context ----------
def is_treatment_sentence(sentence):
    """
    Check if sentence primarily describes a treatment/remedy.
    Returns True if >= 2 treatment context words found.
    """
    s_lower = sentence.lower()
    treatment_count = sum(1 for t in TREATMENT_CONTEXT if t in s_lower)
    return treatment_count >= 2


# ---------- Process All Sentences ----------
def process_sentences(sentences):
    """
    Process sentences with context-awareness.
    Distinguishes symptom descriptions from treatment descriptions.
    """
    structured_data = []
    treatment_skipped = 0
    no_symptom = 0

    for item in sentences:
        # Handle both dict (from JSON) and plain string inputs
        if isinstance(item, dict):
            sentence = item["sentence"]
            category = item.get("category", "unknown")
            pre_detected_doshas = item.get("doshas", [])
        else:
            sentence = item
            category = "unknown"
            pre_detected_doshas = []

        # Detect doshas
        doshas = detect_doshas(sentence)
        if not doshas and pre_detected_doshas:
            doshas = pre_detected_doshas

        if not doshas:
            continue

        # Extract symptoms
        symptoms = extract_symptoms(sentence)

        # Extract relations
        relations = extract_relations(sentence)

        # Flag treatment-only sentences
        is_treatment = is_treatment_sentence(sentence)

        if is_treatment and not symptoms:
            treatment_skipped += 1
            continue

        if not symptoms:
            no_symptom += 1
            continue

        # Create entries - one per dosha found
        for dosha in doshas:
            structured_data.append({
                "sentence": sentence,
                "dosha": dosha,
                "relation": relations[0],
                "symptoms": symptoms,
                "category": category,
                "is_treatment_context": is_treatment,
            })

    print(f"  Treatment-only skipped: {treatment_skipped}")
    print(f"  No symptoms found: {no_symptom}")

    return structured_data


# ---------- Load Sentences ----------
def load_sentences_json(file_path):
    """Load structured sentences from JSON (new format)."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_sentences_txt(file_path):
    """Load plain text sentences (backward compatibility)."""
    with open(file_path, "r", encoding="utf-8") as f:
        sentences = f.read().split("\n")
    return [s for s in sentences if len(s) > 5]


# ---------- Save Structured Data ----------
def save_data(data, file_name="structured_data.txt"):
    with open(file_name, "w", encoding="utf-8") as f:
        for item in data:
            f.write(str(item) + "\n")


def save_data_json(data, file_name="structured_data.json"):
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ---------- MAIN ----------
if __name__ == "__main__":

    print("=" * 60)
    print("STAGE 2: Entity & Relation Extraction (Improved)")
    print("=" * 60)

    # Try JSON first, fall back to TXT
    try:
        print("\nLoading structured sentences (JSON)...")
        sentences = load_sentences_json("sentences_structured.json")
        print(f"Total input sentences: {len(sentences)}")
    except FileNotFoundError:
        print("\nLoading filtered sentences (TXT fallback)...")
        raw = load_sentences_txt("filtered_sentences.txt")
        sentences = [{"sentence": s, "doshas": [], "category": "unknown"} for s in raw]
        print(f"Total input sentences: {len(sentences)}")

    print("\nProcessing sentences...")
    structured_data = process_sentences(sentences)

    print(f"\nTotal structured entries: {len(structured_data)}")

    # Print per-dosha stats
    dosha_counts = {}
    for item in structured_data:
        d = item["dosha"]
        dosha_counts[d] = dosha_counts.get(d, 0) + 1
    print("\nPer-dosha breakdown:")
    for dosha, count in sorted(dosha_counts.items()):
        print(f"  {dosha}: {count}")

    # Symptom frequency
    symptom_freq = {}
    for item in structured_data:
        for s in item["symptoms"]:
            symptom_freq[s] = symptom_freq.get(s, 0) + 1
    print(f"\nUnique symptoms found: {len(symptom_freq)}")
    print("Top 15 symptoms:")
    for sym, count in sorted(symptom_freq.items(), key=lambda x: -x[1])[:15]:
        print(f"  {sym}: {count}")

    # Save both formats
    save_data(structured_data, "structured_data.txt")
    save_data_json(structured_data, "structured_data.json")

    print("\nSample output:\n")
    for i in range(min(5, len(structured_data))):
        item = structured_data[i]
        print(f"  Dosha: {item['dosha']}")
        print(f"  Symptoms: {item['symptoms']}")
        print(f"  Relation: {item['relation']}")
        print(f"  Sentence: {item['sentence'][:80]}...")
        print()

    print("Saved to structured_data.txt & structured_data.json")