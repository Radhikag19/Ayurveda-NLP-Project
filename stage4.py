# ==========================================
# STEP 4: SVM CLASSIFICATION (IMPROVED)
# ==========================================
# Uses natural-language dataset generation + original sentences.
# Reads from structured_data.json for richer data.

import random
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report

random.seed(42)

# ============================================================
# NATURAL LANGUAGE TEMPLATES
# ============================================================
# These generate realistic training sentences instead of
# keyword-only samples like "coldness fever body"

TEMPLATES = [
    # Cause/effect patterns
    "aggravated {dosha} causes {symptom}",
    "aggravated {dosha} causes {symptom} and {symptom2}",
    "{dosha} imbalance leads to {symptom}",
    "{dosha} imbalance leads to {symptom} and {symptom2}",
    "when {dosha} is vitiated the patient experiences {symptom}",
    "when {dosha} is vitiated the patient suffers from {symptom} and {symptom2}",
    "excess {dosha} produces {symptom}",
    "vitiated {dosha} produces {symptom} and {symptom2}",

    # Symptom-first patterns
    "{symptom} is a common symptom of {dosha} disorder",
    "{symptom} and {symptom2} are symptoms of {dosha} imbalance",
    "{symptom} is commonly observed in {dosha} disorders",
    "the patient shows signs of {symptom} due to {dosha} vitiation",

    # Clinical patterns
    "the patient with {dosha} constitution suffers from {symptom}",
    "{dosha} aggravation results in {symptom} along with {symptom2}",
    "vitiated {dosha} manifests as {symptom}",
    "in {dosha} disorders {symptom} is commonly observed",
    "{symptom} and {symptom2} indicate {dosha} imbalance",
    "due to {dosha} vitiation the person experiences {symptom}",
    "aggravation of {dosha} leads to disorders like {symptom} and {symptom2}",
    "the person with aggravated {dosha} shows symptoms of {symptom}",

    # Descriptive patterns
    "in conditions of {dosha} excess {symptom} is often seen",
    "{dosha} type patients commonly present with {symptom} and {symptom2}",
    "increased {dosha} in the body results in {symptom}",
    "when {dosha} dosha is in excess it causes {symptom} in the patient",
    "{symptom} occurs due to the aggravation of {dosha} dosha",
]


# ---------- Load Data ----------
def load_structured_data(file_path):
    """Load structured data from JSON (new format)."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_triples(file_path):
    """Load triples from text file (backward compatibility)."""
    data = {}
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) != 3:
                continue
            dosha = parts[0].strip()
            symptom = parts[2].strip()
            if dosha not in data:
                data[dosha] = []
            data[dosha].append(symptom)
    return data


# ---------- Build Dosha-Symptom Map from Structured Data ----------
def build_dosha_symptom_map(structured_data):
    """
    Build a map of dosha -> list of symptoms from structured data.
    Also collect original sentences per dosha for training.
    """
    dosha_symptoms = {}
    dosha_sentences = {}

    for item in structured_data:
        dosha = item["dosha"]
        symptoms = item["symptoms"]
        sentence = item["sentence"]

        if dosha not in dosha_symptoms:
            dosha_symptoms[dosha] = set()
            dosha_sentences[dosha] = []

        for s in symptoms:
            dosha_symptoms[dosha].add(s)

        # Keep non-treatment original sentences for training
        if not item.get("is_treatment_context", False):
            dosha_sentences[dosha].append(sentence)

    # Convert sets to lists
    for d in dosha_symptoms:
        dosha_symptoms[d] = list(dosha_symptoms[d])

    return dosha_symptoms, dosha_sentences


# ---------- Create Natural Language Dataset ----------
def create_dataset(dosha_symptoms, dosha_sentences, samples_per_class=200):
    """
    Generate training data using:
    1. Natural language templates (primary)
    2. Original extracted sentences (secondary)
    """
    texts = []
    labels = []

    for dosha, symptoms in dosha_symptoms.items():
        if not symptoms:
            continue

        # --- Part 1: Template-based generation ---
        for _ in range(samples_per_class):
            template = random.choice(TEMPLATES)

            s1 = random.choice(symptoms)
            s2 = random.choice(symptoms)
            # Ensure s2 is different from s1 if possible
            if len(symptoms) > 1:
                while s2 == s1:
                    s2 = random.choice(symptoms)

            sentence = template.format(dosha=dosha, symptom=s1, symptom2=s2)
            texts.append(sentence)
            labels.append(dosha)

        # --- Part 2: Add original sentences ---
        for sent in dosha_sentences.get(dosha, []):
            # Clean and use original sentences
            clean_sent = sent.replace("\n", " ").strip()
            if len(clean_sent.split()) >= 5:
                texts.append(clean_sent)
                labels.append(dosha)

    return texts, labels


# ---------- Train SVM ----------
def train_svm(X_train, X_test, y_train, y_test):

    print("\nTraining SVM...")

    # Use n-gram TF-IDF for better feature capture
    vectorizer = TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2),     # unigrams + bigrams
        max_features=5000,
        min_df=2,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Use linear SVM with class weight balancing
    model = SVC(
        kernel='linear',
        C=1.0,
        class_weight='balanced',
        random_state=42,
    )
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)

    print("\n" + "=" * 50)
    print("SVM Classification Results")
    print("=" * 50)
    print(classification_report(y_test, predictions))

    return model, vectorizer


# ---------- MAIN ----------
if __name__ == "__main__":

    print("=" * 60)
    print("STAGE 4: SVM Classification (Improved)")
    print("=" * 60)

    # Try loading JSON structured data first
    try:
        print("\nLoading structured data (JSON)...")
        structured_data = load_structured_data("structured_data.json")
        dosha_symptoms, dosha_sentences = build_dosha_symptom_map(structured_data)

        print("\nDosha-symptom summary:")
        for dosha, symptoms in dosha_symptoms.items():
            print(f"  {dosha}: {len(symptoms)} unique symptoms")
            print(f"    Original sentences: {len(dosha_sentences.get(dosha, []))}")

    except FileNotFoundError:
        print("\nFalling back to triples.txt...")
        data = load_triples("triples.txt")
        dosha_symptoms = data
        dosha_sentences = {d: [] for d in data}

    # Create dataset
    samples_per_class = 200
    print(f"\nCreating dataset ({samples_per_class} template samples per class + originals)...")
    texts, labels = create_dataset(dosha_symptoms, dosha_sentences, samples_per_class=samples_per_class)

    print(f"Total samples: {len(texts)}")

    # Count per-class distribution
    from collections import Counter
    dist = Counter(labels)
    for label, count in sorted(dist.items()):
        print(f"  {label}: {count}")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

    # Preview some samples
    print("\nSample training data:")
    for i in range(min(5, len(X_train))):
        print(f"  [{y_train[i]}] {X_train[i][:80]}")

    # ---------- SVM ----------
    model, vectorizer = train_svm(X_train, X_test, y_train, y_test)