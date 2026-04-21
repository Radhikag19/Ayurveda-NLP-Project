# ==========================================
# STEP 5: BERT CLASSIFICATION (IMPROVED)
# ==========================================
# Uses natural-language dataset generation + improved training config.
# Reads from structured_data.json for richer data.

import random
import json
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

random.seed(42)

# ============================================================
# NATURAL LANGUAGE TEMPLATES (same as Stage 4)
# ============================================================

TEMPLATES = [
    "aggravated {dosha} causes {symptom}",
    "aggravated {dosha} causes {symptom} and {symptom2}",
    "{dosha} imbalance leads to {symptom}",
    "{dosha} imbalance leads to {symptom} and {symptom2}",
    "when {dosha} is vitiated the patient experiences {symptom}",
    "when {dosha} is vitiated the patient suffers from {symptom} and {symptom2}",
    "excess {dosha} produces {symptom}",
    "vitiated {dosha} produces {symptom} and {symptom2}",
    "{symptom} is a common symptom of {dosha} disorder",
    "{symptom} and {symptom2} are symptoms of {dosha} imbalance",
    "{symptom} is commonly observed in {dosha} disorders",
    "the patient shows signs of {symptom} due to {dosha} vitiation",
    "the patient with {dosha} constitution suffers from {symptom}",
    "{dosha} aggravation results in {symptom} along with {symptom2}",
    "vitiated {dosha} manifests as {symptom}",
    "in {dosha} disorders {symptom} is commonly observed",
    "{symptom} and {symptom2} indicate {dosha} imbalance",
    "due to {dosha} vitiation the person experiences {symptom}",
    "aggravation of {dosha} leads to disorders like {symptom} and {symptom2}",
    "the person with aggravated {dosha} shows symptoms of {symptom}",
    "in conditions of {dosha} excess {symptom} is often seen",
    "{dosha} type patients commonly present with {symptom} and {symptom2}",
    "increased {dosha} in the body results in {symptom}",
    "when {dosha} dosha is in excess it causes {symptom} in the patient",
    "{symptom} occurs due to the aggravation of {dosha} dosha",
]


# ---------- Load Data ----------
def load_structured_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_triples(file_path):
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


# ---------- Build Dosha-Symptom Map ----------
def build_dosha_symptom_map(structured_data):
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

        if not item.get("is_treatment_context", False):
            dosha_sentences[dosha].append(sentence)

    for d in dosha_symptoms:
        dosha_symptoms[d] = list(dosha_symptoms[d])

    return dosha_symptoms, dosha_sentences


# ---------- Create Natural Language Dataset ----------
def create_dataset(dosha_symptoms, dosha_sentences, samples_per_class=300):
    texts = []
    labels = []

    for dosha, symptoms in dosha_symptoms.items():
        if not symptoms:
            continue

        # Template-based generation
        for _ in range(samples_per_class):
            template = random.choice(TEMPLATES)
            s1 = random.choice(symptoms)
            s2 = random.choice(symptoms)
            if len(symptoms) > 1:
                while s2 == s1:
                    s2 = random.choice(symptoms)

            sentence = template.format(dosha=dosha, symptom=s1, symptom2=s2)
            texts.append(sentence)
            labels.append(dosha)

        # Original sentences
        for sent in dosha_sentences.get(dosha, []):
            clean_sent = sent.replace("\n", " ").strip()
            if len(clean_sent.split()) >= 5:
                texts.append(clean_sent)
                labels.append(dosha)

    return texts, labels


# ---------- Label Encoding ----------
label_map = {"vata": 0, "pitta": 1, "kapha": 2}
reverse_label_map = {0: "vata", 1: "pitta", 2: "kapha"}

def encode_labels(labels):
    return [label_map[l] for l in labels]


# ---------- Compute Metrics ----------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


# ---------- MAIN ----------
if __name__ == "__main__":

    print("=" * 60)
    print("STAGE 5: BERT Classification (Improved)")
    print("=" * 60)

    # Load data
    try:
        print("\nLoading structured data (JSON)...")
        structured_data = load_structured_data("structured_data.json")
        dosha_symptoms, dosha_sentences = build_dosha_symptom_map(structured_data)

        print("\nDosha-symptom summary:")
        for dosha, symptoms in dosha_symptoms.items():
            print(f"  {dosha}: {len(symptoms)} unique symptoms, {len(dosha_sentences.get(dosha, []))} sentences")

    except FileNotFoundError:
        print("\nFalling back to triples.txt...")
        data = load_triples("triples.txt")
        dosha_symptoms = data
        dosha_sentences = {d: [] for d in data}

    # Create dataset (more samples for BERT)
    samples_per_class = 300
    print(f"\nCreating dataset ({samples_per_class} template samples per class + originals)...")
    texts, labels = create_dataset(dosha_symptoms, dosha_sentences, samples_per_class=samples_per_class)
    labels = encode_labels(labels)

    print(f"Total samples: {len(texts)}")
    from collections import Counter
    dist = Counter(labels)
    for label_id, count in sorted(dist.items()):
        print(f"  {reverse_label_map[label_id]}: {count}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

    # Tokenizer
    print("\nLoading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    train_dataset = Dataset.from_dict({"text": X_train, "label": y_train})
    test_dataset = Dataset.from_dict({"text": X_test, "label": y_test})

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)

    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    # Model
    print("Loading BERT model...")
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3)

    # Improved training arguments
    training_args = TrainingArguments(
        output_dir="./results",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=8,
        warmup_steps=50,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir="./logs",
        logging_steps=10,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    print("\nTraining BERT...")
    trainer.train()

    print("\nEvaluating...")
    predictions = trainer.predict(test_dataset)
    preds = predictions.predictions.argmax(axis=1)

    print("\n" + "=" * 50)
    print("BERT Classification Results")
    print("=" * 50)
    print(classification_report(
        y_test, preds,
        target_names=["vata", "pitta", "kapha"]
    ))
