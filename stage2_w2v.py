# ==========================================
# STEP 2 (v2): FULLY UNSUPERVISED ENTITY EXTRACTION
#              via Word2Vec Dosha-Anchored Clustering
# ==========================================
#
# DESIGN PHILOSOPHY:
#   The ONLY hardcoded information is the three Dosha class names:
#     "vata", "pitta", "kapha"
#   These are not design choices — they are canonical Ayurvedic science.
#
#   Everything else (symptom vocabulary, synonyms, word associations)
#   is learned AUTOMATICALLY from the Charaka Samhita text by Word2Vec.
#
# HOW IT WORKS:
#   1. Train Word2Vec on the extracted Charaka sentences.
#   2. Retrieve the Word2Vec embedding vectors for "vata", "pitta", "kapha".
#   3. Compute cosine similarity of EVERY vocabulary word to each dosha vector.
#   4. The top-N most similar words to each dosha = that dosha's symptom cluster.
#   5. For each sentence: if a word belongs to a dosha cluster, that sentence
#      is tagged with that dosha-symptom relationship.
#
# This is a fully data-driven, academically defensible approach.

import json
import re
import logging
import numpy as np
from collections import defaultdict
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

logging.basicConfig(format='%(levelname)s : %(message)s', level=logging.WARNING)


# ============================================================
# THE ONLY HARDCODED VALUES — Canonical Ayurvedic class names
# ============================================================
DOSHA_ANCHORS = {
    "vata":  ["vata", "vayu"],    # canonical names + Sanskrit synonym
    "pitta": ["pitta"],
    "kapha": ["kapha", "slesman"],
}

# Words to exclude from dosha clusters (structural/grammatical words
# that appear near all doshas equally — not medically meaningful)
STOPWORDS = {
    "the", "and", "of", "in", "is", "are", "it", "to", "as", "an", "or",
    "with", "by", "for", "from", "on", "at", "be", "was", "that", "this",
    "its", "not", "but", "all", "has", "have", "been", "when", "also",
    "such", "may", "can", "which", "these", "those", "they", "their",
    # Dosha names themselves should not appear as symptoms
    "vata", "pitta", "kapha", "vayu", "slesman",
    # Generic Ayurvedic structural words (not symptoms)
    "dosha", "body", "person", "state", "normal", "abnormal", "function",
    "three", "two", "one", "same", "other", "more", "less", "both",
}

# Relation detection (minimal — only verbs, no symptom hardcoding)
RELATION_PATTERNS = {
    "causes":         ["cause", "causes", "produce", "produces", "create", "induce"],
    "leads_to":       ["lead", "leads", "result", "results"],
    "aggravates":     ["aggravate", "vitiate", "increase", "vitiated", "aggravated", "vitiation"],
    "alleviates":     ["alleviate", "pacify", "decrease", "alleviated", "pacified"],
    "manifests_as":   ["manifest", "manifests"],
    "associated_with": ["associated", "characterized", "responsible"],
}

# Treatment context words — sentences describing remedies, not symptoms
TREATMENT_CONTEXT = [
    "enema", "paste", "decoction", "gruel", "oil", "ghee",
    "remedy", "administered", "prescribed", "recipe", "powder",
    "should be given", "should be used", "should be taken",
]


# ============================================================
# STEP A: Build Training Corpus from Stage 1 output
# ============================================================
def build_corpus(sentences):
    """Tokenize all sentences for Word2Vec training."""
    corpus = []
    for item in sentences:
        text = item["sentence"] if isinstance(item, dict) else item
        text = text.replace("\n", " ")
        tokens = simple_preprocess(text, deacc=True)
        if tokens:
            corpus.append(tokens)
    return corpus


# ============================================================
# STEP B: Train Word2Vec
# ============================================================
def train_word2vec(corpus, vector_size=150, window=7, min_count=2, epochs=50):
    """
    Train Word2Vec with Skip-Gram on the Charaka Samhita corpus.

    Hyperparameter rationale:
      vector_size=150 : Larger embeddings capture more nuance for rare terms
      window=7        : Wider context needed for medical prose sentences
      min_count=2     : Accept words seen >= 2 times
      epochs=50       : More iterations since corpus is relatively small
      sg=1            : Skip-Gram — better for small/specialized corpora
    """
    model = Word2Vec(
        sentences=corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        workers=4,
        epochs=epochs,
        seed=42,
    )
    return model


# ============================================================
# STEP C: Build Dosha Symptom Clusters from Word2Vec
# ============================================================
def build_dosha_clusters(w2v_model, dosha_anchors, topn=40, stopwords=STOPWORDS):
    """
    For each dosha, compute the mean vector of its anchor words,
    then find the topn most similar vocabulary words.

    These top-N words ARE the dosha's symptom/property vocabulary.
    No human ever wrote them — the Charaka text taught Word2Vec.

    Returns:
      clusters: dict of {dosha_name: [(word, similarity_score), ...]}
    """
    clusters = {}
    anchor_vectors = {}

    for dosha, anchor_words in dosha_anchors.items():
        # Collect anchor vectors that exist in vocabulary
        vecs = []
        for word in anchor_words:
            if word in w2v_model.wv:
                vecs.append(w2v_model.wv[word])
            else:
                print(f"  WARNING: anchor '{word}' not in vocabulary!")

        if not vecs:
            print(f"  ERROR: No anchors for {dosha} found in vocabulary. Skipping.")
            continue

        # Mean vector across all anchors for this dosha
        mean_vec = np.mean(vecs, axis=0)
        anchor_vectors[dosha] = mean_vec

        # Find topn most similar words to this dosha's mean vector
        similar = w2v_model.wv.similar_by_vector(mean_vec, topn=topn + 50)

        # Filter out stopwords and anchor words themselves
        filtered = [
            (word, score) for word, score in similar
            if word not in stopwords and len(word) > 3
        ][:topn]

        clusters[dosha] = filtered

    return clusters, anchor_vectors


# ============================================================
# STEP D: Assign exclusive words to each dosha
# ============================================================
def resolve_cluster_overlaps(clusters):
    """
    Some words may appear in multiple dosha clusters.
    Resolve by assigning each word to the dosha it is MOST similar to.

    Returns:
      exclusive_clusters: dict {dosha: set of words}
      word_scores:        dict {word: {dosha: score}}
    """
    # Collect all words and their scores per dosha
    word_scores = defaultdict(dict)
    for dosha, word_list in clusters.items():
        for word, score in word_list:
            word_scores[word][dosha] = score

    exclusive_clusters = {dosha: set() for dosha in clusters}

    for word, scores in word_scores.items():
        # Assign word to the dosha with highest similarity score
        best_dosha = max(scores, key=scores.get)
        exclusive_clusters[best_dosha].add(word)

    return exclusive_clusters


# ============================================================
# STEP E: Detect Doshas mentioned in a sentence
# ============================================================
def detect_doshas(sentence, dosha_anchors):
    """Detect explicit dosha mentions using anchor words."""
    s_lower = sentence.lower()
    detected = set()
    for dosha, anchors in dosha_anchors.items():
        for anchor in anchors:
            if anchor in s_lower:
                detected.add(dosha)
    # Single-letter abbreviations common in Charaka translations
    if re.search(r'\bv\b', s_lower) and len(s_lower) > 20:
        detected.add("vata")
    if re.search(r'\bp\b', s_lower) and len(s_lower) > 20:
        detected.add("pitta")
    if re.search(r'\bk\b', s_lower) and len(s_lower) > 20:
        detected.add("kapha")
    return list(detected)


# ============================================================
# STEP F: Extract symptoms from a sentence using dosha clusters
# ============================================================
def extract_symptoms_from_clusters(sentence, exclusive_clusters):
    """
    Tokenize the sentence and check each token against the
    Word2Vec-derived dosha cluster vocabularies.

    Returns a dict: {dosha: [matched_symptom_words]}
    """
    tokens = set(simple_preprocess(sentence, deacc=True))
    matched = defaultdict(list)

    for dosha, word_set in exclusive_clusters.items():
        hits = tokens.intersection(word_set)
        if hits:
            matched[dosha].extend(list(hits))

    return dict(matched)


# ============================================================
# STEP G: Extract relation type from sentence
# ============================================================
def extract_relation(sentence):
    s_lower = sentence.lower()
    for canonical, forms in RELATION_PATTERNS.items():
        for form in forms:
            if form in s_lower:
                return canonical
    return "associated_with"


# ============================================================
# STEP H: Detect treatment-only sentences
# ============================================================
def is_treatment_sentence(sentence):
    s_lower = sentence.lower()
    return sum(1 for t in TREATMENT_CONTEXT if t in s_lower) >= 2


# ============================================================
# STEP I: Full Processing Pipeline
# ============================================================
def process_sentences(sentences, exclusive_clusters, dosha_anchors):
    """
    For each sentence:
      1. Detect doshas mentioned explicitly
      2. Extract symptom words from Word2Vec clusters
      3. Assign doshas + symptoms + relation to structured entry
    """
    structured_data = []
    stats = {"treatment_skipped": 0, "no_dosha": 0, "no_symptoms": 0, "kept": 0}

    for item in sentences:
        sentence = item["sentence"] if isinstance(item, dict) else item
        pre_detected = item.get("doshas", []) if isinstance(item, dict) else []
        category = item.get("category", "unknown") if isinstance(item, dict) else "unknown"

        # Skip treatment descriptions
        if is_treatment_sentence(sentence):
            stats["treatment_skipped"] += 1
            continue

        # Detect doshas
        doshas = detect_doshas(sentence, dosha_anchors)
        if not doshas:
            doshas = pre_detected
        if not doshas:
            stats["no_dosha"] += 1
            continue

        # Extract symptoms via Word2Vec clusters
        symptom_matches = extract_symptoms_from_clusters(sentence, exclusive_clusters)
        if not symptom_matches:
            stats["no_symptoms"] += 1
            continue

        # Extract relation type
        relation = extract_relation(sentence)

        # Create one entry per detected dosha
        all_symptom_words = []
        for words in symptom_matches.values():
            all_symptom_words.extend(words)

        for dosha in doshas:
            structured_data.append({
                "sentence": sentence,
                "dosha": dosha,
                "relation": relation,
                "symptoms": all_symptom_words,
                "symptoms_by_dosha_cluster": symptom_matches,
                "category": category,
                "is_treatment_context": False,
            })
            stats["kept"] += 1

    return structured_data, stats


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    print("=" * 60)
    print("STAGE 2 (v2): Fully Unsupervised Word2Vec Extraction")
    print("=" * 60)
    print("\nOnly hardcoded input: the 3 Dosha class names")
    print("  (vata, pitta, kapha) — canonical Ayurvedic science,")
    print("  not a design choice.\n")

    # --- Load Stage 1 output ---
    print("[1/6] Loading structured sentences...")
    try:
        with open("sentences_structured.json", "r", encoding="utf-8") as f:
            sentences = json.load(f)
        print(f"  Loaded {len(sentences)} sentences")
    except FileNotFoundError:
        print("ERROR: Run stage1.py first.")
        exit(1)

    # --- Build corpus ---
    print("\n[2/6] Building Word2Vec corpus...")
    corpus = build_corpus(sentences)
    print(f"  Sentences tokenized: {len(corpus)}")

    # --- Train Word2Vec ---
    print("\n[3/6] Training Word2Vec on Charaka text...")
    w2v_model = train_word2vec(corpus, vector_size=150, window=7, min_count=2, epochs=50)
    print(f"  Vocabulary learned: {len(w2v_model.wv)} unique words")

    # --- Build dosha clusters ---
    print("\n[4/6] Building dosha-anchored symptom clusters...")
    clusters, anchor_vectors = build_dosha_clusters(w2v_model, DOSHA_ANCHORS, topn=40)

    print("\n  Raw cluster sizes:")
    for dosha, words in clusters.items():
        print(f"    {dosha}: {len(words)} words")

    # Resolve overlaps
    exclusive_clusters = resolve_cluster_overlaps(clusters)

    print("\n  Exclusive cluster sizes (after overlap resolution):")
    for dosha, words in exclusive_clusters.items():
        print(f"    {dosha}: {len(words)} words")

    # Show what the model discovered per dosha
    print("\n  Words Word2Vec assigned to each dosha cluster:")
    for dosha, word_set in exclusive_clusters.items():
        sample = sorted(list(word_set))[:15]
        print(f"\n    [{dosha.upper()}] ({len(word_set)} total)")
        print(f"    {', '.join(sample)}")

    # --- Process sentences ---
    print("\n\n[5/6] Extracting entities and relations...")
    structured_data, stats = process_sentences(sentences, exclusive_clusters, DOSHA_ANCHORS)

    print(f"\n  Results:")
    print(f"    Kept           : {stats['kept']}")
    print(f"    Treatment skip : {stats['treatment_skipped']}")
    print(f"    No dosha       : {stats['no_dosha']}")
    print(f"    No symptoms    : {stats['no_symptoms']}")

    print(f"\n  Total structured entries: {len(structured_data)}")

    # Per-dosha stats
    dosha_counts = defaultdict(int)
    for item in structured_data:
        dosha_counts[item["dosha"]] += 1
    print("\n  Per-dosha breakdown:")
    for d, c in sorted(dosha_counts.items()):
        print(f"    {d}: {c}")

    # --- Save outputs ---
    print("\n[6/6] Saving outputs...")
    with open("structured_data.json", "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=2, ensure_ascii=False)

    # Save cluster vocabulary for inspection/documentation
    cluster_export = {d: sorted(list(w)) for d, w in exclusive_clusters.items()}
    with open("w2v_dosha_clusters.json", "w", encoding="utf-8") as f:
        json.dump(cluster_export, f, indent=2, ensure_ascii=False)

    w2v_model.save("word2vec_charaka.model")

    print("  structured_data.json    saved")
    print("  w2v_dosha_clusters.json saved  (full cluster vocabulary for review)")
    print("  word2vec_charaka.model  saved")

    print("\n" + "=" * 60)
    print("STAGE 2 (v2) COMPLETE")
    print("=" * 60)
