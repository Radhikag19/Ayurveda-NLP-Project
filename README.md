# Ayurvedic NLP Pipeline (Charaka Samhita)

An end-to-end NLP project that extracts complex medical relationships from the Ayurvedic text *Charaka Samhita*, builds a Knowledge Graph, and trains both Machine Learning (SVM) and Deep Learning (BERT) models to classify symptoms by Dosha (Vata, Pitta, Kapha).

## Pipeline Stages

1. **Information Extraction (`stage1.py`)**: Uses section-aware PDF navigation and domain-specific `spaCy` sentence segmentation to extract relevant sentences from targeted diagnostic chapters, while filtering noise such as recipes, citations, and page numbers. Yields 342 high-quality categorized sentences.

2. **Unsupervised Entity & Relation Extraction (`stage2_w2v.py`)**: Fully data-driven entity detection using Word2Vec. The **only hardcoded input** is the three Dosha class names (`vata`, `pitta`, `kapha`) — canonical Ayurvedic science, not a design choice. Word2Vec (Skip-Gram, 150-dim) is trained on the extracted corpus, dosha anchor vectors are computed, and the top-40 most contextually similar vocabulary words to each dosha are auto-discovered via cosine similarity. Overlap resolution assigns each word exclusively to its closest dosha cluster. No manual symptom lists. Relation types (causes, aggravates, alleviates) are extracted via verb pattern matching.

3. **Knowledge Graph (`stage3.py`)**: Transforms extracted dosha-symptom relationships into RDF-style triples `(Dosha | Relation | Symptom)` and builds a directed NetworkX graph (45 nodes, 108 edges). Visualized with Spring Layout and saved as `knowledge_graph.png`.

4. **Machine Learning — SVM (`stage4.py`)**: Generates training data using 25 clinical natural-language templates (e.g. *"aggravated pitta causes burning"*) to avoid noisy keyword concatenation. Implements a TF-IDF (bigram) + Linear SVM pipeline achieving **85% classification accuracy**.

5. **Deep Learning — BERT (`stage5.py`)**: Fine-tunes `bert-base-uncased` (110M parameters) for 3-class Dosha classification using the HuggingFace `Trainer` API. Trained for 8 epochs with warmup, weight decay, and per-epoch F1 evaluation. Achieves **92% classification accuracy**. Model saved to `results/checkpoint-432/` for zero-shot inference.

6. **Visualization Suite (`stage6_visualize.py`)**: Generates 13 high-quality performance charts including Confusion Matrices, ROC-AUC Curves, **Precision-Recall Curves**, Feature Importance (SVM), Learning Curve, **t-SNE Embeddings** of BERT's internal representations, **Error Analysis** (misclassification breakdown), and side-by-side comparative benchmarks between SVM and BERT.

## Key Features

* **Fully Unsupervised Entity Detection**: Dosha-symptom vocabulary is auto-discovered by Word2Vec from the Charaka text itself — zero manual annotation required.
* **Zero-Shot BERT Inference**: The fine-tuned BERT model loads directly from `checkpoint-432` for inference without re-training.
* **Explainable AI**: Linear SVM feature importance reveals exactly which words drive each Dosha classification decision.
* **Comprehensive Evaluation**: ROC-AUC, Precision-Recall curves, t-SNE clustering, and sentence-level error analysis.
* **Validated Knowledge Graph**: 250 unique RDF triples linking Doshas to symptoms, queryable for clinical decision support.

## Results

| Model | Accuracy | Macro F1 | Training Time |
|-------|----------|----------|---------------|
| TF-IDF + Linear SVM | 85% | 0.85 | ~2 seconds |
| Fine-tuned BERT | **92%** | **0.92** | ~55 minutes |

## Usage

Install dependencies and run stages in sequence:
```bash
pip install -r requirements.txt
python stage1.py
python stage2_w2v.py
python stage3.py
python stage4.py
python stage5.py
python stage6_visualize.py
```

## Key Output Files

| File | Description |
|------|-------------|
| `sentences_structured.json` | 342 categorized sentences from Stage 1 |
| `structured_data.json` | Dosha-symptom relationship database from Stage 2 |
| `w2v_dosha_clusters.json` | Auto-discovered Word2Vec dosha cluster vocabularies |
| `word2vec_charaka.model` | Trained Word2Vec model |
| `triples.txt` | Knowledge graph RDF triples |
| `knowledge_graph.png` | Visual knowledge graph |
| `results/checkpoint-432/` | Fine-tuned BERT model weights (438MB) |
| `vis_*.png` | All 13 evaluation and comparison charts |
