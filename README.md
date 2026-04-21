# Ayurvedic NLP Pipeline (Charaka Samhita)

An end-to-end NLP project that extracts complex medical relationships from the Ayurvedic text *Charaka Samhita*, builds a Knowledge Graph, and trains both Machine Learning (SVM) and Deep Learning (BERT) models to classify symptoms by Dosha (Vata, Pitta, Kapha).

## Pipeline Stages

1. **Information Extraction (`stage1.py`)**: Uses section-aware PDF navigation and domain-specific `spaCy` matching to pull out relevant sentences covering anatomy, pathology, and symptoms while filtering out unhelpful formatting and recipes.
2. **Entity & Relation Extraction (`stage2.py`)**: Applies a comprehensive synonym ontology to recognize 50+ unique symptoms and identifies their causal relationship with the 3 Doshas, producing structured JSON.
3. **Knowledge Graph (`stage3.py`)**: Transforms extracted relationships into a visual, directed property graph plotting paths from Doshas to Symptoms.
4. **Machine Learning (`stage4.py`)**: Uses clinical natural-language templates to generate a robust training dataset. Implements a TF-IDF + Linear SVM pipeline that automatically generates learning curves and feature importance plots.
5. **Deep Learning (`stage5.py`)**: Fine-tunes a `bert-base-uncased` language model for maximum contextual interpretation, saving checkpoints locally for zero-shot inference.
6. **Visualization Suite (`stage6_visualize.py`)**: Generates comparative analytics charts, including Confusion Matrices, aggregate ROC-AUC curves, and t-SNE 2D clustering on BERT's hidden embeddings.

## Key Features
* **Zero-Shot Inference**: Analyze the fine-tuned BERT model natively without re-training.
* **Explainable AI**: SVM outputs feature importance weights, showing exactly which words push the model toward which Dosha.
* **Contextual AI**: BERT captures high-level symptom descriptions that don't match exact keywords.

## Usage
Simply install requirements and run the stages in sequence.
```bash
pip install -r requirements.txt
python stage1.py
python stage2.py
python stage3.py
python stage4.py
python stage5.py
python stage6_visualize.py
```
