# ==========================================
# STEP 6: VISUALIZATION SUITE (SVM vs BERT)
# ==========================================
import json
import random
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_fscore_support,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE

import torch
from transformers import BertTokenizer, BertForSequenceClassification
from datasets import Dataset

# Use non-interactive backend
matplotlib.use('Agg')
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Set global plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("colorblind")

# Configuration
DOSHAS = ["vata", "pitta", "kapha"]
LABEL_MAP = {"vata": 0, "pitta": 1, "kapha": 2}
REVERSE_MAP = {0: "vata", 1: "pitta", 2: "kapha"}
COLORS = {"vata": "#1f77b4", "pitta": "#ff7f0e", "kapha": "#2ca02c"}

# Import logic from stage4/5 
# We redefine the core here so this script is self-contained and guarantees exact same data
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

def prepare_data(samples_per_class=200):
    with open("structured_data.json", "r", encoding="utf-8") as f:
        structured_data = json.load(f)
        
    dosha_symptoms = {d: set() for d in DOSHAS}
    dosha_sentences = {d: [] for d in DOSHAS}
    
    for item in structured_data:
        dosha, syms, sent = item["dosha"], item["symptoms"], item["sentence"]
        if dosha in dosha_symptoms:
            for s in syms: dosha_symptoms[dosha].add(s)
            if not item.get("is_treatment_context", False):
                dosha_sentences[dosha].append(sent)

    for d in dosha_symptoms: dosha_symptoms[d] = list(dosha_symptoms[d])

    texts, labels = [], []
    for dosha, symptoms in dosha_symptoms.items():
        if not symptoms: continue
        for _ in range(samples_per_class):
            template = random.choice(TEMPLATES)
            s1, s2 = random.choice(symptoms), random.choice(symptoms)
            if len(symptoms) > 1:
                while s2 == s1: s2 = random.choice(symptoms)
            texts.append(template.format(dosha=dosha, symptom=s1, symptom2=s2))
            labels.append(dosha)
            
        for sent in dosha_sentences.get(dosha, []):
            if len(sent.split()) >= 5:
                texts.append(sent.replace("\n", " ").strip())
                labels.append(dosha)
                
    return train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)


def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred, labels=DOSHAS)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=DOSHAS, yticklabels=DOSHAS)
    plt.title(f'Confusion Matrix: {title}', fontsize=14, pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def plot_pr_curves(y_true_binary, y_scores, title, filename):
    """
    Plot Precision-Recall curves per class.
    More informative than ROC for slightly imbalanced datasets.
    Average Precision (AP) summarises the curve as a single number.
    """
    plt.figure(figsize=(10, 8))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for i, (dosha, color) in enumerate(zip(DOSHAS, colors)):
        precision, recall, _ = precision_recall_curve(y_true_binary[:, i], y_scores[:, i])
        ap = average_precision_score(y_true_binary[:, i], y_scores[:, i])
        plt.plot(recall, precision, color=color, lw=2,
                 label=f'{dosha.capitalize()} (AP = {ap:.2f})')

    # Baseline: random classifier AP = class prevalence (~0.33 for balanced)
    plt.axhline(y=1/3, color='gray', linestyle='--', lw=1.5, label='Random Baseline (AP = 0.33)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curves: {title}', fontsize=14)
    plt.legend(loc='lower left', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def run_error_analysis(sentences, y_true, y_pred, model_name, output_file):
    """
    Produce a detailed error analysis:
      - Lists every misclassified sentence
      - Shows true label vs predicted label
      - Groups errors by confusion pair (e.g., Vata predicted as Pitta)
      - Saves a summary bar chart of error distribution
    """
    errors = []
    for sent, true, pred in zip(sentences, y_true, y_pred):
        if true != pred:
            errors.append({"sentence": sent, "true": true, "predicted": pred})

    total = len(y_true)
    n_errors = len(errors)
    accuracy = (total - n_errors) / total

    print(f"\n{'='*60}")
    print(f"ERROR ANALYSIS — {model_name}")
    print(f"{'='*60}")
    print(f"Total test samples : {total}")
    print(f"Correct            : {total - n_errors}")
    print(f"Misclassified      : {n_errors}  ({(n_errors/total)*100:.1f}%)")
    print(f"Accuracy           : {accuracy:.4f}")

    # Group errors by (true, predicted) confusion pair
    confusion_pairs = {}
    for e in errors:
        key = f"{e['true']} -> {e['predicted']}"
        confusion_pairs[key] = confusion_pairs.get(key, 0) + 1

    print(f"\nConfusion Pairs (True -> Predicted):")
    for pair, count in sorted(confusion_pairs.items(), key=lambda x: -x[1]):
        print(f"  {pair}: {count} errors")

    # Print sample misclassified sentences (up to 5 per confusion pair)
    print(f"\nSample Misclassified Sentences:")
    shown = {}
    for e in errors:
        key = f"{e['true']} -> {e['predicted']}"
        if shown.get(key, 0) < 3:     # show max 3 samples per confusion pair
            print(f"  [{key}]")
            print(f"    {e['sentence'][:120]}")
            shown[key] = shown.get(key, 0) + 1

    # Save error distribution bar chart
    if confusion_pairs:
        plt.figure(figsize=(10, 5))
        pairs = list(confusion_pairs.keys())
        counts = [confusion_pairs[p] for p in pairs]
        bar_colors = ['#d62728' if p.split(' -> ')[0] != p.split(' -> ')[1] else '#2ca02c' for p in pairs]
        plt.bar(pairs, counts, color='#d62728', edgecolor='black')
        plt.title(f'Misclassification Distribution - {model_name}', fontsize=14)
        plt.xlabel('Confusion Pair (True -> Predicted)', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(rotation=30, ha='right')
        for i, v in enumerate(counts):
            plt.text(i, v + 0.1, str(v), ha='center', fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300)
        plt.close()
        print(f"  Error chart saved to {output_file}")

    return errors


def plot_roc_curves(y_true_binary, y_scores, title, filename):
    plt.figure(figsize=(10, 8))
    for i, color in zip(range(3), ['#1f77b4', '#ff7f0e', '#2ca02c']):
        fpr, tpr, _ = roc_curve(y_true_binary[:, i], y_scores[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'ROC curve of class {REVERSE_MAP[i]} (area = {roc_auc:0.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'Multi-class ROC: {title}', fontsize=14)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def run_svm_and_visualize(X_train, X_test, y_train, y_test):
    print("\n--- Running SVM Visualizations ---")
    
    # 1. Train Model
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000, min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = SVC(kernel='linear', C=1.0, class_weight='balanced', probability=True, random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    y_prob = model.predict_proba(X_test_vec)
    
    metrics = precision_recall_fscore_support(y_test, y_pred, average=None, labels=DOSHAS)
    macro_metrics = precision_recall_fscore_support(y_test, y_pred, average='macro')
    acc = np.mean(y_pred == y_test)

    # 2. Confusion Matrix, ROC & PR Curves
    plot_confusion_matrix(y_test, y_pred, "SVM TF-IDF", "vis_svm_confusion_matrix.png")

    y_test_encoded = [LABEL_MAP[y] for y in y_test]
    y_test_bin = label_binarize(y_test_encoded, classes=[0, 1, 2])
    # SVM classes order might not match LABEL_MAP strictly. model.classes_ shows mapping
    class_indices = [list(model.classes_).index(d) for d in DOSHAS]
    y_prob_ordered = y_prob[:, class_indices]

    plot_roc_curves(y_test_bin, y_prob_ordered, "SVM TF-IDF", "vis_svm_roc_curve.png")
    plot_pr_curves(y_test_bin, y_prob_ordered, "SVM TF-IDF", "vis_svm_pr_curve.png")

    # 3. Error Analysis
    run_error_analysis(X_test, y_test, y_pred, "SVM", "vis_svm_error_distribution.png")

    # 3. Feature Importance (Top Words)
    plt.figure(figsize=(15, 5))
    feature_names = np.array(vectorizer.get_feature_names_out())
    for i, dosha in enumerate(model.classes_):
        coef = model.coef_[i].toarray().flatten()
        top_indices = coef.argsort()[-15:][::-1]
        top_features = feature_names[top_indices]
        top_weights = coef[top_indices]
        
        plt.subplot(1, 3, i+1)
        sns.barplot(x=top_weights, y=top_features, color=COLORS.get(dosha, 'blue'))
        plt.title(f'Top 15 Predictors: {dosha.capitalize()}')
        plt.xlabel('Weight')
    
    plt.tight_layout()
    plt.savefig("vis_svm_feature_importance.png", dpi=300)
    plt.close()

    # 4. Learning Curve
    print("Generating SVM learning curve...")
    train_sizes, train_scores, test_scores = learning_curve(
        SVC(kernel='linear', C=1.0, class_weight='balanced'), X_train_vec, y_train, 
        cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10))

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training score")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="r")
    plt.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-validation score")
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="g")
    
    plt.title("SVM Learning Curve", fontsize=14)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("vis_svm_learning_curve.png", dpi=300)
    plt.close()

    return {
        "accuracy": acc,
        "precision": macro_metrics[0],
        "recall": macro_metrics[1],
        "f1": macro_metrics[2],
        "per_class_f1": metrics[2],
        "probs": y_prob_ordered,
        "bin": y_test_bin
    }

def run_bert_inference_and_visualize(X_test, y_test):
    print("\n--- Running BERT Visualizations (Inference Only) ---")
    
    checkpoint_dir = "./results/checkpoint-432"
    try:
        # Tokenizer wasn't saved in checkpoint, load base
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        model = BertForSequenceClassification.from_pretrained(checkpoint_dir, output_hidden_states=True)
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")
        return None

    model.eval()
    if torch.cuda.is_available():
        model.to('cuda')

    # Tokenize
    encoded = tokenizer(X_test, padding=True, truncation=True, max_length=128, return_tensors='pt')
    if torch.cuda.is_available():
         encoded = {k: v.to('cuda') for k, v in encoded.items()}

    # Run inference in batches
    batch_size = 32
    all_logits = []
    all_hidden_states = []
    
    print("Running inference batches...")
    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            batch_inputs = {k: v[i:i+batch_size] for k, v in encoded.items()}
            outputs = model(**batch_inputs)
            all_logits.append(outputs.logits.cpu())
            # Get [CLS] token embedding from last hidden state
            cls_embeddings = outputs.hidden_states[-1][:, 0, :].cpu()
            all_hidden_states.append(cls_embeddings)

    logits = torch.cat(all_logits, dim=0)
    hidden_states = torch.cat(all_hidden_states, dim=0).numpy()
    
    probs = torch.nn.functional.softmax(logits, dim=-1).numpy()
    preds = np.argmax(probs, axis=1)
    
    y_test_encoded = [LABEL_MAP[y] for y in y_test]
    
    metrics = precision_recall_fscore_support(y_test_encoded, preds, average=None)
    macro_metrics = precision_recall_fscore_support(y_test_encoded, preds, average='macro')
    acc = np.mean(preds == y_test_encoded)

    # 1. Confusion Matrix
    pred_labels = [REVERSE_MAP[p] for p in preds]
    plot_confusion_matrix(y_test, pred_labels, "Fine-Tuned BERT", "vis_bert_confusion_matrix.png")

    # 2. ROC & PR Curves
    y_test_bin = label_binarize(y_test_encoded, classes=[0, 1, 2])
    plot_roc_curves(y_test_bin, probs, "Fine-Tuned BERT", "vis_bert_roc_curve.png")
    plot_pr_curves(y_test_bin, probs, "Fine-Tuned BERT", "vis_bert_pr_curve.png")

    # 3. Error Analysis
    run_error_analysis(X_test, y_test, pred_labels, "BERT", "vis_bert_error_distribution.png")

    # 3. t-SNE Embeddings
    print("Computing t-SNE embeddings for BERT...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    hidden_2d = tsne.fit_transform(hidden_states)
    
    plt.figure(figsize=(10, 8))
    for i, dosha in enumerate(DOSHAS):
        mask = np.array(y_test_encoded) == i
        plt.scatter(hidden_2d[mask, 0], hidden_2d[mask, 1], 
                    c=COLORS[dosha], label=dosha.capitalize(), alpha=0.7, s=50)
        
    plt.title("BERT [CLS] Token Embeddings (t-SNE)", fontsize=16)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend(title="True Dosha", title_fontsize='13', fontsize='12')
    plt.tight_layout()
    plt.savefig("vis_bert_tsne_embeddings.png", dpi=300)
    plt.close()

    return {
        "accuracy": acc,
        "precision": macro_metrics[0],
        "recall": macro_metrics[1],
        "f1": macro_metrics[2],
        "per_class_f1": metrics[2],
        "probs": probs,
        "bin": y_test_bin
    }

def plot_comparisons(svm_metrics, bert_metrics):
    print("\n--- Generating Comparative Visualizations ---")
    
    if not bert_metrics:
        print("BERT metrics unavailable. Skipping comparison.")
        return

    # 1. Macro-Average ROC Comparison
    plt.figure(figsize=(10, 8))
    
    # Compute macro ROC for SVM
    fpr_svm, tpr_svm, _ = roc_curve(svm_metrics["bin"].ravel(), svm_metrics["probs"].ravel())
    roc_auc_svm = auc(fpr_svm, tpr_svm)
    plt.plot(fpr_svm, tpr_svm, label=f'SVM (Macro AUC = {roc_auc_svm:0.2f})', lw=3, color='#1f77b4', linestyle='--')
    
    # Compute macro ROC for BERT
    fpr_bert, tpr_bert, _ = roc_curve(bert_metrics["bin"].ravel(), bert_metrics["probs"].ravel())
    roc_auc_bert = auc(fpr_bert, tpr_bert)
    plt.plot(fpr_bert, tpr_bert, label=f'BERT (Macro AUC = {roc_auc_bert:0.2f})', lw=3, color='#2ca02c')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Comparative Macro-Average ROC Curves', fontsize=14)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("vis_comp_roc_curve.png", dpi=300)
    plt.close()

    # 2. Overall Performance (Grouped Bar Chart instead of Radar for cleaner reading)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    svm_vals = [svm_metrics["accuracy"], svm_metrics["precision"], svm_metrics["recall"], svm_metrics["f1"]]
    bert_vals = [bert_metrics["accuracy"], bert_metrics["precision"], bert_metrics["recall"], bert_metrics["f1"]]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, svm_vals, width, label='SVM', color='#1f77b4')
    rects2 = ax.bar(x + width/2, bert_vals, width, label='BERT', color='#2ca02c')
    
    ax.set_ylabel('Scores', fontsize=12)
    ax.set_title('Overall Performance Comparison (SVM vs BERT)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.legend(fontsize=12)
    ax.set_ylim(0.7, 1.05)
    
    # Add values on top of bars
    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')
            
    fig.tight_layout()
    plt.savefig("vis_comp_metrics_bar.png", dpi=300)
    plt.close()

    # 3. Per-Dosha F1 Comparison
    x2 = np.arange(3)
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    rects_s = ax2.bar(x2 - width/2, svm_metrics["per_class_f1"], width, label='SVM', color='#1f77b4')
    rects_b = ax2.bar(x2 + width/2, bert_metrics["per_class_f1"], width, label='BERT', color='#2ca02c')

    ax2.set_ylabel('F1-Score', fontsize=12)
    ax2.set_title('Per-Dosha F1-Score Comparison', fontsize=14)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([d.capitalize() for d in DOSHAS], fontsize=12)
    ax2.legend(fontsize=12)
    ax2.set_ylim(0.7, 1.05)

    for rects in [rects_s, rects_b]:
        for rect in rects:
            height = rect.get_height()
            ax2.annotate(f'{height:.3f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    fig2.tight_layout()
    plt.savefig("vis_comp_class_f1.png", dpi=300)
    plt.close()

    # 4. Comparative Precision-Recall Curves (Side-by-Side)
    fig3, axes = plt.subplots(1, 2, figsize=(16, 6))
    colors_list = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for ax, (model_name, y_bin, y_scores) in zip(
        axes,
        [("SVM", svm_metrics["bin"], svm_metrics["probs"]),
         ("BERT", bert_metrics["bin"], bert_metrics["probs"])]
    ):
        for i, (dosha, color) in enumerate(zip(DOSHAS, colors_list)):
            precision, recall, _ = precision_recall_curve(y_bin[:, i], y_scores[:, i])
            ap = average_precision_score(y_bin[:, i], y_scores[:, i])
            ax.plot(recall, precision, color=color, lw=2,
                    label=f'{dosha.capitalize()} (AP={ap:.2f})')
        ax.axhline(y=1/3, color='gray', linestyle='--', lw=1.5, label='Baseline')
        ax.set_title(f'Precision-Recall: {model_name}', fontsize=13)
        ax.set_xlabel('Recall', fontsize=11)
        ax.set_ylabel('Precision', fontsize=11)
        ax.legend(loc='lower left', fontsize=10)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.grid(True, alpha=0.3)

    fig3.suptitle('Comparative Precision-Recall Curves (SVM vs BERT)', fontsize=14, fontweight='bold')
    fig3.tight_layout()
    plt.savefig("vis_comp_pr_curves.png", dpi=300)
    plt.close()

    print("All visualizations saved successfully!")

if __name__ == "__main__":
    # Same data split logic as stage4/5 runs
    X_train, X_test, y_train, y_test = prepare_data(samples_per_class=300)
    
    # 1. Run SVM
    svm_metrics = run_svm_and_visualize(X_train, X_test, y_train, y_test)
    
    # 2. Run BERT
    bert_metrics = run_bert_inference_and_visualize(X_test, y_test)
    
    # 3. Comparisons
    plot_comparisons(svm_metrics, bert_metrics)
