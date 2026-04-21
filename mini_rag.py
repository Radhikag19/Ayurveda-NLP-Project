# ==========================================
# MINI RAG: FILTER RELEVANT SENTENCES
# ==========================================

from sentence_transformers import SentenceTransformer, util

# ---------- Load Model ----------
print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')


# ---------- Load Sentences ----------
def load_sentences(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        sentences = f.read().split("\n")
    
    return [s for s in sentences if len(s) > 5]


# ---------- Save Filtered ----------
def save_sentences(sentences, file_name="filtered_sentences.txt"):
    with open(file_name, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")


# ---------- MAIN ----------
if __name__ == "__main__":
    
    print("Loading sentences...")
    sentences = load_sentences("sentences.txt")
    
    print(f"Total input sentences: {len(sentences)}")
    
    # Convert to embeddings
    print("Encoding sentences...")
    sentence_embeddings = model.encode(sentences, convert_to_tensor=True)
    
    # Query for retrieval
    query = "symptoms caused by vata pitta kapha imbalance disease pain burning dryness"
    
    print("Encoding query...")
    query_embedding = model.encode(query, convert_to_tensor=True)
    
    # Compute similarity
    scores = util.cos_sim(query_embedding, sentence_embeddings)[0]
    
    # Get top results
    top_k = min(100, len(sentences))
    top_results = scores.topk(top_k)
    
    print("\nTop relevant sentences:\n")
    
    filtered_sentences = []
    
    for score, idx in zip(top_results[0], top_results[1]):
        sentence = sentences[idx]
        
        print(f"{score:.3f} → {sentence}")
        
        filtered_sentences.append(sentence)
    
    # Save results
    save_sentences(filtered_sentences)
    
    print("\nSaved to filtered_sentences.txt")