# ==========================================
# STEP 3: BUILD KNOWLEDGE GRAPH (IMPROVED)
# ==========================================
# Now reads from structured_data.json for richer data.
# Handles the new multi-symptom, multi-dosha format.

import ast
import json
import networkx as nx
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

# ---------- Load Structured Data ----------
def load_data_json(file_path):
    """Load from JSON format (new)."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data_txt(file_path):
    """Load from text format (backward compatibility)."""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(ast.literal_eval(line.strip()))
    return data


# ---------- Create Triples ----------
def create_triples(data):
    triples = []
    
    for item in data:
        dosha = item["dosha"]
        relation = item["relation"]
        symptoms = item["symptoms"]
        
        for symptom in symptoms:
            triples.append((dosha, relation, symptom))
    
    return triples


# ---------- Clean Triples ----------
def clean_triples(triples):
    
    NORMALIZATION_MAP = {
        "cold": "coldness",
        "hot": "burning",
        "heavy": "heaviness",
        "dry": "dryness",
    }
    
    cleaned = []
    
    for subj, rel, obj in triples:
        # Normalize
        if obj in NORMALIZATION_MAP:
            obj = NORMALIZATION_MAP[obj]
        
        cleaned.append((subj, rel, obj))
    
    # Remove duplicates
    cleaned = list(set(cleaned))
    
    return cleaned


# ---------- Save Triples ----------
def save_triples(triples, file_name="triples.txt"):
    with open(file_name, "w", encoding="utf-8") as f:
        for t in triples:
            f.write(f"{t[0]} | {t[1]} | {t[2]}\n")


# ---------- Build Graph ----------
def build_graph(triples):
    G = nx.DiGraph()
    
    for subj, rel, obj in triples:
        G.add_node(subj, type="dosha")
        G.add_node(obj, type="symptom")
        G.add_edge(subj, obj, label=rel)
    
    return G


# ---------- Visualize Graph ----------
def visualize_graph(G):
    plt.figure(figsize=(16, 12))
    
    # Color nodes by type
    node_colors = []
    node_sizes = []
    for node in G.nodes():
        if G.nodes[node].get('type') == 'dosha':
            node_colors.append('#FF6B6B')  # Red for doshas
            node_sizes.append(3000)
        else:
            node_colors.append('#4ECDC4')  # Teal for symptoms
            node_sizes.append(1500)
    
    pos = nx.spring_layout(G, seed=42, k=2)
    
    # Draw nodes
    nx.draw(G, pos, with_labels=True, node_size=node_sizes, 
            node_color=node_colors, font_size=8, font_weight='bold',
            edge_color='#999999', arrows=True, arrowsize=15)
    
    # Draw edge labels
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6)
    
    plt.title("Ayurvedic Knowledge Graph (Improved)", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig("knowledge_graph.png", dpi=150, bbox_inches='tight')
    print("Graph saved to knowledge_graph.png")
    plt.show()


# ---------- MAIN ----------
if __name__ == "__main__":
    
    print("=" * 60)
    print("STAGE 3: Knowledge Graph (Improved)")
    print("=" * 60)
    
    # Try JSON first
    try:
        print("\nLoading structured data (JSON)...")
        data = load_data_json("structured_data.json")
    except FileNotFoundError:
        print("\nLoading structured data (TXT fallback)...")
        data = load_data_txt("structured_data.txt")
    
    print(f"Total entries: {len(data)}")
    
    print("\nCreating triples...")
    triples = create_triples(data)
    triples = clean_triples(triples)
    
    print(f"Total unique triples: {len(triples)}")
    
    # Per-dosha triples
    dosha_triple_count = {}
    for s, r, o in triples:
        dosha_triple_count[s] = dosha_triple_count.get(s, 0) + 1
    print("\nTriples per dosha:")
    for d, c in sorted(dosha_triple_count.items()):
        print(f"  {d}: {c}")
    
    print("\nSample triples:\n")
    for i in range(min(15, len(triples))):
        print(f"  {triples[i]}")
    
    save_triples(triples)
    
    print(f"\nTriples saved to triples.txt")
    
    print("\nBuilding graph...")
    G = build_graph(triples)
    
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    print("\nVisualizing graph...")
    visualize_graph(G)