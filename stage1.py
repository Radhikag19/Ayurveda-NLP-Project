# ==========================================
# STEP 1: PDF → SECTION-AWARE EXTRACTION
# ==========================================
# Improved: Extracts from RELEVANT sections of the Charaka Samhita
# instead of blindly filtering by keyword presence.

import pdfplumber
import re
import spacy
import json

# Load spaCy model for sentence segmentation
nlp = spacy.load("en_core_web_sm")

# ============================================================
# SECTION DEFINITIONS - Relevant parts of Charaka Samhita
# ============================================================
# Based on PDF structure analysis of charaka.pdf

# Page ranges for sections rich in dosha-symptom-disease content
RELEVANT_SECTIONS = {
    "dosha_properties": {
        "pages": (35, 48),
        "description": "Dosha definitions, qualities, attributes, constitution types"
    },
    "vata_details": {
        "pages": (41, 44),
        "description": "Vata vitiation, etiology, how Vata gets vitiated, qualities"
    },
    "pitta_details": {
        "pages": (45, 47),
        "description": "Pitta characteristics, vitiation signs"
    },
    "kapha_details": {
        "pages": (47, 49),
        "description": "Kapha characteristics, vitiation signs"
    },
    "disease_agents": {
        "pages": (36, 40),
        "description": "Doshas as agents of disease, doshic combinations"
    },
    "disease_knowledge": {
        "pages": (137, 145),
        "description": "Means of acquiring knowledge of disease, signs, symptoms"
    },
    "disease_classification": {
        "pages": (134, 156),
        "description": "Disease types, enumeration, categories, prognosis"
    },
    "disease_enumeration": {
        "pages": (150, 155),
        "description": "Lists of V/P/K type diseases, specific conditions"
    },
    "treatment_symptoms": {
        "pages": (358, 373),
        "description": "Symptoms of complications, treatment side effects"
    },
    "sub_dosha_functions": {
        "pages": (39, 42),
        "description": "Sub-types of doshas, their seats and functions"
    },
}

# ============================================================
# DOSHA VOCABULARY - Extended with synonyms & abbreviations
# ============================================================

DOSHA_PATTERNS = {
    "vata": [
        "vata", "vayu", "vatala", "vatika", "vattala", 
        "vatavyadhi", "vatarakta",
    ],
    "pitta": [
        "pitta", "pittala", "pittika", "paittika",
        "raktapitta",
    ],
    "kapha": [
        "kapha", "slesman", "slesmala", "kaphaja",
    ]
}

# Single-letter abbreviations used throughout the text
DOSHA_ABBREVIATIONS = {
    " v ": "vata", " v.": "vata", " v,": "vata",
    " p ": "pitta", " p.": "pitta", " p,": "pitta", 
    " k ": "kapha", " k.": "kapha", " k,": "kapha",
}

# ============================================================
# SECTION HEADER DETECTION - Find section boundaries dynamically
# ============================================================

SECTION_KEYWORDS = [
    # Dosha-related headers
    "doshas", "dosha", "vata", "pitta", "kapha", "body humors",
    "qualities of vata", "qualities of pitta", "qualities of kapha",
    "vitiation", "vitiated", "aggravat",
    # Disease-related headers  
    "disease", "disorder", "syndrome", "symptoms", "signs",
    "etiology", "pathogen", "nidana", "diagnosis",
    "enumeration of diseases", "classification",
    # Symptom-related headers
    "fever", "pain", "burning", "diarrhea", "cough",
    "inflammation", "hemorrhage",
]

# Headers that indicate NON-relevant sections (skip these)
SKIP_KEYWORDS = [
    "pharmaceutical preparation", "synonyms of", "formulation",
    "recipe", "cook all", "powder of", "decoction of",
    "anthropometry", "measurement", "enema formula",
    "linctus", "paste of", "bolus of",
]

# ============================================================
# AYURVEDIC ABBREVIATION PROTECTION
# ============================================================
# These appear as "Su.", "Vi.", "Si." etc. and cause false sentence splits

AYURVEDIC_ABBREVIATIONS = [
    "su", "vi", "si", "ci", "ka", "sa", "ni", "ch",
    "gm", "etc", "vs", "i.e", "e.g", "pp",
]


# ---------- 1. Extract Text from Relevant Sections ----------
def extract_sections_from_pdf(pdf_path):
    """Extract text only from sections relevant to dosha/symptom/disease content."""
    
    section_texts = {}
    
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"PDF has {total_pages} pages total")
        
        for section_name, section_info in RELEVANT_SECTIONS.items():
            start_page, end_page = section_info["pages"]
            
            # Clamp to actual page count
            start_page = max(1, start_page)
            end_page = min(end_page, total_pages)
            
            section_text = ""
            for page_num in range(start_page - 1, end_page):
                page = pdf.pages[page_num]
                
                # Use layout-aware extraction for better column handling
                page_text = page.extract_text()
                if page_text:
                    # Remove page numbers (standalone numbers at start of page)
                    page_text = re.sub(r'^\d+\s*\n', '', page_text)
                    section_text += page_text + "\n"
            
            if section_text.strip():
                section_texts[section_name] = {
                    "text": section_text,
                    "description": section_info["description"],
                    "pages": section_info["pages"]
                }
                print(f"  [OK] {section_name}: pages {start_page}-{end_page} ({len(section_text)} chars)")
    
    return section_texts


# ---------- 2. Also scan FULL PDF for relevant paragraphs ----------
def extract_relevant_paragraphs(pdf_path, section_texts):
    """
    Scan pages NOT in predefined sections for paragraphs that 
    mention doshas + symptoms/diseases. This catches content
    scattered throughout the book.
    """
    
    # Collect pages already covered
    covered_pages = set()
    for info in RELEVANT_SECTIONS.values():
        for p in range(info["pages"][0], info["pages"][1] + 1):
            covered_pages.add(p)
    
    extra_paragraphs = []
    
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            if page_num in covered_pages:
                continue
            
            text = page.extract_text()
            if not text:
                continue
            
            # Split into paragraphs
            paragraphs = text.split("\n\n")
            
            for para in paragraphs:
                para_lower = para.lower().strip()
                
                # Skip if it looks like a recipe/formulation section
                if any(skip in para_lower for skip in SKIP_KEYWORDS):
                    continue
                
                # Keep if it mentions dosha + has disease/symptom context
                has_dosha = any(
                    term in para_lower 
                    for dosha_terms in DOSHA_PATTERNS.values() 
                    for term in dosha_terms
                )
                
                has_medical_context = any(
                    word in para_lower 
                    for word in [
                        "symptom", "disease", "disorder", "cause", "pain",
                        "fever", "burning", "diarrhea", "vitiat", "aggravat",
                        "inflammation", "cough", "vomiting", "nausea",
                        "stiffness", "tremor", "weakness", "fatigue",
                        "heaviness", "dryness", "constipation", "anxiety",
                        "swelling", "edema", "bleeding", "thirst",
                        "insomnia", "headache", "colic",
                    ]
                )
                
                if has_dosha and has_medical_context and len(para.split()) > 8:
                    extra_paragraphs.append(para.strip())
    
    print(f"  [OK] Extra relevant paragraphs from remaining pages: {len(extra_paragraphs)}")
    return extra_paragraphs


# ---------- 3. Clean Text (Improved) ----------
def clean_text(text):
    """
    Clean text while preserving meaningful content.
    Does NOT remove numbers or lowercase everything initially.
    """
    
    # Remove reference markers like Su20#6, Vi8#98, etc.
    text = re.sub(r'[A-Z][a-z]*\d+#\d+[-\d]*', '', text)
    text = re.sub(r'-[A-Z][a-z]*\d+#\d+', '', text)
    
    # Remove standalone page numbers
    text = re.sub(r'\n\s*\d{1,3}\s*\n', '\n', text)
    
    # Remove content in square brackets (editor notes) — keep content
    # text = re.sub(r'\[.*?\]', '', text)  # Optional: uncomment to remove
    
    # Normalize whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Fix common OCR/encoding issues
    text = text.replace('�', "'")
    text = text.replace('�', '"')
    text = text.replace('�', '"')
    
    return text.strip()


# ---------- 4. Domain-Aware Sentence Segmentation ----------
def segment_sentences(text):
    """
    Split text into sentences using spaCy + Ayurvedic abbreviation protection.
    Much better than naive regex split on '.'
    """
    
    # Step 1: Protect known abbreviations from causing false splits
    protected_text = text
    for abbr in AYURVEDIC_ABBREVIATIONS:
        # Protect abbreviations like "Su." "Vi." etc.
        pattern = rf'\b{abbr}\.'
        replacement = f'{abbr}__DOT__'
        protected_text = re.sub(pattern, replacement, protected_text, flags=re.IGNORECASE)
    
    # Step 2: Use spaCy for sentence segmentation
    # Process in chunks to handle large text
    max_length = 100000
    all_sentences = []
    
    for i in range(0, len(protected_text), max_length):
        chunk = protected_text[i:i + max_length]
        doc = nlp(chunk)
        for sent in doc.sents:
            sentence = sent.text.replace('__DOT__', '.').strip()
            if sentence:
                all_sentences.append(sentence)
    
    # Step 3: Merge very short fragments with previous sentence
    merged = []
    for s in all_sentences:
        if len(s.split()) < 4 and merged:
            merged[-1] += " " + s
        else:
            merged.append(s)
    
    return merged


# ---------- 5. Classify and Filter Sentences ----------
def classify_sentence(sentence):
    """
    Classify a sentence as relevant (symptom/disease/dosha-property)
    vs. irrelevant (recipe/formulation/general).
    Returns: (is_relevant, category, detected_doshas)
    """
    
    s_lower = sentence.lower().strip()
    
    # --- Detect doshas (including abbreviations and synonyms) ---
    detected_doshas = set()
    
    for dosha, patterns in DOSHA_PATTERNS.items():
        for pattern in patterns:
            if pattern in s_lower:
                detected_doshas.add(dosha)
    
    # Check single-letter abbreviations with word boundaries
    for abbr, dosha in DOSHA_ABBREVIATIONS.items():
        if abbr in f" {s_lower} ":
            detected_doshas.add(dosha)
    
    # --- Skip criteria ---
    # Too short or too long
    word_count = len(s_lower.split())
    if word_count < 5 or word_count > 60:
        return False, "rejected_length", detected_doshas
    
    # Noise/boilerplate
    noise_patterns = [
        "copyright", "preface", "table of contents", "published",
        "acknowledgement", "editor", "volume", "page ",
        "make this chart", "move these", "look up",
        "see chapter", "see this for recipe",
    ]
    if any(n in s_lower for n in noise_patterns):
        return False, "rejected_noise", detected_doshas
    
    # No dosha mentioned at all
    if not detected_doshas:
        return False, "no_dosha", detected_doshas
    
    # --- Categorize the sentence ---
    
    # SYMPTOM sentences: describe symptoms/signs of dosha imbalance
    symptom_indicators = [
        "pain", "burning", "fever", "fatigue", "heaviness", "dryness",
        "constipation", "anxiety", "inflammation", "swelling", "stiffness",
        "tremor", "weakness", "nausea", "vomiting", "diarrhea", "cough",
        "thirst", "insomnia", "headache", "bleeding", "edema", "coldness",
        "rigidity", "numbness", "itching", "anorexia", "emaciation",
        "bloating", "flatulence", "breathlessness", "dispnea", "hiccup",
        "pimples", "wrinkle", "greying", "alopecia", "mucus", "phlegm",
        "poor digestion", "indigestion", "exhaustion", "restlessness",
        "cramp", "colic", "roughness", "hot", "cold", "acidity",
        "gastritis", "pyrexia", "lethargy", "sluggish",
        "horripilation", "giddiness", "fainting",
    ]
    
    # PROPERTY sentences: describe dosha qualities/nature
    property_indicators = [
        "qualities of", "is rough", "is light", "is hot", "is cold",
        "is heavy", "is sharp", "is unctuous", "is mobile", "is swift",
        "attribute", "property", "characteristic", "nature of",
        "constitution", "prakrti", "because of this quality",
    ]
    
    # DISEASE sentences: classify diseases by dosha
    disease_indicators = [
        "disorder", "disease", "syndrome", "affliction",
        "vitiat", "aggravat", "imbalance", "abnormal",
        "pathogen", "etiology", "cause", "leads to", "results in",
        "produces", "manifests", "innumerable",
    ]
    
    # TREATMENT sentences (lower priority - keep some, skip pure formulations)
    treatment_only = [
        "should be given", "should be used", "paste of",
        "prepared with", "cook all", "decoction of",
        "enema should", "powder of", "mix all",
        "formula", "recipe",
    ]
    
    has_symptom = any(s in s_lower for s in symptom_indicators)
    has_property = any(s in s_lower for s in property_indicators)
    has_disease = any(s in s_lower for s in disease_indicators)
    has_treatment_only = any(s in s_lower for s in treatment_only)
    
    # Determine category
    if has_symptom:
        return True, "symptom", detected_doshas
    elif has_property:
        return True, "property", detected_doshas
    elif has_disease:
        return True, "disease", detected_doshas
    elif has_treatment_only and not (has_symptom or has_disease):
        # Pure treatment/recipe — skip for classification training
        return False, "treatment_only", detected_doshas
    elif detected_doshas:
        # Has dosha but no clear category — keep with lower confidence
        return True, "general_dosha", detected_doshas
    
    return False, "rejected", detected_doshas


# ---------- 6. Process Full Pipeline ----------
def process_pipeline(pdf_path):
    """
    Full section-aware extraction pipeline.
    """
    
    # Step 1: Extract from known relevant sections
    print("\n[1/5] Extracting text from relevant sections...")
    section_texts = extract_sections_from_pdf(pdf_path)
    
    # Step 2: Also find paragraphs from other pages
    print("\n[2/5] Scanning remaining pages for relevant paragraphs...")
    extra_paragraphs = extract_relevant_paragraphs(pdf_path, section_texts)
    
    # Step 3: Combine and clean all text
    print("\n[3/5] Cleaning text...")
    all_text = ""
    for section_name, section_info in section_texts.items():
        all_text += section_info["text"] + "\n\n"
    
    # Add extra paragraphs
    all_text += "\n\n".join(extra_paragraphs)
    
    cleaned_text = clean_text(all_text)
    print(f"  Total cleaned text: {len(cleaned_text)} characters")
    
    # Step 4: Segment into sentences
    print("\n[4/5] Segmenting into sentences (domain-aware)...")
    all_sentences = segment_sentences(cleaned_text)
    print(f"  Total raw sentences: {len(all_sentences)}")
    
    # Step 5: Classify and filter sentences
    print("\n[5/5] Classifying and filtering sentences...")
    
    results = {
        "symptom": [],
        "property": [],
        "disease": [],
        "general_dosha": [],
    }
    
    rejected_counts = {}
    
    for sentence in all_sentences:
        is_relevant, category, doshas = classify_sentence(sentence)
        
        if is_relevant:
            results[category].append({
                "sentence": sentence.lower().strip(),
                "doshas": list(doshas),
                "category": category,
            })
        else:
            rejected_counts[category] = rejected_counts.get(category, 0) + 1
    
    return results, rejected_counts


# ---------- 7. Save Output ----------
def save_results(results, file_name="sentences.txt"):
    """Save filtered sentences (flat list for backward compatibility)."""
    
    all_sentences = []
    for category, items in results.items():
        for item in items:
            all_sentences.append(item["sentence"])
    
    # Remove duplicates while preserving order
    seen = set()
    unique_sentences = []
    for s in all_sentences:
        if s not in seen:
            seen.add(s)
            unique_sentences.append(s)
    
    with open(file_name, "w", encoding="utf-8") as f:
        for s in unique_sentences:
            f.write(s + "\n")
    
    return unique_sentences


def save_structured_sentences(results, file_name="sentences_structured.json"):
    """Save sentences with metadata (category, doshas) for better downstream use."""
    
    all_items = []
    seen = set()
    
    for category, items in results.items():
        for item in items:
            if item["sentence"] not in seen:
                seen.add(item["sentence"])
                all_items.append(item)
    
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(all_items, f, indent=2, ensure_ascii=False)
    
    return all_items


# ---------- MAIN ----------
if __name__ == "__main__":
    
    pdf_path = "Charaka.pdf"
    
    print("=" * 60)
    print("STAGE 1: Section-Aware PDF Extraction")
    print("=" * 60)
    
    results, rejected_counts = process_pipeline(pdf_path)
    
    # --- Print summary ---
    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)
    
    total = 0
    for category, items in results.items():
        count = len(items)
        total += count
        print(f"  {category:20s}: {count:4d} sentences")
    
    print(f"  {'TOTAL':20s}: {total:4d} sentences")
    
    print(f"\nRejected:")
    for reason, count in sorted(rejected_counts.items(), key=lambda x: -x[1]):
        print(f"  {reason:20s}: {count:4d}")
    
    # --- Save outputs ---
    unique_sentences = save_results(results, "sentences.txt")
    structured_items = save_structured_sentences(results, "sentences_structured.json")
    
    print(f"\nUnique sentences saved: {len(unique_sentences)}")
    print(f"Structured output saved to: sentences_structured.json")
    
    # --- Preview ---
    print("\n" + "=" * 60)
    print("SAMPLE SENTENCES BY CATEGORY")
    print("=" * 60)
    
    for category, items in results.items():
        if items:
            print(f"\n--- {category.upper()} ---")
            for item in items[:3]:
                doshas = ", ".join(item["doshas"])
                print(f"  [{doshas}] {item['sentence'][:100]}")