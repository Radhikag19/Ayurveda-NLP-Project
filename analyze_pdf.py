import pdfplumber

# Based on scan, these are the key sections of Charaka Samhita:
# Pages 35-48: The 3 Doshas - properties, qualities, constitution types
# Pages 42-44: Vata vitiation - etiology, how V gets vitiated  
# Pages 45-48: Pitta and Kapha characteristics in vitiation
# Pages 134-156: Disease classification, categories, prognosis
# Pages 150-154: Enumeration of diseases (V/P/K types)
# Pages 137-143: Means of acquiring knowledge of disease (nidana, signs, symptoms)

# Let's extract full text from the most relevant sections
RELEVANT_SECTIONS = {
    "dosha_properties": (35, 48),      # Dosha definitions, qualities, attributes
    "vata_vitiation": (42, 44),        # How Vata gets vitiated
    "disease_classification": (134, 156),  # Disease types, enumeration
    "treatment_complications": (358, 372), # Symptoms of complications
    "diagnosis": (137, 145),           # Signs and symptoms knowledge
}

with pdfplumber.open('Charaka.pdf') as pdf:
    for section_name, (start, end) in RELEVANT_SECTIONS.items():
        print(f"\n{'='*80}")
        print(f"SECTION: {section_name} (pages {start}-{end})")
        print(f"{'='*80}")
        for i in range(start-1, min(end, len(pdf.pages))):
            text = pdf.pages[i].extract_text()
            if text:
                print(f"\n--- PAGE {i+1} ---")
                print(text[:800])
