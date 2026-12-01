import os
import re
import json
from pypdf import PdfReader

RAW_DIR = "raw_pdfs"
OUT_PATH = "data/corpus.json"


def clean_gazette_text(text: str) -> str:
    # Remove recurring Gazette headers/footers and page numbers
    patterns = [
        r"THE GAZETTE OF INDIA\s*:\s*EXTRAORDINARY",
        r"\[PART\s+[IVX]+[-–]SEC\.\s*\d+(\([a-z]+\))?\]",
        r"\[भाग\s+[IVX]+[-–]\s*खण्ड\s*\d+(\([a-z]+\))?\]",
        r"भारत का राजपत्र\s*असाधारण",
        r"Uploaded by Dte\. of Printing.*",
        r"Page \d+ of \d+",
        r"https?://\S+",
    ]
    for pat in patterns:
        text = re.sub(pat, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_lang(text: str) -> str:
    devanagari_chars = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    return "hi" if devanagari_chars > len(text) * 0.25 else "en"


def chunk_text(text: str, max_words: int = 160, overlap: int = 30) -> list[str]:
    words = text.split()
    chunks = []
    step = max_words - overlap
    for i in range(0, len(words), step):
        segment = " ".join(words[i : i + max_words])
        if len(segment.split()) >= 25:  # Skip tiny trailing fragments
            chunks.append(segment)
    return chunks


def build_corpus():
    corpus = []
    doc_short_names = {
        "2584862_ODL": "UGC_ODL_3rd_Amendment_2024",
        "5576784_UG-and-PG": "UGC_UG_PG_Regulations_2025",
        "6079221_4th-Amendment": "UGC_Faculty_Qual_4th_Amendment_2024",
        "Post Matric Merit": "Mizoram_Post_Matric_Scholarship",
        "8668638_UGC": "UGC_Foreign_Equivalence_2025",
        "5939584_UGC": "UGC_LDC_MTS_Recruitment_2025",
        "Setting up": "UGC_Foreign_Campus_India_2023",
    }

    for filename in sorted(os.listdir(RAW_DIR)):
        if not filename.endswith(".pdf"):
            continue
        filepath = os.path.join(RAW_DIR, filename)
        reader = PdfReader(filepath)

        prefix = next((v for k, v in doc_short_names.items() if filename.startswith(k)), filename[:20])
        passage_counter = 1

        for page_num, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_gazette_text(raw)
            if not cleaned:
                continue

            for chunk in chunk_text(cleaned):
                lang = detect_lang(chunk)
                corpus.append({
                    "passage_id": f"{prefix}_{lang.upper()}_{passage_counter:03d}",
                    "doc_id": filename,
                    "page": page_num,
                    "language": lang,
                    "text": chunk,
                })
                passage_counter += 1

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)

    en_count = sum(1 for p in corpus if p["language"] == "en")
    hi_count = sum(1 for p in corpus if p["language"] == "hi")
    print(f"Saved {len(corpus)} passages to {OUT_PATH} (English: {en_count}, Hindi: {hi_count})")


if __name__ == "__main__":
    build_corpus()