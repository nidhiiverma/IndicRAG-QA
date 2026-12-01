# IndicRAG-QA

**Evidence-Grounded Cross-Lingual Question Answering for Indic and Code-Mixed Languages over UGC Regulations**

IndicRAG-QA is a multilingual Retrieval-Augmented Generation (RAG) system designed to answer complex regulatory queries over University Grants Commission (UGC) notifications across English, Indic languages, and code-mixed Hinglish. It combines lexical (BM25) and dense multilingual retrieval with LLM-based citation-grounded generation, abstention detection, and automated evaluation pipelines.

## Repository Structure

```text
IndicRAG-QA/
├── app.py                              # Interactive Streamlit demo & baseline comparison UI
├── requirements.txt                    # Python dependencies
├── data/
│   ├── corpus.json                     # Processed UGC regulatory text chunks & metadata
│   └── qa_dataset.json                 # Synthetic multilingual QA evaluation benchmark
├── raw_pdfs/                           # Source UGC regulatory PDF documents
├── src/
│   ├── build_corpus.py                 # PDF parsing, cleaning, and chunking pipeline
│   ├── generate_qa.py                  # Multilingual synthetic QA benchmark generator
│   ├── retrievers.py                   # Dense, BM25, and Hybrid retrieval implementations
│   ├── rag_pipeline.py                 # End-to-end RAG, citation grounding, & direct LLM baseline
│   └── evaluate.py                     # Automated retrieval & QA evaluation harness
├── results_retrieval.csv               # Overall retrieval benchmark metrics
├── results_retrieval_by_language.csv   # Language-wise retrieval breakdown
├── results_qa_by_language.csv          # Language-wise QA evaluation summary
└── results_detailed_qa.csv             # Per-query predictions, citations, and scores
