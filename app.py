import json
import streamlit as st
from src.retrievers import IndicHybridRetriever
from src.rag_pipeline import IndicRAGSystem

st.set_page_config(page_title="IndicRAG-QA | CSET 346", layout="wide")
st.title("IndicRAG-QA: Evidence-Grounded Cross-Lingual QA")
st.caption("UGC Higher Education & Scholarship Regulations — Cross-Lingual & Code-Mixed RAG")


@st.cache_resource
def load_system():
    with open("data/corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)
    retriever = IndicHybridRetriever(corpus)
    rag = IndicRAGSystem(retriever)
    return rag


rag_system = load_system()

with st.sidebar:
    st.header("Pipeline Controls")
    retrieval_mode = st.selectbox("Retrieval Strategy", ["hybrid", "dense", "lexical"], index=0)
    top_k = st.slider("Top-K Passages", min_value=1, max_value=5, value=3)
    alpha = st.slider("Hybrid Alpha (Lexical Weight)", min_value=0.0, max_value=1.0, value=0.35, step=0.05)
    compare_direct = st.checkbox("Compare with Direct LLM Baseline", value=True)

sample_queries = [
    "Foreign university campus ke liye top 500 global ranking rule kya hai?",
    "Post Matric Merit Scholarship Mizoram ke liye minimum marks kitne chahiye?",
    "एक वर्षीय स्नातकोत्तर (1-year PG) कार्यक्रम के लिए पात्रता मानदंड क्या हैं?",
    "What is the maximum duration within which a student can re-enter after exiting with a UG Diploma?",
    "Hostel mess fee per semester kya hai UGC 2025 regulations mein?",
]

selected_sample = st.selectbox("Try a sample query (or type your own below):", ["Custom..."] + sample_queries)
query = st.text_input("Enter your question (English, Hindi, or Hinglish):", value="" if selected_sample == "Custom..." else selected_sample)

if st.button("Run IndicRAG-QA", type="primary") and query.strip():
    with st.spinner("Retrieving passages & verifying evidence..."):
        result = rag_system.answer_with_rag(query, mode=retrieval_mode, top_k=top_k, alpha=alpha)

    col1, col2, col3 = st.columns(3)
    col1.metric("Detected Query Type", result["detected_query_type"])
    col2.metric("Answerability", result["answerability"])
    col3.metric("Confidence Score", f"{result['confidence_score']:.2f}")

    st.subheader("Evidence-Grounded RAG Answer")
    if result["answerability"] == "ANSWERABLE":
        st.success(result["answer"])
        st.markdown(f"**Cited Passage ID:** `{result['cited_passage_id']}` | **Source Document:** `{result['source_doc']}`")
        st.info(f"**Grounding Explanation:** {result['evidence_explanation']}")
    else:
        st.error(result["answer"])
        st.warning(f"**Abstention Reason:** {result['evidence_explanation']}")

    if compare_direct:
        st.subheader("Direct LLM Baseline (Without Retrieval)")
        direct_out = rag_system.answer_direct_llm(query)
        st.warning(direct_out)

    st.subheader(f"Top-{top_k} Retrieved Evidence Passages ({retrieval_mode.upper()})")
    for p in result["retrieved_passages"]:
        with st.expander(f"Rank #{p['rank']} | {p['passage_id']} (Score: {p['score']:.3f} | Dense: {p['dense_sim']:.3f} | BM25: {p['bm25_score']:.2f})"):
            st.write(f"**Document:** {p['doc_id']} | **Language:** `{p['language']}` | **Page:** {p['page']}")
            st.write(p["text"])