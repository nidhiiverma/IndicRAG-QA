import json
import re
import time
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from retrievers import IndicHybridRetriever
from rag_pipeline import IndicRAGSystem


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_text(pred) == normalize_text(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = re.findall(r"\w+", pred.lower())
    gold_tokens = re.findall(r"\w+", gold.lower())
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def run_evaluation():
    with open("data/corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open("data/qa_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    retriever = IndicHybridRetriever(corpus)
    rag = IndicRAGSystem(retriever)

    # 1. RETRIEVAL EVALUATION (Recall@K, Precision@K, Hit Rate@K, MRR) on ALL answerable queries
    retrieval_rows = []
    lang_retrieval_rows = []
    top_k = 3

    for mode in ["lexical", "dense", "hybrid"]:
        hits_at_1, hits_at_3, prec_at_3, mrr_scores = [], [], [], []
        for item in dataset:
            if not item["is_answerable"]:
                continue
            results = retriever.retrieve(item["query"], mode=mode, top_k=top_k)
            ranked_ids = [r["passage_id"] for r in results]
            gold_id = item["gold_passage_id"]

            hit1 = 1.0 if ranked_ids[0] == gold_id else 0.0
            hit3 = 1.0 if gold_id in ranked_ids else 0.0
            p_at_k = hit3 / top_k
            mrr = (1.0 / (ranked_ids.index(gold_id) + 1)) if gold_id in ranked_ids else 0.0

            hits_at_1.append(hit1)
            hits_at_3.append(hit3)
            prec_at_3.append(p_at_k)
            mrr_scores.append(mrr)

            if mode == "hybrid":
                lang_retrieval_rows.append({
                    "query_type": item["query_type"],
                    "Hit@1": hit1,
                    "Recall@3": hit3,
                    "Precision@3": p_at_k,
                    "MRR": mrr,
                })

        retrieval_rows.append({
            "Mode": mode.upper(),
            "Hit@1": round(np.mean(hits_at_1), 4),
            "Recall@3 (HitRate@3)": round(np.mean(hits_at_3), 4),
            "Precision@3": round(np.mean(prec_at_3), 4),
            "MRR": round(np.mean(mrr_scores), 4),
        })

    df_retrieval = pd.DataFrame(retrieval_rows)
    print("\n=== RETRIEVAL COMPARISON (LEXICAL vs DENSE vs HYBRID) ===")
    print(df_retrieval.to_string(index=False))
    df_retrieval.to_csv("results_retrieval.csv", index=False)

    df_lang_ret = pd.DataFrame(lang_retrieval_rows).groupby("query_type").mean().round(4)
    print("\n=== HYBRID RETRIEVAL BY QUERY LANGUAGE ===")
    print(df_lang_ret)
    df_lang_ret.to_csv("results_retrieval_by_language.csv")

    # 2. STRATIFIED END-TO-END RAG vs DIRECT LLM & ANSWERABILITY EVALUATION
    eval_subset = []
    for qtype in ["english", "indic", "cross_lingual", "code_mixed"]:
        matches = [d for d in dataset if d["is_answerable"] and d["query_type"] == qtype][:15]
        eval_subset.extend(matches)
    unans_items = [d for d in dataset if not d["is_answerable"]][:20]
    eval_subset.extend(unans_items)

    detailed_logs = []
    y_true_ans, y_pred_ans = [], []

    print(f"\nRunning End-to-End RAG & Direct LLM evaluation on {len(eval_subset)} stratified queries...")
    for idx, item in enumerate(eval_subset, start=1):
        try:
            out = rag.answer_with_rag(item["query"], mode="hybrid", top_k=top_k)
            direct_ans = rag.answer_direct_llm(item["query"])

            pred_is_ans = out["answerability"] == "ANSWERABLE"
            y_true_ans.append(int(item["is_answerable"]))
            y_pred_ans.append(int(pred_is_ans))

            em_rag = exact_match(out["answer"], item["gold_answer"])
            f1_rag = token_f1(out["answer"], item["gold_answer"])
            f1_direct = token_f1(direct_ans, item["gold_answer"])

            embs = retriever.encoder.encode(
                [out["answer"], direct_ans, item["gold_answer"]], normalize_embeddings=True
            )
            sem_sim_rag = float(np.dot(embs[0], embs[2]))
            sem_sim_direct = float(np.dot(embs[1], embs[2]))

            detailed_logs.append({
                "id": item["id"],
                "query": item["query"],
                "query_type": item["query_type"],
                "gold_answerable": item["is_answerable"],
                "pred_answerable": pred_is_ans,
                "gold_passage": item["gold_passage_id"],
                "pred_passage": out["cited_passage_id"],
                "rag_exact_match": round(em_rag, 4),
                "rag_token_f1": round(f1_rag, 4),
                "rag_semantic_sim": round(sem_sim_rag, 4),
                "direct_token_f1": round(f1_direct, 4),
                "direct_semantic_sim": round(sem_sim_direct, 4),
                "rag_answer": out["answer"],
                "direct_llm_answer": direct_ans,
            })
            pd.DataFrame(detailed_logs).to_csv("results_detailed_qa.csv", index=False)

            if idx % 10 == 0:
                print(f"Evaluated {idx}/{len(eval_subset)} queries...")
            time.sleep(1.5)
        except Exception as e:
            print(f"Skipping {item['id']}: {e}")
            time.sleep(3.0)

    df_logs = pd.DataFrame(detailed_logs)

    acc = accuracy_score(y_true_ans, y_pred_ans)
    prec, rec, f1_ans, _ = precision_recall_fscore_support(y_true_ans, y_pred_ans, average="binary", zero_division=0)
    cm = confusion_matrix(y_true_ans, y_pred_ans)
    print("\n=== ANSWERABILITY DETECTION ===")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1_ans:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:\n", cm)

    print("\n=== DIRECT LLM vs EVIDENCE-GROUNDED RAG ===")
    print(df_logs[["rag_exact_match", "rag_token_f1", "rag_semantic_sim", "direct_token_f1", "direct_semantic_sim"]].mean().round(4))

    print("\n=== QA PERFORMANCE BY QUERY LANGUAGE ===")
    lang_summary = df_logs.groupby("query_type")[["rag_exact_match", "rag_token_f1", "rag_semantic_sim"]].mean().round(4)
    print(lang_summary)
    lang_summary.to_csv("results_qa_by_language.csv")


if __name__ == "__main__":
    run_evaluation()