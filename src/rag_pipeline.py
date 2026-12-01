import os
import json
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


class IndicRAGSystem:
    def __init__(self, retriever, sim_threshold: float = 0.32):
        self.retriever = retriever
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.models = [
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
        ]
        self.current_idx = 0
        self.sim_threshold = sim_threshold

    def _chat_with_fallback(self, messages: list[dict], max_tokens: int = 800, json_mode: bool = True) -> str:
        for _ in range(len(self.models) * 2):
            model = self.models[self.current_idx % len(self.models)]
            try:
                kwargs = {
                    "model": model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                comp = self.client.chat.completions.create(**kwargs)
                return comp.choices[0].message.content
            except Exception as e:
                err = str(e)
                if "429" in err or "404" in err:
                    # Switch immediately to the next model bucket
                    self.current_idx += 1
                    time.sleep(1.5)
                else:
                    raise e
        raise RuntimeError("All Groq model buckets temporarily rate-limited.")

    def answer_with_rag(self, query: str, mode: str = "hybrid", top_k: int = 3, alpha: float = 0.35) -> dict:
        retrieved = self.retriever.retrieve(query, mode=mode, top_k=top_k, alpha=alpha)

        # Answerability Gate 1: Retrieval semantic similarity threshold
        max_dense_sim = max(p["dense_sim"] for p in retrieved) if retrieved else 0.0
        if max_dense_sim < self.sim_threshold:
            return {
                "query": query,
                "retrieval_mode": mode,
                "detected_query_type": self._quick_lang_detect(query),
                "answerability": "UNANSWERABLE",
                "answer": "Insufficient information available in the provided documents.",
                "confidence_score": round(max_dense_sim, 3),
                "cited_passage_id": None,
                "source_doc": None,
                "evidence_explanation": f"Max semantic similarity ({max_dense_sim:.2f}) fell below threshold ({self.sim_threshold}).",
                "retrieved_passages": retrieved,
            }

        context_block = "\n\n".join(
            [f"[{p['passage_id']} | Source: {p['doc_id']}]: {p['text']}" for p in retrieved]
        )

        system_prompt = (
            "You are IndicRAG-QA, a strict evidence-grounded cross-lingual QA system.\n"
            "Rules:\n"
            "1. Answer ONLY using facts explicitly stated in the Retrieved Passages.\n"
            "2. Do NOT use outside world knowledge or guess missing numbers/dates.\n"
            "3. If evidence is insufficient, set answerability='UNANSWERABLE', cited_passage_id=null, "
            "and answer='Insufficient information available in the provided documents.'\n"
            "4. Keep 'answer' concise (1-2 sentences) in the user's query language.\n"
            "5. Output ONLY valid JSON:\n"
            '{"detected_query_type":"English"|"Indic"|"Code-Mixed",'
            '"answerability":"ANSWERABLE"|"UNANSWERABLE",'
            '"answer":"...","confidence_score":0.0-1.0,'
            '"cited_passage_id":"PASSAGE_ID"|null,"evidence_explanation":"..."}'
        )

        raw_content = self._chat_with_fallback(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}\n\nRetrieved Passages:\n{context_block}"},
            ],
            max_tokens=900,
            json_mode=True,
        )

        parsed = json.loads(raw_content)
        conf = float(parsed.get("confidence_score", 0.0))

        # Answerability Gate 2: Generation confidence threshold
        if conf < 0.55 or parsed.get("answerability") == "UNANSWERABLE":
            parsed["answerability"] = "UNANSWERABLE"
            parsed["answer"] = "Insufficient information available in the provided documents."
            parsed["cited_passage_id"] = None

        source_doc = next(
            (p["doc_id"] for p in retrieved if p["passage_id"] == parsed.get("cited_passage_id")),
            None,
        )

        return {
            "query": query,
            "retrieval_mode": mode,
            "detected_query_type": parsed.get("detected_query_type", self._quick_lang_detect(query)),
            "answerability": parsed["answerability"],
            "answer": parsed["answer"],
            "confidence_score": conf,
            "cited_passage_id": parsed.get("cited_passage_id"),
            "source_doc": source_doc,
            "evidence_explanation": parsed.get("evidence_explanation", ""),
            "retrieved_passages": retrieved,
        }

    def answer_direct_llm(self, query: str) -> str:
        """Milestone 1 Baseline: Direct LLM without retrieval."""
        raw = self._chat_with_fallback(
            messages=[
                {
                    "role": "system",
                    "content": "Answer concisely in 1-2 sentences. If unsure of specific rules, state so.",
                },
                {"role": "user", "content": query},
            ],
            max_tokens=200,
            json_mode=False,
        )
        return raw.strip()

    @staticmethod
    def _quick_lang_detect(query: str) -> str:
        has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in query)
        has_latin = any("a" <= ch.lower() <= "z" for ch in query)
        if has_devanagari and has_latin:
            return "Code-Mixed"
        if has_devanagari:
            return "Indic"
        hinglish_markers = {"kya", "hai", "kaise", "kitne", "kab", "ke", "liye", "mein", "nahi", "karna", "hoti", "chahiye"}
        tokens = set(query.lower().split())
        if tokens & hinglish_markers:
            return "Code-Mixed"
        return "English"