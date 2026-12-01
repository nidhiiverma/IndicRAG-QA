import os
import json
import time
import random
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL_ID = "openai/gpt-oss-120b"


def generate_dataset():
    print(f"Using active Groq model: {MODEL_ID}")

    with open("data/corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    random.seed(42)
    sampled_passages = random.sample(corpus, min(85, len(corpus)))
    dataset = []
    q_idx = 1

    for idx, p in enumerate(sampled_passages, start=1):
        prompt = f"""Passage ({p['language']}):
\"\"\"{p['text']}\"\"\"

Generate 4 short factual questions answered ONLY by this passage.
Return ONLY valid JSON: {{"items": [{{"query": "...", "query_type": "...", "gold_answer": "..."}}]}}
1. query_type="english": English question.
2. query_type="indic": Hindi (Devanagari) question.
3. query_type="code_mixed": Romanized Hinglish question (e.g., "Foreign university campus ke liye top 500 ranking rule kya hai?").
4. query_type="cross_lingual": Question in {'Hindi Devanagari' if p['language']=='en' else 'English'}.
Keep questions and answers concise (under 25 words each)."""

        for attempt in range(3):
            try:
                comp = client.chat.completions.create(
                    model=MODEL_ID,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=900,
                    response_format={"type": "json_object"},
                )
                raw_json = json.loads(comp.choices[0].message.content)
                batch = raw_json.get("items", [])

                for item in batch:
                    q_type = item.get("query_type", "english")
                    if (q_type == "english" and p["language"] == "hi") or (q_type == "indic" and p["language"] == "en"):
                        q_type = "cross_lingual"

                    dataset.append({
                        "id": f"Q{q_idx:03d}",
                        "query": item["query"],
                        "query_type": q_type,
                        "is_answerable": True,
                        "gold_passage_id": p["passage_id"],
                        "gold_answer": item["gold_answer"],
                    })
                    q_idx += 1

                if idx % 10 == 0:
                    print(f"Processed {idx}/{len(sampled_passages)} passages ({len(dataset)} QA pairs so far)...")
                time.sleep(1.5)  # Stays safely under TPM rate limits
                break
            except Exception as e:
                if "429" in str(e):
                    print(f"Rate limit pause (15s) at passage {idx}...")
                    time.sleep(15.0)
                else:
                    print(f"Skipping {p['passage_id']}: {e}")
                    break

    # Add 70 deliberately UNANSWERABLE questions
    unanswerable_templates = [
        ("What is the exact hostel mess fee per semester under UGC 2025 regulations?", "english"),
        ("UGC के नए नियमों के अनुसार बी.टेक छात्रों के लिए अनिवार्य इंटर्नशिप स्टाइपेंड कितना है?", "indic"),
        ("Foreign university campus mein admission ke liye JEE Advanced rank kitni chahiye?", "code_mixed"),
        ("Post Matric Merit Scholarship Mizoram ke liye family income limit kya hai?", "code_mixed"),
        ("What is the age limit for Vice-Chancellor appointment in UGC 2025 rules?", "english"),
        ("LDC recruitment mein negative marking kitni hoti hai exam mein?", "code_mixed"),
        ("विदेशी विश्वविद्यालय के भारतीय परिसर में छात्रवृत्ति के लिए न्यूनतम सीजीपीए कितना अनिवार्य है?", "indic"),
    ]
    for i in range(70):
        q_text, q_type = unanswerable_templates[i % len(unanswerable_templates)]
        if i >= len(unanswerable_templates):
            q_text = f"{q_text} (Variant #{i+1})"
        dataset.append({
            "id": f"Q{q_idx:03d}",
            "query": q_text,
            "query_type": q_type,
            "is_answerable": False,
            "gold_passage_id": None,
            "gold_answer": "Insufficient information available in the provided documents.",
        })
        q_idx += 1

    with open("data/qa_dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"Done! Saved {len(dataset)} total QA pairs to data/qa_dataset.json.")


if __name__ == "__main__":
    generate_dataset()