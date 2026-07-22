import argparse
import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TextClassificationPipeline,
)


def _build_pipeline(
    model_name: str, device: Optional[int] = None, batch_size: int = 16
) -> TextClassificationPipeline:
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    return TextClassificationPipeline(
        model=mdl,
        tokenizer=tok,
        framework="pt",
        device=device,
        truncation=True,
        max_length=512,
        batch_size=batch_size,
        function_to_apply="softmax",
        top_k=None,
    )


def build_finbert(device=None, batch_size=16):
    return _build_pipeline("ProsusAI/finbert", device, batch_size)


def build_modernbert(device=None, batch_size=16, model_name="tabularisai/ModernFinBERT"):
    return _build_pipeline(model_name, device, batch_size)


def normalize_scores(scores: List[Dict[str, Any]]) -> Dict[str, float]:
    probs = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    if isinstance(scores, dict):
        scores = [scores]

    for s in scores:
        raw_label = str(s["label"])
        score = float(s["score"])
        l = raw_label.lower()

        if any(k in l for k in ("pos", "bull", "long", "up")):
            probs["positive"] += score
        elif any(k in l for k in ("neg", "bear", "short", "down")):
            probs["negative"] += score
        elif "neu" in l or "neutral" in l:
            probs["neutral"] += score
        else:
            probs["neutral"] += score

    total = probs["positive"] + probs["negative"] + probs["neutral"]
    if total > 0:
        for k in probs:
            probs[k] /= total

    return probs


def classify_texts(
    pipe: TextClassificationPipeline, texts: List[str], batch_size: int = 16
) -> List[Dict[str, float]]:
    from tqdm import tqdm
    out: List[Dict[str, float]] = []
    with torch.no_grad():
        for start in tqdm(range(0, len(texts), batch_size),
                          desc="  classifying", unit="batch"):
            chunk = texts[start:start + batch_size]
            preds = pipe(chunk)
            for scores in preds:
                out.append(normalize_scores(scores))
    return out


# gpt classifier. llm assisted prompt based off lopez-lira & tang (2024).
LLM_SYSTEM_PROMPT = (
    "You are a financial sentiment classifier. Given a short piece of text "
    "from a retail-investor forum, classify its sentiment toward the mentioned "
    "stock tickers. Reply with ONLY a single JSON object of the form "
    '{"positive": p, "negative": p, "neutral": p} where each p is a '
    "probability in [0,1] and the three probabilities sum to 1."
)

LLM_USER_TEMPLATE = "Text: {text}\n\nRespond with only the JSON object."


def _truncate(text: str, max_chars: int = 2000) -> str:
    return text if len(text) <= max_chars else text[:max_chars]


def _parse_llm_json(s: str) -> Dict[str, float]:
    s = s.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
    except Exception:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(s[start : end + 1])
        else:
            raise
    pos = float(obj.get("positive", 0.0))
    neg = float(obj.get("negative", 0.0))
    neu = float(obj.get("neutral", 0.0))
    total = pos + neg + neu
    if total <= 0:
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
    return {"positive": pos / total, "negative": neg / total, "neutral": neu / total}


def _classify_gpt_one(client, model: str, text: str) -> Dict[str, float]:
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": LLM_USER_TEMPLATE.format(text=_truncate(text))},
        ],
    )
    return _parse_llm_json(resp.choices[0].message.content)


def classify_gpt(
    model: str,
    posts: List[Dict[str, Any]],
    max_retries: int = 5,
) -> List[Dict[str, float]]:
    from openai import OpenAI
    from tqdm import tqdm
    client = OpenAI()

    out: List[Dict[str, float]] = []
    for p in tqdm(posts, desc="  [gpt]", unit="doc"):
        probs = None
        for attempt in range(max_retries):
            try:
                probs = _classify_gpt_one(client, model, p["text"])
                break
            except Exception as e:
                wait = min(60, 2 ** attempt)
                tqdm.write(f"[gpt] err on {p['id']} (try {attempt + 1}/{max_retries}): {e} -- sleeping {wait}s")
                time.sleep(wait)
        if probs is None:
            probs = {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
        out.append(probs)
    return out


EXTRA_BLACKLIST = {"ATH", "IPO", "LMAO", "OP", "TACO", "VIX", "LNG", "USD", "IRAN", "PE", "RIP", "COVID", "FUCK", "WTI", "OIL", "LLM", "CPI", "YTD", "QQQ"}

def load_posts(input_path: str) -> List[Dict[str, Any]]:
    posts: List[Dict[str, Any]] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            d = (p.get("date") or p.get("created_date") or "")[:10]
            if not d:
                continue
            text = p.get("text", "").strip()
            raw_tickers = p.get("tickers") or []
            tickers = [t for t in raw_tickers if t not in EXTRA_BLACKLIST]
            if not tickers:
                continue
            posts.append({
                "id": p.get("id", ""),
                "date": d,
                "text": text,
                "tickers": list(tickers),
            })
    return posts


def filter_to_top_tickers(posts: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:
    counter: Counter = Counter()
    for p in posts:
        counter.update(p["tickers"])
    top_set = {t for t, _ in counter.most_common(top_n)}
    print(f"[filter] top {top_n} tickers: {', '.join(sorted(top_set))}")

    filtered = []
    for p in posts:
        kept = [t for t in p["tickers"] if t in top_set]
        if not kept:
            continue
        q = dict(p)
        q["tickers"] = kept
        filtered.append(q)
    return filtered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="1_wsb_posts.jsonl")
    ap.add_argument("--output", default="2_post_sentiment.json")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--modernbert-model", default="tabularisai/ModernFinBERT")
    ap.add_argument("--gpt-model", default="gpt-4o-mini")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set in environment; aborting before any classifiers run.")

    device = int(args.device) if args.device is not None else None

    posts = load_posts(args.input)
    print(f"[load] {len(posts)} posts with tickers.")
    posts = filter_to_top_tickers(posts, args.top_n)
    print(f"[filter] {len(posts)} posts mention a top-{args.top_n} ticker.")

    if not posts:
        print("no posts after filter; nothing to classify.")
        return

    dates = [p["date"] for p in posts]
    start_date, end_date = min(dates), max(dates)
    print(f"[window] {start_date} .. {end_date}")

    texts = [p["text"] for p in posts]
    scores_by_model: Dict[str, List[Dict[str, float]]] = {}
    models_used: Dict[str, str] = {}

    print("[finbert] building pipeline...")
    fin_pipe = build_finbert(device, args.batch_size)
    print("[finbert] classifying...")
    scores_by_model["finbert"] = classify_texts(fin_pipe, texts, args.batch_size)
    models_used["finbert"] = "ProsusAI/finbert"

    print(f"[modernbert] building pipeline ({args.modernbert_model})...")
    mod_pipe = build_modernbert(device, args.batch_size, args.modernbert_model)
    print("[modernbert] classifying...")
    scores_by_model["modernbert"] = classify_texts(mod_pipe, texts, args.batch_size)
    models_used["modernbert"] = args.modernbert_model

    print(f"[gpt] classifying via {args.gpt_model}...")
    scores_by_model["gpt"] = classify_gpt(model=args.gpt_model, posts=posts)
    models_used["gpt"] = args.gpt_model

    post_records = []
    for i, p in enumerate(posts):
        rec: Dict[str, Any] = {
            "id": p["id"],
            "date": p["date"],
            "tickers": p["tickers"],
        }
        for model_key, arr in scores_by_model.items():
            rec[model_key] = {k: round(v, 6) for k, v in arr[i].items()}
        post_records.append(rec)

    out = {
        "meta": {
            "start_date": start_date,
            "end_date": end_date,
            "n_posts": len(post_records),
            "top_n": args.top_n,
            "models": models_used,
        },
        "posts": post_records,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\nwrote per-post sentiment for {len(post_records)} posts -> {args.output}")


if __name__ == "__main__":
    main()
