#!/usr/bin/env python3
# top10_with_finbert_and_modernbert.py

import json, re, argparse
from collections import Counter, defaultdict
from datetime import datetime
from typing import List, Dict

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TextClassificationPipeline,
)

# ----------------------------
# Config (defaults; can override by CLI)
# ----------------------------
DEFAULT_INPUT  = "1_wsb_posts.jsonl"
DEFAULT_OUTPUT = "2_top_tickers_sentiment.json"
DEFAULT_START  = "2025-10-13"
DEFAULT_END    = "2025-10-20"
TOP_N          = 10

# ----------------------------
# Blacklist
# ----------------------------
BLACKLIST = {
    "HTTPS","HTTP","WWW","COM","JPG","PNG","GIF","HTML","AMP","PDF",
    "IMGUR","REDDIT","TIKTOK","YOUTUBE","DISCORD","LINK","SUB",
    "YOLO","FOMO","CEO","CFO","DD","OTM","ITM","ATM","IV","USA",
    "WSB","EDIT","LOL","GAIN","LOSS","TOS","PDT","PM","AM",
    "ELON","GOD","MOON","APE","CALL","PUT","STONKS","MEME",
    "AI","US","UK","EU","OK","NO","YES","NEW","OLD","BIG","TOP",
    "ALL","NOW","GET","SET","GO","RUN","MAKE","TAKE","SEE","USE",
    "AND","THE","FOR","FROM","WILL","CAN","NOT","BUT","OR","MY",
    "THIS","THAT","WITH","THEY","YOU","YOUR","ARE","WAS","WERE",
    "HAS","HAVE","DO","DID","TO","OF","IN","ON","AT","BY","AS",
    "IS","IT","ME","WE","UP","OUT","LIKE","STILL","YEAR","STOCK",
    "CALLS","POP","BEST","NEXT","BACK","REAL","GOOD","LONG","HIGH",
    "MUCH","VERY","JUST","MORE","MOST","SOME","MANY","BOTH","EACH",
    "FEW","OTHER","ONLY","OWN","SAME","SO","THAN","TOO","WELL",
    "SPY","BE","BEEN","BEING","HAVING","HAD","DOES","DONE","DOING",
    "WOULD","SHOULD","COULD","OUGHT","MAY","MIGHT","MUST","NEED",
    "WANT","SAID","SAY","THINK","KNOW","MAKE","GIVE","TAKE","COME",
    "GOT","GOING","GONE","WENT","SEE","LOOK","FIND","FIRST","LAST","GLD","DOE",

    # Manual List
    "TLDR", "GOLD", "EPS", "DR", "SPX", "FML", "ETF", "DCF", "ER",
    "WSJ", "EV", "AF", "FOMC", "SEC", "TSLL",
}

# ----------------------------
# Regex
# ----------------------------
CASHTAG_RE = re.compile(r'\$([a-zA-Z]{1,5})\b', re.IGNORECASE)
UPPERCASE_TICKER_RE = re.compile(r'\b([A-Z]{2,5})\b')


def extract_tickers(text: str) -> List[str]:
    if not text:
        return []
    out = []
    for m in CASHTAG_RE.finditer(text):
        t = m.group(1).upper()
        if t not in BLACKLIST:
            out.append(t)
    for m in UPPERCASE_TICKER_RE.finditer(text):
        t = m.group(1).upper()
        if t not in BLACKLIST:
            out.append(t)
    # de-dup per post
    return list(set(out))


# ----------------------------
# Model builders
# ----------------------------
def build_finbert(device=None, model_name: str = "ProsusAI/finbert"):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    return TextClassificationPipeline(
        model=mdl,
        tokenizer=tok,
        framework="pt",
        device=device,
        return_all_scores=True,
        truncation=True,
        max_length=512,
        batch_size=16,
        function_to_apply="softmax",
    )


def build_modernbert(device=None, model_name: str = "tabularisai/ModernFinBERT"):
    """
    ModernBERT *sentiment* model (e.g., tabularisai/ModernFinBERT).
    Labels are typically 'bearish' / 'neutral' / 'bullish' for finance.
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    return TextClassificationPipeline(
        model=mdl,
        tokenizer=tok,
        framework="pt",
        device=device,
        return_all_scores=True,
        truncation=True,
        max_length=512,
        batch_size=16,
        function_to_apply="softmax",
    )


# ----------------------------
# Label helpers
# ----------------------------
def label_bucket(lbl: str) -> str:
    """
    FinBERT labels: 'positive' / 'negative' / 'neutral' → 'good' / 'bad' / 'neutral'
    """
    lbl = lbl.lower()
    if lbl == "positive":
        return "good"
    if lbl == "negative":
        return "bad"
    return "neutral"


def bucket_from_probs(probs: Dict[str, float]) -> str:
    """
    Map probs dict with keys 'positive', 'negative', 'neutral'
    into 'good' / 'bad' / 'neutral' bucket by argmax.
    """
    pos = probs.get("positive", 0.0)
    neg = probs.get("negative", 0.0)
    neu = probs.get("neutral", 0.0)
    if pos >= neg and pos >= neu:
        return "good"
    if neg > pos and neg >= neu:
        return "bad"
    return "neutral"


def normalize_modernbert_probs(scores) -> Dict[str, float]:
    """
    Convert ModernBERT label names into:
      {'positive': p_pos, 'negative': p_neg, 'neutral': p_neu}

    Supports:
      - 'bullish' → positive
      - 'bearish' → negative
      - 'neutral' → neutral
    plus generic fallbacks:
      - label containing 'pos'  → positive
      - label containing 'neg'  → negative
      - label containing 'neu'  → neutral
      - anything else           → neutral
    """
    probs = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for s in scores:
        raw_label = str(s["label"])
        score = float(s["score"])
        l = raw_label.lower()

        if "bull" in l or "pos" in l:
            probs["positive"] += score
        elif "bear" in l or "neg" in l:
            probs["negative"] += score
        elif "neu" in l or "neutral" in l:
            probs["neutral"] += score
        else:
            # unknown label → treat as neutral
            probs["neutral"] += score

    # renormalize so they sum to 1
    total = probs["positive"] + probs["negative"] + probs["neutral"]
    if total > 0:
        for k in probs:
            probs[k] /= total
    return probs


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--start-date", default=DEFAULT_START)
    ap.add_argument("--end-date", default=DEFAULT_END)
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument(
        "--device",
        default=None,
        help="cuda index (e.g., 0) or -1 for CPU; default auto",
    )
    ap.add_argument(
        "--modernbert-model",
        default="tabularisai/ModernFinBERT",
        help="HuggingFace model id for ModernBERT sentiment classifier",
    )
    args = ap.parse_args()

    # 1) Scan posts, count mentions for top-N universe
    counter = Counter()
    posts = []  # keep (date, text, tickers) for later scoring
    analyzed_posts = 0

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            post = json.loads(line)
            d = (post.get("created_date") or "")[:10]
            if not (args.start_date <= d <= args.end_date):
                continue
            text = (post.get("title", "") + " " + post.get("selftext", "")).strip()
            tks = extract_tickers(text)
            if not tks:
                continue
            analyzed_posts += 1
            posts.append((d, text, tks))
            for t in tks:
                counter[t] += 1

    top_list = counter.most_common(args.top_n)
    top_set = {t for t, _ in top_list}

    # 2) Filter posts to only those mentioning at least one top ticker
    filtered = [
        (d, text, [t for t in tks if t in top_set])
        for (d, text, tks) in posts
        if any(t in top_set for t in tks)
    ]
    if not filtered:
        result = {
            "start_date": args.start_date,
            "end_date": args.end_date,
            "analyzed_posts": analyzed_posts,
            "top_tickers": [{"ticker": t, "mentions": c} for t, c in top_list],
            "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "model": "ProsusAI/finbert",
            "models": {
                "finbert": "ProsusAI/finbert",
                "modernbert": args.modernbert_model,
            },
            "tickers": {},
            "note": "No posts mentioning top tickers after filtering.",
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"💾 Wrote {args.output} (no sentiment; no matching posts).")
        return

    texts = [text for (_, text, _) in filtered]

    # 3) Run FinBERT and ModernBERT once per post
    finbert_pipe = build_finbert(args.device)
    modernbert_pipe = build_modernbert(args.device, model_name=args.modernbert_model)

    with torch.no_grad():
        finbert_scored = finbert_pipe(texts)
        modern_scored = modernbert_pipe(texts)

    # 4) Aggregate sentiment per top ticker for BOTH models
    def make_agg_dict():
        return {
            "mentions": 0,  # total mentions across posts (counts posts that mention the ticker)
            "good": 0,
            "bad": 0,
            "neutral": 0,  # majority-bucket counts
            "sum_pos": 0.0,
            "sum_neg": 0.0,
            "sum_neu": 0.0,  # probability sums
        }

    agg_fin = defaultdict(make_agg_dict)
    agg_mod = defaultdict(make_agg_dict)

    for i, (scores_fin, scores_mod) in enumerate(zip(finbert_scored, modern_scored)):
        _, _, tks = filtered[i]

        # --- FinBERT aggregation ---
        best_fin = max(scores_fin, key=lambda s: s["score"])
        bucket_fin = label_bucket(best_fin["label"])
        probs_fin = {s["label"].lower(): float(s["score"]) for s in scores_fin}

        # --- ModernBERT aggregation (label-independent, finance-aware) ---
        probs_mod = normalize_modernbert_probs(scores_mod)
        bucket_mod = bucket_from_probs(probs_mod)

        for t in tks:
            # FinBERT stats
            a_fin = agg_fin[t]
            a_fin["mentions"] += 1
            a_fin[bucket_fin] += 1
            a_fin["sum_pos"] += probs_fin.get("positive", 0.0)
            a_fin["sum_neg"] += probs_fin.get("negative", 0.0)
            a_fin["sum_neu"] += probs_fin.get("neutral", 0.0)

            # ModernBERT stats
            a_mod = agg_mod[t]
            a_mod["mentions"] += 1
            a_mod[bucket_mod] += 1
            a_mod["sum_pos"] += probs_mod.get("positive", 0.0)
            a_mod["sum_neg"] += probs_mod.get("negative", 0.0)
            a_mod["sum_neu"] += probs_mod.get("neutral", 0.0)

    # 5) Finalize averages + label
    tickers_out = {}
    for t, fin_counts in agg_fin.items():
        n_fin = max(fin_counts["mentions"], 1)
        avg_pos_fin = fin_counts["sum_pos"] / n_fin
        avg_neg_fin = fin_counts["sum_neg"] / n_fin
        avg_neu_fin = fin_counts["sum_neu"] / n_fin
        label_fin = max(("good", "bad", "neutral"), key=lambda k: fin_counts[k])

        # ModernBERT counts may be missing if something went weird; default safe zeros
        mod_counts = agg_mod.get(
            t,
            {
                "mentions": n_fin,
                "good": 0,
                "bad": 0,
                "neutral": 0,
                "sum_pos": 0.0,
                "sum_neg": 0.0,
                "sum_neu": 0.0,
            },
        )
        n_mod = max(mod_counts["mentions"], 1)
        avg_pos_mod = mod_counts["sum_pos"] / n_mod
        avg_neg_mod = mod_counts["sum_neg"] / n_mod
        avg_neu_mod = mod_counts["sum_neu"] / n_mod
        label_mod = max(("good", "bad", "neutral"), key=lambda k: mod_counts[k])

        tickers_out[t] = {
            # FinBERT (kept at top level for backward compatibility)
            "mentions": fin_counts["mentions"],
            "good": fin_counts["good"],
            "bad": fin_counts["bad"],
            "neutral": fin_counts["neutral"],
            "avg_probs": {
                "positive": round(avg_pos_fin, 6),
                "negative": round(avg_neg_fin, 6),
                "neutral": round(avg_neu_fin, 6),
            },
            "sentiment_score": round(avg_pos_fin - avg_neg_fin, 6),
            "label": label_fin,
            # ModernBERT nested block
            "modernbert": {
                "mentions": mod_counts["mentions"],
                "good": mod_counts["good"],
                "bad": mod_counts["bad"],
                "neutral": mod_counts["neutral"],
                "avg_probs": {
                    "positive": round(avg_pos_mod, 6),
                    "negative": round(avg_neg_mod, 6),
                    "neutral": round(avg_neu_mod, 6),
                },
                "sentiment_score": round(avg_pos_mod - avg_neg_mod, 6),
                "label": label_mod,
            },
        }

    # Keep only top-N in output order
    ordered_tickers = {
        t: tickers_out.get(
            t,
            {
                "mentions": 0,
                "good": 0,
                "bad": 0,
                "neutral": 0,
                "avg_probs": {
                    "positive": 0.0,
                    "negative": 0.0,
                    "neutral": 0.0,
                },
                "sentiment_score": 0.0,
                "label": "neutral",
                "modernbert": {
                    "mentions": 0,
                    "good": 0,
                    "bad": 0,
                    "neutral": 0,
                    "avg_probs": {
                        "positive": 0.0,
                        "negative": 0.0,
                        "neutral": 0.0,
                    },
                    "sentiment_score": 0.0,
                    "label": "neutral",
                },
            },
        )
        for t, _ in top_list
    }

    result = {
        "start_date": args.start_date,
        "end_date": args.end_date,
        "analyzed_posts": analyzed_posts,
        "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        # Old single-model field kept for compatibility
        "model": "ProsusAI/finbert",
        # New multi-model metadata
        "models": {
            "finbert": "ProsusAI/finbert",
            "modernbert": args.modernbert_model,
        },
        "top_tickers": [{"ticker": t, "mentions": c} for t, c in top_list],
        "tickers": ordered_tickers,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # --- Pretty print results (FinBERT view) ---
    print(
        f"\n🏦 Top {len(top_list)} Tickers with FinBERT + ModernFinBERT Sentiment "
        f"({args.start_date} → {args.end_date})\n"
    )
    print(
        f"{'Ticker':<8}{'Mentions':<10}{'Score(F)':<12}"
        f"{'Label(F)':<10}{'Pos(F)':<10}{'Neg(F)':<10}{'Neu(F)':<10}"
    )
    print("-" * 70)
    for t, _ in top_list:
        s = ordered_tickers[t]
        print(
            f"{t:<8}{s['mentions']:<10}"
            f"{s['sentiment_score']:<12.3f}"
            f"{s['label']:<10}"
            f"{s['avg_probs']['positive']:<10.2f}"
            f"{s['avg_probs']['negative']:<10.2f}"
            f"{s['avg_probs']['neutral']:<10.2f}"
        )

    print("\n(ModernBERT/ModernFinBERT results are stored under each ticker's `modernbert` key in the JSON.)")
    print(f"✅ Wrote top {len(top_list)} with FinBERT + ModernFinBERT sentiment to {args.output}")


if __name__ == "__main__":
    main()
