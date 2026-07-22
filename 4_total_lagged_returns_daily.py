#!/usr/bin/env python3
# 4_total_lagged_returns_daily.py
"""
Daily lagged-return test for WSB sentiment on top-3 tickers per day,
for BOTH:

  - FinBERT
  - ModernBERT (e.g. tabularisai/ModernFinBERT)

For each model, the script:

  - Groups posts by calendar day
  - Selects top-K tickers per day by mention count
  - Aggregates sentiment per (day, ticker)
  - Builds trading signals:
      * buy  if positive > negative
      * short if negative > positive
      * flat otherwise (no trade)
  - Enters positions at the first trading-day close after the post day
  - Computes 1D and 7D returns for:
      * Stock-only
      * SPY-neutral “Diff” (stock_strategy + inverse SPY)
  - Computes:
      * Equal-weighted t-tests vs 0
      * Mention-frequency-weighted portfolio means
  - Writes two separate JSON files:
      * 4_total_lagged_returns_daily_finbert.json
      * 4_total_lagged_returns_daily_modernbert.json
"""

import json, argparse, math, re, datetime as dt
from collections import defaultdict, Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TextClassificationPipeline,
)

try:
    import scipy.stats as st
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


# ----------------------------
# Config
# ----------------------------
DEFAULT_INPUT  = "1_wsb_posts.jsonl"
DEFAULT_OUTPUT = "4_total_lagged_returns_daily.json"
TOP_K_PER_DAY  = 3


# ----------------------------
# Blacklist & Ticker Regex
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
    "GOT","GOING","GONE","WENT","SEE","LOOK","FIND","FIRST","LAST",
    "GLD","DOE","TLDR","GOLD","EPS",
    # Manual
    "DR", "SPX", "FML", "ETF", "DCF", "ER", "WSJ", "EV", "AF", "FOMC"
}
CASHTAG_RE = re.compile(r'\$([a-zA-Z]{1,5})\b', re.IGNORECASE)
UPPERCASE_TICKER_RE = re.compile(r'\b([A-Z]{2,5})\b')


def extract_tickers(text: str):
    tickers = []

    # Cashtags (case-insensitive)
    for match in CASHTAG_RE.finditer(text):
        ticker = match.group(1).upper()
        if ticker not in BLACKLIST:
            tickers.append(ticker)

    # Uppercase words (2–5 letters)
    for match in UPPERCASE_TICKER_RE.finditer(text):
        ticker = match.group(1).upper()
        if ticker not in BLACKLIST:
            tickers.append(ticker)

    return tickers


# ----------------------------
# Sentiment models
# ----------------------------
def build_finbert(device=None, batch_size=16, model_name: str = "ProsusAI/finbert"):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    pipe = TextClassificationPipeline(
        model=mdl,
        tokenizer=tok,
        framework="pt",
        device=device,
        truncation=True,
        max_length=512,
        batch_size=batch_size,
        function_to_apply="softmax",
        return_all_scores=True,
    )
    print(f"[FinBERT] Device set to use {'GPU' if device >= 0 else 'CPU'}")
    return pipe


def build_modernbert(device=None, batch_size=16, model_name: str = "tabularisai/ModernFinBERT"):
    """
    ModernBERT-based financial sentiment model.
    Should output sentiment labels that can be mapped into
    positive / negative / neutral.
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    pipe = TextClassificationPipeline(
        model=mdl,
        tokenizer=tok,
        framework="pt",
        device=device,
        truncation=True,
        max_length=512,
        batch_size=batch_size,
        function_to_apply="softmax",
        return_all_scores=True,
    )
    print(f"[ModernBERT] Device set to use {'GPU' if device >= 0 else 'CPU'} (model={model_name})")
    return pipe


def normalize_sentiment_scores(scores: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Convert arbitrary label names into a dict with keys:
      {'positive': p_pos, 'negative': p_neg, 'neutral': p_neu}

    Heuristics:
      - label contains 'pos', 'bull', 'long', 'up'        -> positive
      - label contains 'neg', 'bear', 'short', 'down'     -> negative
      - label contains 'neu' or 'neutral'                 -> neutral
      - anything else                                     -> neutral (fallback)

    Works for:
      - ProsusAI/finbert (Positive/Negative/Neutral)
      - tabularisai/ModernFinBERT (bearish / neutral / bullish)
      - many other sentiment models by folding extra classes into pos/neg.
    """
    probs = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    for s in scores:
        raw_label = str(s["label"])
        score = float(s["score"])
        l = raw_label.lower()

        if any(k in l for k in ("pos", "bull", "long", "up")):
            # positive / bullish / long / up
            probs["positive"] += score
        elif any(k in l for k in ("neg", "bear", "short", "down")):
            # negative / bearish / short / down
            probs["negative"] += score
        elif "neu" in l or "neutral" in l:
            probs["neutral"] += score
        else:
            # unknown label → treat as neutral
            probs["neutral"] += score

    total = probs["positive"] + probs["negative"] + probs["neutral"]
    if total > 0:
        for k in probs:
            probs[k] /= total

    return probs


def model_scores(pipe: TextClassificationPipeline, texts: List[str]) -> List[Dict[str, float]]:
    """
    Run a classification pipeline and return a list of
    {positive, negative, neutral} dicts using normalize_sentiment_scores.
    """
    out: List[Dict[str, float]] = []
    with torch.no_grad():
        preds = pipe(texts)
    for scores in preds:
        probs = normalize_sentiment_scores(scores)
        out.append(probs)
    return out


def signal_from_probs(pos: float, neg: float) -> str:
    """
    Simple directional rule:
      - buy  if positive > negative
      - short if negative > positive
      - flat otherwise (ties)
    """
    if pos > neg: return "buy"
    if neg > pos: return "short"
    return "flat"


# ----------------------------
# Stats / JSON helpers
# ----------------------------
def t_test(mean: float, std: float, n: int) -> Dict[str, float]:
    if n <= 1 or std == 0 or math.isnan(std):
        return {"t": np.nan, "p": np.nan, "sig95": False, "sig99": False}
    se = std / math.sqrt(n)
    if se == 0 or math.isnan(se):
        return {"t": np.nan, "p": np.nan, "sig95": False, "sig99": False}
    t = mean / se
    if _HAVE_SCIPY:
        p = 2 * st.t.sf(abs(t), df=n - 1)
        t95 = st.t.ppf(0.975, df=n - 1)
        t99 = st.t.ppf(0.995, df=n - 1)
    else:
        from math import erf, sqrt
        p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
        t95, t99 = 1.96, 2.576
    return {"t": float(t), "p": float(p), "sig95": bool(abs(t) >= t95), "sig99": bool(abs(t) >= t99)}


def _json_default(o: Any):
    import numpy as np, pandas as pd
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        if math.isnan(v) or math.isinf(v): return None
        return v
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, (pd.Timestamp,)): return o.isoformat()
    return str(o)


def _clean_nans(obj: Any):
    if isinstance(obj, dict):  return {k: _clean_nans(v) for k, v in obj.items()}
    if isinstance(obj, list):  return [_clean_nans(v) for v in obj]
    if isinstance(obj, float): return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


# ----------------------------
# Finance helpers
# ----------------------------
def next_trading_day(series: pd.Series, ref_date: dt.date):
    if series is None or series.empty: return None
    idx = series.index
    mask = idx.normalize() >= pd.Timestamp(ref_date)
    return idx[mask][0] if mask.any() else None


def price_return(series: pd.Series, entry_ts, lag: int) -> float:
    if entry_ts is None or series is None or series.empty: return np.nan
    pos = series.index.get_indexer([entry_ts], method="nearest")
    if pos[0] == -1 or pos[0] + lag >= len(series): return np.nan
    p0, p1 = float(series.iloc[pos[0]]), float(series.iloc[pos[0] + lag])
    return (p1 / p0 - 1.0) if p0 > 0 else np.nan


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT, help="WSB scraped posts .jsonl")
    ap.add_argument("--output", default=DEFAULT_OUTPUT,
                    help="Base JSON name; writes <base>_finbert.json and <base>_modernbert.json")
    ap.add_argument("--device", default=None, help="cuda index (e.g., 0) or -1 for CPU; default auto")
    ap.add_argument("--lags", nargs="+", type=int, default=[1, 7], help="Trading-day lags")
    ap.add_argument("--topk", type=int, default=TOP_K_PER_DAY, help="Top K tickers per day by post count")
    ap.add_argument("--spy", default="SPY", help="Benchmark ETF symbol for neutralization (default: SPY)")
    ap.add_argument(
        "--modernbert-model",
        default="tabularisai/ModernFinBERT",
        help="HuggingFace model id for ModernBERT sentiment classifier",
    )
    args = ap.parse_args()

    # ---- Load posts and group by day ----
    by_day_posts: Dict[str, List[Tuple[str, str, List[str]]]] = defaultdict(list)
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            post = json.loads(line)
            d = (post.get("created_date") or "")[:10]
            text = (post.get("title","") + " " + post.get("selftext","")).strip()
            tks = extract_tickers(text)
            if not d or not tks:
                continue
            by_day_posts[d].append((post.get("id",""), text, tks))

    if not by_day_posts:
        print("No posts with tickers found.")
        base = args.output[:-5] if args.output.lower().endswith(".json") else args.output
        for model_name in ("finbert", "modernbert"):
            out_file = f"{base}_{model_name}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump({"note": "no posts"}, f, indent=2)
            print(f"[{model_name}] Wrote empty results to {out_file}")
        return

    # ---- For each day, select top-K tickers by number of posts ----
    day_top: Dict[str, List[str]] = {}
    for d, items in by_day_posts.items():
        c = Counter()
        for _, _, tks in items:
            c.update(tks)
        top = [t for t,_ in c.most_common(args.topk)]
        day_top[d] = top

    # ---- Run BOTH models over all posts once ----
    all_texts = []
    all_indices = []
    for d, items in by_day_posts.items():
        for i, (_id, text, _tks) in enumerate(items):
            all_texts.append(text)
            all_indices.append((d, i))

    finbert_pipe = build_finbert(args.device)
    modernbert_pipe = build_modernbert(args.device, model_name=args.modernbert_model)

    fin_scores = model_scores(finbert_pipe, all_texts)
    mod_scores = model_scores(modernbert_pipe, all_texts)

    # Map back to per (day, post)
    per_day_post_probs_fin: Dict[str, List[Dict[str,float]]] = defaultdict(list)
    per_day_post_probs_mod: Dict[str, List[Dict[str,float]]] = defaultdict(list)
    k = 0
    for (d, i) in all_indices:
        per_day_post_probs_fin[d].append(fin_scores[k])
        per_day_post_probs_mod[d].append(mod_scores[k])
        k += 1

    # ---- Aggregate per (day, ticker) for TOP-K only, per model ----
    model_rows: Dict[str, List[Dict[str, Any]]] = {"finbert": [], "modernbert": []}
    model_tickers_used: Dict[str, set] = {"finbert": set(), "modernbert": set()}

    for d, items in by_day_posts.items():
        top_set = set(day_top[d])
        if not top_set:
            continue

        post_probs_fin = per_day_post_probs_fin[d]
        post_probs_mod = per_day_post_probs_mod[d]

        per_tk_scores_fin: Dict[str, List[Dict[str,float]]] = defaultdict(list)
        per_tk_scores_mod: Dict[str, List[Dict[str,float]]] = defaultdict(list)
        per_tk_mentions: Dict[str, int] = Counter()

        for idx, (_id, text, tks) in enumerate(items):
            probs_fin = post_probs_fin[idx]
            probs_mod = post_probs_mod[idx]
            for t in tks:
                if t in top_set:
                    per_tk_scores_fin[t].append(probs_fin)
                    per_tk_scores_mod[t].append(probs_mod)
                    per_tk_mentions[t] += 1

        for t in top_set:
            m = int(per_tk_mentions.get(t, 0))

            # FinBERT
            scs_fin = per_tk_scores_fin.get(t, [])
            if scs_fin:
                pos_fin = float(np.mean([s["positive"] for s in scs_fin]))
                neg_fin = float(np.mean([s["negative"] for s in scs_fin]))
                neu_fin = float(np.mean([s["neutral"]  for s in scs_fin]))
                sig_fin = signal_from_probs(pos_fin, neg_fin)
                if sig_fin != "flat":
                    model_rows["finbert"].append({
                        "date": d,
                        "ticker": t,
                        "mentions": m,
                        "avg_probs": {"positive": pos_fin, "negative": neg_fin, "neutral": neu_fin},
                        "sentiment_score": pos_fin - neg_fin,
                        "signal": sig_fin,
                    })
                    model_tickers_used["finbert"].add(t)

            # ModernBERT
            scs_mod = per_tk_scores_mod.get(t, [])
            if scs_mod:
                pos_mod = float(np.mean([s["positive"] for s in scs_mod]))
                neg_mod = float(np.mean([s["negative"] for s in scs_mod]))
                neu_mod = float(np.mean([s["neutral"]  for s in scs_mod]))
                sig_mod = signal_from_probs(pos_mod, neg_mod)
                if sig_mod != "flat":
                    model_rows["modernbert"].append({
                        "date": d,
                        "ticker": t,
                        "mentions": m,
                        "avg_probs": {"positive": pos_mod, "negative": neg_mod, "neutral": neu_mod},
                        "sentiment_score": pos_mod - neg_mod,
                        "signal": sig_mod,
                    })
                    model_tickers_used["modernbert"].add(t)

    # If no signals at all for both
    base = args.output[:-5] if args.output.lower().endswith(".json") else args.output
    if not model_rows["finbert"] and not model_rows["modernbert"]:
        print("[finbert] No daily signals generated.")
        print("[modernbert] No daily signals generated.")
        for model_name in ("finbert", "modernbert"):
            out_file = f"{base}_{model_name}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump({"note": "no daily signals"}, f, indent=2)
            print(f"[{model_name}] Wrote empty results to {out_file}")
        return

    # ---- Download prices for tickers + SPY (union across models) ----
    all_days = []
    for model_name in ("finbert", "modernbert"):
        all_days.extend([r["date"] for r in model_rows[model_name]])
    min_day = min(all_days)
    max_day = max(all_days)

    start_dl = pd.to_datetime(min_day) - pd.Timedelta(days=7)
    end_dl   = pd.to_datetime(max_day) + pd.Timedelta(days=60)

    all_tickers = set()
    for model_name in ("finbert", "modernbert"):
        all_tickers |= model_tickers_used[model_name]
    all_tickers |= {args.spy}

    print("[prices] Downloading price data for:", ", ".join(sorted(all_tickers)))
    px = yf.download(sorted(all_tickers),
                     start=start_dl.strftime("%Y-%m-%d"),
                     end=end_dl.strftime("%Y-%m-%d"),
                     auto_adjust=True)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(name=list(all_tickers)[0])
    spy_series = px.get(args.spy)

    # ---- Helper: run full pipeline per model ----
    def run_model(model_name: str, rows_in: List[Dict[str, Any]]):
        if not rows_in:
            print(f"[{model_name}] No daily signals generated.")
            out = {
                "meta": {
                    "source": args.input,
                    "top_k_per_day": args.topk,
                    "lags": args.lags,
                    "benchmark_inverse": args.spy,
                    "model": model_name,
                    "generated_at_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                    "signal_rule": "buy if positive>negative; short if negative>positive; ties skipped",
                    "entry_rule": "enter next trading day close after calendar day of posts",
                    "diff_definition": "Diff = stock_strategy + inverse_SPY at same entry (equal notional)",
                },
                "per_trade": [],
                "summary_equal_weighted_ttest": {},
                "portfolio_means": {},
            }
            out = _clean_nans(out)
            out_file = f"{base}_{model_name}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, default=_json_default)
            print(f"[{model_name}] Wrote empty results to {out_file}")
            return

        records = []
        for r in rows_in:
            d  = r["date"]
            tk = r["ticker"]
            side = r["signal"]
            series = px.get(tk)
            entry_ts = next_trading_day(series, pd.to_datetime(d).date())
            spy_entry_ts = entry_ts
            row = dict(r)
            for L in args.lags:
                raw_stock = price_return(series, entry_ts, L)
                stock_strat = -raw_stock if (side == "short" and isinstance(raw_stock,(int,float)) and not math.isnan(raw_stock)) else raw_stock

                raw_spy = price_return(spy_series, spy_entry_ts, L)
                spy_inverse_side = "short" if side == "buy" else "buy"
                spy_strat = -raw_spy if (spy_inverse_side == "short" and isinstance(raw_spy,(int,float)) and not math.isnan(raw_spy)) else raw_spy

                diff = stock_strat + spy_strat if (isinstance(stock_strat,(int,float)) and isinstance(spy_strat,(int,float)) and not (math.isnan(stock_strat) or math.isnan(spy_strat))) else np.nan

                row[f"ret_{L}d_stock"] = stock_strat
                row[f"ret_{L}d_spyInv"] = spy_strat
                row[f"ret_{L}d_diff"]   = diff

            records.append(row)

        df = pd.DataFrame(records).sort_values(["date","ticker"]).reset_index(drop=True)

        # Portfolio stats
        def ew_mean(col: str) -> float:
            vals = df[col].dropna().to_numpy()
            return float(np.mean(vals)) if len(vals) else float("nan")

        def mw_mean(col: str) -> float:
            sub = df[["mentions", col]].dropna()
            if sub.empty: return float("nan")
            w = sub["mentions"].astype(float).values
            x = sub[col].astype(float).values
            return float(np.sum(w * x) / np.sum(w)) if np.sum(w) > 0 else float("nan")

        def ew_ttest(col: str) -> Dict[str, float]:
            vals = df[col].dropna().to_numpy()
            n = len(vals)
            if n == 0:
                return {"n":0,"mean":float("nan"),"std":float("nan"),"t":np.nan,"p":np.nan,"sig95":False,"sig99":False}
            mean = float(np.mean(vals))
            std  = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
            tt = t_test(mean, std, n)
            return {"n":int(n), "mean":mean, "std":std, "t":tt["t"], "p":tt["p"], "sig95":bool(tt["sig95"]), "sig99":bool(tt["sig99"])}

        summary_equal = {}
        portfolio_means = {
            "equal_weighted": {"stock": {}, "diff": {}},
            "mention_weighted": {"stock": {}, "diff": {}},
        }

        # Printing
        print(f"\n📅 [{model_name}] Daily Top-{args.topk} Signals & Lagged Returns (Stock / SPY⁻¹ / Diff)")
        header = f"{'Date':<12}{'Ticker':<8}{'Signal':<10}{'Mentions':>9}"
        for L in args.lags:
            header += f"  +{L}D stk".rjust(11) + f"  +{L}D SPY⁻¹".rjust(13) + f"  +{L}D Diff".rjust(12)
        print(header)
        print("-" * len(header))
        for _, r in df.iterrows():
            cells = []
            for L in args.lags:
                s = r.get(f"ret_{L}d_stock")
                b = r.get(f"ret_{L}d_spyInv")
                d = r.get(f"ret_{L}d_diff")
                fmt = lambda x: f"{x*100:>9.2f}%" if isinstance(x,(int,float)) and not math.isnan(x) else f"{'N/A':>9}"
                cells += [fmt(s), fmt(b).rjust(13-9), fmt(d).rjust(12-9)]
            print(f"{r['date']:<12}{r['ticker']:<8}{r['signal']:<10}{int(r['mentions']):>9}" + "".join(cells))

        print(f"\n📊 [{model_name}] Portfolio Summary (Equal Weighted, two-sided t-test vs 0):")
        for L in args.lags:
            summary_equal[f"ret_{L}d_stock"] = ew_ttest(f"ret_{L}d_stock")
            summary_equal[f"ret_{L}d_diff"]  = ew_ttest(f"ret_{L}d_diff")
            sS = summary_equal[f"ret_{L}d_stock"]
            sD = summary_equal[f"ret_{L}d_diff"]
            def pr(label, s):
                m = s['mean']
                print(f"  {label:<6} +{L}D | n={s['n']:<3} mean={(m*100 if m==m else float('nan')):>6.2f}% "
                      f"t={s['t']:.2f} p={s['p']:.4f} sig95={s['sig95']} sig99={s['sig99']}")
            pr("Stock", sS)
            pr("Diff",  sD)

        print(f"\n🧮 [{model_name}] Portfolio Means (Equal Weighted vs Mention Frequency Weighted):")
        for L in args.lags:
            portfolio_means["equal_weighted"]["stock"][f"+{L}D"] = ew_mean(f"ret_{L}d_stock")
            portfolio_means["equal_weighted"]["diff"][f"+{L}D"]  = ew_mean(f"ret_{L}d_diff")
            portfolio_means["mention_weighted"]["stock"][f"+{L}D"] = mw_mean(f"ret_{L}d_stock")
            portfolio_means["mention_weighted"]["diff"][f"+{L}D"]  = mw_mean(f"ret_{L}d_diff")
            eq_s = portfolio_means["equal_weighted"]["stock"][f"+{L}D"]
            eq_d = portfolio_means["equal_weighted"]["diff"][f"+{L}D"]
            mw_s = portfolio_means["mention_weighted"]["stock"][f"+{L}D"]
            mw_d = portfolio_means["mention_weighted"]["diff"][f"+{L}D"]
            def pct(x): return f"{x*100:.2f}%" if x == x else "N/A"
            print(f"  +{L}D  Stock  Equal Weighted = {pct(eq_s):>8}   Mention Frequency Weighted = {pct(mw_s):>8}   |   "
                  f"Diff  Equal Weighted = {pct(eq_d):>8}   Mention Frequency Weighted = {pct(mw_d):>8}")

        # JSON output
        out = {
            "meta": {
                "source": args.input,
                "top_k_per_day": args.topk,
                "lags": args.lags,
                "benchmark_inverse": args.spy,
                "generated_at_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                "signal_rule": "buy if positive>negative; short if negative>positive; ties skipped",
                "entry_rule": "enter next trading day close after calendar day of posts",
                "diff_definition": "Diff = stock_strategy + inverse_SPY at same entry (equal notional)",
                "model": model_name,
                "models": {
                    "finbert": "ProsusAI/finbert",
                    "modernbert": args.modernbert_model,
                },
            },
            "per_trade": records,
            "summary_equal_weighted_ttest": summary_equal,
            "portfolio_means": portfolio_means,
        }
        out = _clean_nans(out)
        out_file = f"{base}_{model_name}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=_json_default)
        print(f"\n✅ [{model_name}] Wrote results to {out_file}")

    # Run for each model
    for model_name in ("finbert", "modernbert"):
        run_model(model_name, model_rows[model_name])


if __name__ == "__main__":
    main()
