#!/usr/bin/env python3
# 3_lagged_returns.py
"""
Evaluates 1D and 7D lagged returns based on sentiment signals
from 2_top_tickers_sentiment.json for BOTH:

  - FinBERT
  - ModernBERT (e.g., ModernFinBERT)

For each model, this script:

  - Builds buy/short signals from avg_probs (positive, negative)
  - Enters positions at the first trading-day close after end_date
  - Computes 1D and 7D returns for:
      * Stock-only strategy
      * Market-neutral "Diff" (stock strategy + inverse SPY)
  - Computes:
      * Equal-weighted portfolio stats (with t-tests vs 0)
      * Mention-frequency-weighted portfolio means
  - Writes two separate JSON outputs:
      * 3_lagged_returns_finbert.json
      * 3_lagged_returns_modernbert.json
"""

import json, argparse, datetime as dt, math
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import yfinance as yf

try:
    import scipy.stats as st
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


# ---------- JSON sanitizers ----------
def _json_default(o: Any):
    import numpy as np
    import pandas as pd
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return str(o)


def _clean_nans(obj: Any):
    if isinstance(obj, dict):
        return {k: _clean_nans(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nans(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


# ---------- Statistical helper ----------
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
    return {
        "t": float(t),
        "p": float(p),
        "sig95": bool(abs(t) >= t95),
        "sig99": bool(abs(t) >= t99),
    }


# ---------- Finance helpers ----------
def next_trading_day(series: pd.Series, ref_date: dt.date):
    if series is None or series.empty:
        return None
    idx = series.index
    mask = idx.normalize() >= pd.Timestamp(ref_date)
    return idx[mask][0] if mask.any() else None


def price_return(series: pd.Series, entry_ts, lag: int) -> float:
    if entry_ts is None or series is None or series.empty:
        return np.nan
    pos = series.index.get_indexer([entry_ts], method="nearest")
    if pos[0] == -1 or pos[0] + lag >= len(series):
        return np.nan
    p0, p1 = float(series.iloc[pos[0]]), float(series.iloc[pos[0] + lag])
    return (p1 / p0 - 1.0) if p0 > 0 else np.nan


def build_signal(pos: float, neg: float) -> str:
    """
    Simple directional rule:
      - buy   if positive > negative
      - short if negative > positive
      - flat  otherwise (ties)
    """
    if pos > neg:
        return "buy"
    if neg > pos:
        return "short"
    return "flat"


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="2_top_tickers_sentiment.json")
    ap.add_argument(
        "--output-prefix",
        default="3_lagged_returns",
        help="Base name for outputs; writes <prefix>_finbert.json and <prefix>_modernbert.json",
    )
    ap.add_argument("--lags", nargs="+", type=int, default=[1, 7])
    ap.add_argument("--spy", default="SPY", help="Benchmark ETF symbol (default: SPY)")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    end_date_str = data.get("end_date")
    if not end_date_str:
        raise ValueError("Missing end_date in JSON.")
    end_date = pd.to_datetime(end_date_str).date()

    tickers_block = data.get("tickers", {})
    if not tickers_block:
        raise ValueError("Missing 'tickers' block in JSON.")

    models_meta = data.get("models", {})
    finbert_model_name = models_meta.get("finbert", "ProsusAI/finbert")
    modernbert_model_name = models_meta.get("modernbert", "modernbert_unknown")

    # Mentions per ticker (shared across models)
    mentions_map = {tk: d.get("mentions", None) for tk, d in tickers_block.items()}
    if any(v is None for v in mentions_map.values()):
        top = {x["ticker"]: x["mentions"] for x in data.get("top_tickers", [])}
        for tk in mentions_map:
            if mentions_map[tk] is None and tk in top:
                mentions_map[tk] = top[tk]
    for tk in mentions_map:
        if mentions_map[tk] in (None, 0):
            mentions_map[tk] = 1

    # Build signals for BOTH models
    model_signals: Dict[str, List[Dict[str, Any]]] = {"finbert": [], "modernbert": []}
    model_tickers: Dict[str, set] = {"finbert": set(), "modernbert": set()}

    for tk, d in tickers_block.items():
        # ----- FinBERT -----
        fin_probs = d.get("avg_probs", {}) or {}
        fin_pos = float(fin_probs.get("positive", 0.0))
        fin_neg = float(fin_probs.get("negative", 0.0))
        fin_sig = build_signal(fin_pos, fin_neg)
        if fin_sig != "flat":
            model_signals["finbert"].append(
                {
                    "ticker": tk,
                    "signal": fin_sig,
                    "pos": fin_pos,
                    "neg": fin_neg,
                    "mentions": int(mentions_map.get(tk, 1)),
                }
            )
            model_tickers["finbert"].add(tk)

        # ----- ModernBERT (e.g., ModernFinBERT) -----
        mod_block = d.get("modernbert", {}) or {}
        mod_probs = mod_block.get("avg_probs", {}) or {}
        mod_pos = float(mod_probs.get("positive", 0.0))
        mod_neg = float(mod_probs.get("negative", 0.0))
        mod_sig = build_signal(mod_pos, mod_neg)
        if mod_sig != "flat":
            model_signals["modernbert"].append(
                {
                    "ticker": tk,
                    "signal": mod_sig,
                    "pos": mod_pos,
                    "neg": mod_neg,
                    "mentions": int(mentions_map.get(tk, 1)),
                }
            )
            model_tickers["modernbert"].add(tk)

    print(f"[finbert] signals: {len(model_signals['finbert'])}")
    print(f"[modernbert] signals: {len(model_signals['modernbert'])}")

    # If both models have no signals, bail early
    if not model_signals["finbert"] and not model_signals["modernbert"]:
        print("[finbert] No buy/short signals generated.")
        print("[modernbert] No buy/short signals generated.")
        for model in ("finbert", "modernbert"):
            out_data = {
                "meta": {
                    "source": args.input,
                    "end_date": end_date_str,
                    "lags": args.lags,
                    "benchmark_inverse": args.spy,
                    "model": model,
                    "underlying_model_name": finbert_model_name
                    if model == "finbert"
                    else modernbert_model_name,
                    "generated_at_utc": pd.Timestamp.utcnow().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                },
                "per_trade": [],
                "summary_equal_weighted_ttest": {},
                "portfolio_weights": {},
            }
            out_data = _clean_nans(out_data)
            out_file = f"{args.output_prefix}_{model}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(out_data, f, indent=2, default=_json_default)
            print(f"[{model}] Wrote empty results to {out_file}")
        return

    # Download prices (union of all tickers used by either model + SPY)
    all_tickers_for_px = set()
    for model in ("finbert", "modernbert"):
        all_tickers_for_px |= model_tickers[model]
    all_tickers_for_px |= {args.spy}

    start_dl = pd.Timestamp(end_date) - pd.Timedelta(days=7)
    end_dl = pd.Timestamp(end_date) + pd.Timedelta(days=40)

    print("[prices] Downloading price data for:", ", ".join(sorted(all_tickers_for_px)))
    px = yf.download(
        sorted(all_tickers_for_px),
        start=start_dl.strftime("%Y-%m-%d"),
        end=end_dl.strftime("%Y-%m-%d"),
        auto_adjust=True,
    )["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(name=list(all_tickers_for_px)[0])
    spy_series = px.get(args.spy)

    # Helper: run full pipeline per model
    def run_model(model_name: str, signals: List[Dict[str, Any]]):
        if not signals:
            print(f"[{model_name}] No buy/short signals generated.")
            out_data = {
                "meta": {
                    "source": args.input,
                    "end_date": end_date_str,
                    "lags": args.lags,
                    "benchmark_inverse": args.spy,
                    "model": model_name,
                    "underlying_model_name": finbert_model_name
                    if model_name == "finbert"
                    else modernbert_model_name,
                    "generated_at_utc": pd.Timestamp.utcnow().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                },
                "per_trade": [],
                "summary_equal_weighted_ttest": {},
                "portfolio_weights": {},
            }
            out_data = _clean_nans(out_data)
            out_file = f"{args.output_prefix}_{model_name}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(out_data, f, indent=2, default=_json_default)
            print(f"[{model_name}] Wrote empty results to {out_file}")
            return

        # Per-trade computation (Stock, SPY inverse, Diff)
        rows = []
        for sig in signals:
            tk, side, m = sig["ticker"], sig["signal"], sig["mentions"]
            series = px.get(tk)
            entry_ts = next_trading_day(series, end_date)
            spy_entry_ts = entry_ts
            row = {"ticker": tk, "signal": side, "mentions": m}
            for L in args.lags:
                r_stock = price_return(series, entry_ts, L)
                stock_strat = (
                    -r_stock if (side == "short" and not math.isnan(r_stock)) else r_stock
                )

                r_spy = price_return(spy_series, spy_entry_ts, L)
                spy_inverse_side = "short" if side == "buy" else "buy"
                spy_strat = (
                    -r_spy
                    if (spy_inverse_side == "short" and not math.isnan(r_spy))
                    else r_spy
                )

                diff = (
                    stock_strat + spy_strat
                    if (not math.isnan(stock_strat) and not math.isnan(spy_strat))
                    else np.nan
                )

                row[f"ret_{L}d_stock"] = stock_strat
                row[f"ret_{L}d_spyInv"] = spy_strat
                row[f"ret_{L}d_diff"] = diff
            rows.append(row)

        df = pd.DataFrame(rows)

        # ---------- Portfolio statistics ----------
        def summarize_unweighted(col: str) -> Dict[str, Any]:
            vals = df[col].dropna().to_numpy()
            n = len(vals)
            if n:
                mean = float(np.mean(vals))
                std = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
            else:
                mean, std = float("nan"), float("nan")
            stats = t_test(mean, std, n)
            return {
                "n": int(n),
                "mean": mean,
                "std": std,
                "t": stats["t"],
                "p": stats["p"],
                "sig95": bool(stats["sig95"]),
                "sig99": bool(stats["sig99"]),
            }

        def weighted_mean(col: str) -> float:
            sub = df[[col, "mentions"]].dropna()
            if sub.empty:
                return float("nan")
            w = sub["mentions"].astype(float).values
            x = sub[col].astype(float).values
            if w.sum() == 0:
                return float("nan")
            return float(np.sum(w * x) / np.sum(w))

        summary = {}
        portfolio_weights = {
            "equal_weighted": {"stock": {}, "diff": {}},
            "mention_weighted": {"stock": {}, "diff": {}},
        }

        # Print header
        print(f"\n🎯 [{model_name}] Individual Ticker Lagged Returns (Stock / SPY⁻¹ / Diff):")
        header = f"{'Ticker':<8}{'Signal':<8}{'Mentions':>9}  "
        for L in args.lags:
            header += f"+{L}D stk".ljust(10) + f"+{L}D SPY⁻¹".ljust(12) + f"+{L}D Diff".ljust(12)
        print(header)
        print("-" * len(header))
        for _, r in df.iterrows():
            cells = []
            for L in args.lags:
                s = r.get(f"ret_{L}d_stock")
                b = r.get(f"ret_{L}d_spyInv")
                d = r.get(f"ret_{L}d_diff")
                fmt = (
                    lambda x: f"{x*100:.2f}%"
                    if isinstance(x, (int, float)) and not math.isnan(x)
                    else "N/A"
                )
                cells += [fmt(s).ljust(10), fmt(b).ljust(12), fmt(d).ljust(12)]
            print(
                f"{r['ticker']:<8}{r['signal']:<8}{int(r['mentions']):>9}  "
                + "".join(cells)
            )

        # Summary stats
        print(
            f"\n📊 [{model_name}] Portfolio Summary (Equal Weighted, two-sided t-test vs 0):"
        )
        for L in args.lags:
            summary[f"ret_{L}d_stock"] = summarize_unweighted(f"ret_{L}d_stock")
            summary[f"ret_{L}d_diff"] = summarize_unweighted(f"ret_{L}d_diff")
            sS = summary[f"ret_{L}d_stock"]
            sD = summary[f"ret_{L}d_diff"]

            def pr(label, s):
                m = s["mean"]
                print(
                    f"  {label:<10} +{L}D | n={s['n']:<3} "
                    f"mean={(m*100 if m==m else float('nan')):>6.2f}% "
                    f"t={s['t']:.2f} p={s['p']:.4f} "
                    f"sig95={s['sig95']} sig99={s['sig99']}"
                )

            pr("Stock", sS)
            pr("Diff", sD)

        print(
            f"\n🧮 [{model_name}] Portfolio Means (Equal Weighted vs Mention Frequency Weighted):"
        )
        for L in args.lags:
            portfolio_weights["equal_weighted"]["stock"][f"+{L}D"] = summary[
                f"ret_{L}d_stock"
            ]["mean"]
            portfolio_weights["equal_weighted"]["diff"][f"+{L}D"] = summary[
                f"ret_{L}d_diff"
            ]["mean"]
            portfolio_weights["mention_weighted"]["stock"][f"+{L}D"] = weighted_mean(
                f"ret_{L}d_stock"
            )
            portfolio_weights["mention_weighted"]["diff"][f"+{L}D"] = weighted_mean(
                f"ret_{L}d_diff"
            )
            eq_s = portfolio_weights["equal_weighted"]["stock"][f"+{L}D"]
            eq_d = portfolio_weights["equal_weighted"]["diff"][f"+{L}D"]
            mw_s = portfolio_weights["mention_weighted"]["stock"][f"+{L}D"]
            mw_d = portfolio_weights["mention_weighted"]["diff"][f"+{L}D"]

            def pct(x):
                return f"{x*100:.2f}%" if x == x else "N/A"

            print(
                f"  +{L}D  Stock  Equal Weighted={pct(eq_s):>8}   "
                f"Mention Weighted={pct(mw_s):>8}   |   "
                f"Diff  Equal Weighted={pct(eq_d):>8}   "
                f"Mention Weighted={pct(mw_d):>8}"
            )

        # JSON output
        out_data = {
            "meta": {
                "source": args.input,
                "end_date": end_date_str,
                "lags": args.lags,
                "benchmark_inverse": args.spy,
                "model": model_name,
                "underlying_model_name": finbert_model_name
                if model_name == "finbert"
                else modernbert_model_name,
                "generated_at_utc": pd.Timestamp.utcnow().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "diff_definition": "Diff = stock_strategy + inverse_SPY at same entry (equal notional)",
                "signal_rule": "buy if positive>negative; short if negative>positive; ties skipped",
            },
            "per_trade": rows,
            "summary_equal_weighted_ttest": summary,
            "portfolio_weights": portfolio_weights,
        }
        out_data = _clean_nans(out_data)
        out_file = f"{args.output_prefix}_{model_name}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2, default=_json_default)
        print(f"\n✅ [{model_name}] Wrote results to {out_file}")

    # Run for each model
    for model_name in ("finbert", "modernbert"):
        run_model(model_name, model_signals[model_name])


if __name__ == "__main__":
    main()
