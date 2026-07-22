import argparse
import datetime as dt
import json
import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import scipy.stats as st
import yfinance as yf


def _json_default(o: Any):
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


def t_test(mean: float, std: float, n: int) -> Dict[str, Any]:
    if n <= 1 or std == 0 or math.isnan(std):
        return {"t": np.nan, "p": np.nan, "sig95": False, "sig99": False}
    se = std / math.sqrt(n)
    if se == 0 or math.isnan(se):
        return {"t": np.nan, "p": np.nan, "sig95": False, "sig99": False}
    t = mean / se
    p = 2 * st.t.sf(abs(t), df=n - 1)
    t95 = st.t.ppf(0.975, df=n - 1)
    t99 = st.t.ppf(0.995, df=n - 1)
    return {"t": float(t), "p": float(p), "sig95": bool(abs(t) >= t95), "sig99": bool(abs(t) >= t99)}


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


def signal_from_probs(pos: float, neg: float) -> str:
    """
    trading rules:
      - buy  if positive > negative
      - short if negative > positive
      - no action otherwise
    """
    if pos > neg:
        return "buy"
    if neg > pos:
        return "short"
    return "flat"


MODELS = ("finbert", "modernbert", "gpt", "finbert_tuned")


def _discover_models(posts: List[Dict[str, Any]]) -> List[str]:
    if not posts:
        return []
    return [m for m in MODELS if m in posts[0] and isinstance(posts[0][m], dict)]


def aggregate_window(
    posts: List[Dict[str, Any]], top_n: int, models: Optional[List[str]] = None
) -> Dict[str, List[Dict[str, Any]]]:
    if models is None:
        models = list(MODELS)
    mention_counter: Counter = Counter()
    for p in posts:
        mention_counter.update(p["tickers"])

    top_set = {t for t, _ in mention_counter.most_common(top_n)}
    if not top_set:
        return {m: [] for m in models}

    sums = {m: defaultdict(lambda: {"pos": 0.0, "neg": 0.0, "n": 0}) for m in models}
    for p in posts:
        for m in models:
            probs = p.get(m, {})
            pos = float(probs.get("positive", 0.0))
            neg = float(probs.get("negative", 0.0))
            for t in p["tickers"]:
                if t not in top_set:
                    continue
                sums[m][t]["pos"] += pos
                sums[m][t]["neg"] += neg
                sums[m][t]["n"] += 1

    out: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}
    for m in models:
        for t in top_set:
            rec = sums[m].get(t)
            if not rec or rec["n"] == 0:
                continue
            avg_pos = rec["pos"] / rec["n"]
            avg_neg = rec["neg"] / rec["n"]
            sig = signal_from_probs(avg_pos, avg_neg)
            if sig == "flat":
                continue
            out[m].append({
                "ticker": t,
                "signal": sig,
                "pos": avg_pos,
                "neg": avg_neg,
                "mentions": int(mention_counter[t]),
            })
    return out


def aggregate_daily(
    posts: List[Dict[str, Any]], top_k_per_day: int, models: Optional[List[str]] = None
) -> Dict[str, List[Dict[str, Any]]]:
    if models is None:
        models = list(MODELS)
    by_day: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in posts:
        by_day[p["date"]].append(p)

    out: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}

    for d, day_posts in by_day.items():
        day_counter: Counter = Counter()
        for p in day_posts:
            day_counter.update(p["tickers"])
        top_set = {t for t, _ in day_counter.most_common(top_k_per_day)}
        if not top_set:
            continue

        for m in models:
            sums: Dict[str, Dict[str, float]] = defaultdict(
                lambda: {"pos": 0.0, "neg": 0.0, "n": 0}
            )
            for p in day_posts:
                probs = p.get(m, {})
                pos = float(probs.get("positive", 0.0))
                neg = float(probs.get("negative", 0.0))
                for t in p["tickers"]:
                    if t not in top_set:
                        continue
                    sums[t]["pos"] += pos
                    sums[t]["neg"] += neg
                    sums[t]["n"] += 1

            for t in top_set:
                rec = sums.get(t)
                if not rec or rec["n"] == 0:
                    continue
                avg_pos = rec["pos"] / rec["n"]
                avg_neg = rec["neg"] / rec["n"]
                sig = signal_from_probs(avg_pos, avg_neg)
                if sig == "flat":
                    continue
                out[m].append({
                    "date": d,
                    "ticker": t,
                    "signal": sig,
                    "pos": avg_pos,
                    "neg": avg_neg,
                    "mentions": int(day_counter[t]),
                })
    return out


def download_prices(
    tickers: List[str], earliest_entry: dt.date, latest_entry: dt.date, extra_days: int = 60
) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    start_dl = pd.Timestamp(earliest_entry) - pd.Timedelta(days=7)
    end_dl = pd.Timestamp(latest_entry) + pd.Timedelta(days=extra_days)
    print("[prices] downloading price data for:", ", ".join(sorted(tickers)))
    px = yf.download(
        sorted(tickers),
        start=start_dl.strftime("%Y-%m-%d"),
        end=end_dl.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(name=tickers[0])
    return px


def price_trade(
    signal_row: Dict[str, Any],
    entry_date: dt.date,
    px: pd.DataFrame,
    spy: str,
    lags: List[int],
) -> Dict[str, Any]:
    tk = signal_row["ticker"]
    side = signal_row["signal"]
    series = px.get(tk)
    spy_series = px.get(spy)
    entry_ts = next_trading_day(series, entry_date)
    row = dict(signal_row)

    for L in lags:
        raw_stock = price_return(series, entry_ts, L)
        stock_strat = -raw_stock if (side == "short" and not math.isnan(raw_stock)) else raw_stock

        raw_spy = price_return(spy_series, entry_ts, L)
        spy_strat = -raw_spy if side == "buy" else raw_spy

        diff = (
            stock_strat + spy_strat
            if (not math.isnan(stock_strat) and not math.isnan(spy_strat))
            else np.nan
        )

        row[f"ret_{L}d_stock"] = stock_strat
        row[f"ret_{L}d_spyInv"] = spy_strat
        row[f"ret_{L}d_diff"] = diff
    return row


def summarize(df: pd.DataFrame, lags: List[int]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    summary: Dict[str, Any] = {}
    means = {
        "equal_weighted": {"stock": {}, "diff": {}},
        "mention_weighted": {"stock": {}, "diff": {}},
    }

    def ew_stats(col: str) -> Dict[str, Any]:
        vals = df[col].dropna().to_numpy()
        n = len(vals)
        if n == 0:
            return {"n": 0, "mean": float("nan"), "std": float("nan"),
                    "t": np.nan, "p": np.nan, "sig95": False, "sig99": False}
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
        return {"n": int(n), "mean": mean, "std": std, **t_test(mean, std, n)}

    def mw_mean(col: str) -> float:
        sub = df[["mentions", col]].dropna()
        if sub.empty:
            return float("nan")
        w, x = sub["mentions"].astype(float).values, sub[col].astype(float).values
        return float(np.sum(w * x) / np.sum(w)) if w.sum() > 0 else float("nan")

    for L in lags:
        summary[f"ret_{L}d_stock"] = ew_stats(f"ret_{L}d_stock")
        summary[f"ret_{L}d_diff"] = ew_stats(f"ret_{L}d_diff")
        means["equal_weighted"]["stock"][f"+{L}D"] = summary[f"ret_{L}d_stock"]["mean"]
        means["equal_weighted"]["diff"][f"+{L}D"] = summary[f"ret_{L}d_diff"]["mean"]
        means["mention_weighted"]["stock"][f"+{L}D"] = mw_mean(f"ret_{L}d_stock")
        means["mention_weighted"]["diff"][f"+{L}D"] = mw_mean(f"ret_{L}d_diff")

    return summary, means


def print_trade_table(df: pd.DataFrame, lags: List[int], model_name: str, mode: str) -> None:
    print(f"\n[{model_name}] {mode}-mode trades (stock / spy_inv / diff):")
    header = (f"{'date':<12}{'ticker':<8}{'signal':<8}{'mentions':>9}  " if mode == "daily"
              else f"{'ticker':<8}{'signal':<8}{'mentions':>9}  ")
    for L in lags:
        header += f"+{L}d stk".ljust(11) + f"+{L}d spyInv".ljust(13) + f"+{L}d diff".ljust(12)
    print(header)
    print("-" * len(header))

    def pct(x):
        return f"{x * 100:.2f}%" if isinstance(x, (int, float)) and not math.isnan(x) else "N/A"

    for _, r in df.iterrows():
        cells = []
        for L in lags:
            cells += [pct(r.get(f"ret_{L}d_stock")).ljust(11),
                      pct(r.get(f"ret_{L}d_spyInv")).ljust(13),
                      pct(r.get(f"ret_{L}d_diff")).ljust(12)]
        prefix = (f"{r['date']:<12}{r['ticker']:<8}{r['signal']:<8}{int(r['mentions']):>9}  "
                  if mode == "daily"
                  else f"{r['ticker']:<8}{r['signal']:<8}{int(r['mentions']):>9}  ")
        print(prefix + "".join(cells))


def print_portfolio_stats(summary, means, lags, model_name):
    print(f"\n[{model_name}] portfolio summary (equal weighted, two-sided t-test vs 0):")
    for L in lags:
        for leg_key, leg_label in [(f"ret_{L}d_stock", "stock"), (f"ret_{L}d_diff", "diff ")]:
            s = summary[leg_key]
            m = s["mean"]
            m_pct = (m * 100) if (isinstance(m, float) and not math.isnan(m)) else float("nan")
            print(f"  {leg_label} +{L}d | n={s['n']:<3} mean={m_pct:>6.2f}% "
                  f"t={s['t']:.2f} p={s['p']:.4f} sig95={s['sig95']} sig99={s['sig99']}")

    print(f"\n[{model_name}] portfolio means (equal weighted vs mention frequency weighted):")
    def pct(x): return f"{x * 100:.2f}%" if isinstance(x, float) and not math.isnan(x) else "N/A"
    for L in lags:
        eq_s = means["equal_weighted"]["stock"][f"+{L}D"]
        eq_d = means["equal_weighted"]["diff"][f"+{L}D"]
        mw_s = means["mention_weighted"]["stock"][f"+{L}D"]
        mw_d = means["mention_weighted"]["diff"][f"+{L}D"]
        print(f"  +{L}d  stock  equal weighted={pct(eq_s):>8}   mention weighted={pct(mw_s):>8}   |   "
              f"diff  equal weighted={pct(eq_d):>8}   mention weighted={pct(mw_d):>8}")


def run_window_mode(posts, end_date, top_n, lags, spy, output_prefix, input_path,
                    models_meta, models=None):
    if models is None:
        models = list(MODELS)
    signals = aggregate_window(posts, top_n=top_n, models=models)
    for m in models:
        print(f"[{m}] signals: {len(signals[m])}")

    universe = set()
    for m in models:
        universe |= {s["ticker"] for s in signals[m]}
    universe.add(spy)

    px = (download_prices(sorted(universe), earliest_entry=end_date, latest_entry=end_date)
          if universe else pd.DataFrame())

    for model_name in models:
        rows = signals[model_name]
        priced = [price_trade(r, end_date, px, spy, lags) for r in rows]
        df = pd.DataFrame(priced)

        if df.empty:
            print(f"[{model_name}] no buy/short signals generated.")
            summary, means = {}, {}
        else:
            print_trade_table(df, lags, model_name, mode="window")
            summary, means = summarize(df, lags)
            print_portfolio_stats(summary, means, lags, model_name)

        out = {
            "meta": {
                "mode": "window",
                "source": input_path,
                "end_date": end_date.isoformat(),
                "top_n": top_n,
                "lags": lags,
                "benchmark_inverse": spy,
                "model": model_name,
                "underlying_model_name": models_meta.get(model_name, model_name),
            },
            "per_trade": priced,
            "summary_equal_weighted_ttest": summary,
            "portfolio_means": means,
        }
        out = _clean_nans(out)
        out_file = f"{output_prefix}_{model_name}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=_json_default)
        print(f"\n[{model_name}] wrote results to {out_file}")


def run_daily_mode(posts, top_k_per_day, lags, spy, output_prefix, input_path,
                   models_meta, models=None):
    if models is None:
        models = list(MODELS)
    signals = aggregate_daily(posts, top_k_per_day=top_k_per_day, models=models)
    for m in models:
        print(f"[{m}] signals: {len(signals[m])}")

    universe = set()
    all_dates: List[str] = []
    for m in models:
        for s in signals[m]:
            universe.add(s["ticker"])
            all_dates.append(s["date"])
    if not all_dates:
        for m in models:
            print(f"[{m}] no daily signals generated.")
        return
    universe.add(spy)
    earliest = pd.to_datetime(min(all_dates)).date()
    latest = pd.to_datetime(max(all_dates)).date()

    px = download_prices(sorted(universe), earliest_entry=earliest, latest_entry=latest)

    for model_name in models:
        rows = signals[model_name]
        priced = [price_trade(r, pd.to_datetime(r["date"]).date(), px, spy, lags)
                  for r in rows]
        df = pd.DataFrame(priced)
        if not df.empty:
            df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

        if df.empty:
            print(f"[{model_name}] no daily signals generated.")
            summary, means = {}, {}
        else:
            print_trade_table(df, lags, model_name, mode="daily")
            summary, means = summarize(df, lags)
            print_portfolio_stats(summary, means, lags, model_name)

        out = {
            "meta": {
                "mode": "daily",
                "source": input_path,
                "top_k_per_day": top_k_per_day,
                "lags": lags,
                "benchmark_inverse": spy,
                "model": model_name,
                "underlying_model_name": models_meta.get(model_name, model_name),
            },
            "per_trade": priced,
            "summary_equal_weighted_ttest": summary,
            "portfolio_means": means,
        }
        out = _clean_nans(out)
        out_file = f"{output_prefix}_{model_name}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=_json_default)
        print(f"\n[{model_name}] wrote results to {out_file}")


def _load_sentiment(input_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    posts = data.get("posts", [])
    meta = data.get("meta", {})
    models = meta.get("models", {"finbert": "ProsusAI/finbert", "modernbert": "unknown"})
    end_date = meta.get("end_date")
    return posts, models, end_date


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="3_post_sentiment_all4.json")
    ap.add_argument("--mode", choices=["window", "daily"], default="window")
    ap.add_argument("--output-prefix", default="4_backtest")
    ap.add_argument("--lags", nargs="+", type=int, default=[1, 7])
    ap.add_argument("--spy", default="SPY")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--end-date", default=None,
                    help="window-mode entry date; defaults to last post date")
    args = ap.parse_args()

    posts, models_meta, meta_end = _load_sentiment(args.input)
    if not posts:
        print("no posts in input; nothing to backtest.")
        return

    models = _discover_models(posts)
    if not models:
        print("no classifier scores found on posts; nothing to backtest.")
        return
    print(f"[models] found: {', '.join(models)}")

    if args.mode == "window":
        end_date_str = args.end_date or meta_end or max(p["date"] for p in posts)
        end_date = pd.to_datetime(end_date_str).date()
        run_window_mode(
            posts=posts, end_date=end_date, top_n=args.top_n, lags=args.lags,
            spy=args.spy, output_prefix=args.output_prefix, input_path=args.input,
            models_meta=models_meta, models=models,
        )
    else:
        run_daily_mode(
            posts=posts, top_k_per_day=args.top_k, lags=args.lags, spy=args.spy,
            output_prefix=args.output_prefix, input_path=args.input,
            models_meta=models_meta, models=models,
        )


if __name__ == "__main__":
    main()
