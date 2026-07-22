import argparse
import json
import math
from collections import Counter

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TextClassificationPipeline, Trainer, TrainingArguments)


LABEL_LIST = ["negative", "neutral", "positive"]
LABEL_TO_ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID_TO_LABEL = {i: l for l, i in LABEL_TO_ID.items()}


# from Makrechi 2013
def forward_return(series: pd.Series, ref_date: pd.Timestamp, horizon: int) -> float:
    if series is None or series.empty:
        return float("nan")
    mask = series.index.normalize() >= ref_date.normalize()
    if not mask.any():
        return float("nan")
    entry_ts = series.index[mask][0]
    entry_pos = series.index.get_loc(entry_ts)
    if entry_pos + horizon >= len(series):
        return float("nan")
    p0 = float(series.iloc[entry_pos])
    p1 = float(series.iloc[entry_pos + horizon])
    if p0 <= 0 or math.isnan(p1):
        return float("nan")
    return p1 / p0 - 1.0


def label_from_return(r: float, pos_t: float, neg_t: float) -> str:
    if math.isnan(r):
        return "drop"
    if r >= pos_t:
        return "positive"
    if r <= neg_t:
        return "negative"
    return "neutral"


def build_labels(posts, tickers, horizon, pos_t, neg_t):
    start = (pd.to_datetime(min(p["date"] for p in posts)) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    end = (pd.to_datetime(max(p["date"] for p in posts)) + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    print(f"[prices] downloading {sorted(tickers)} from {start} to {end}")
    px = yf.download(sorted(tickers), start=start, end=end,
                     auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(name=list(tickers)[0])

    labeled = []
    dropped = 0
    for p in posts:
        tk = p["tickers"][0]
        r = forward_return(px.get(tk), pd.Timestamp(p["date"]), horizon)
        lbl = label_from_return(r, pos_t, neg_t)
        if lbl == "drop":
            dropped += 1
            continue
        labeled.append({
            "id": p["id"],
            "date": p["date"],
            "text": p["text"],
            "ticker": tk,
            "fwd_return": r,
            "label": lbl,
        })
    print(f"[label] {len(labeled)} labeled, {dropped} dropped (no future prices)")
    dist = Counter(r["label"] for r in labeled)
    print(f"[label] distribution: {dict(dist)}")
    return labeled


def temporal_splits(labeled, train_frac, val_frac):
    labeled = sorted(labeled, key=lambda r: r["date"])
    n = len(labeled)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return labeled[:n_train], labeled[n_train:n_train + n_val], labeled[n_train + n_val:]


class PostDataset(Dataset):
    def __init__(self, records, tokenizer, max_length=256):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        enc = self.tokenizer(r["text"], truncation=True, max_length=self.max_length,
                             padding="max_length", return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(LABEL_TO_ID[r["label"]], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="macro",
                                                       zero_division=0)
    return {"accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1}


def detailed_report(preds, labels):
    acc = accuracy_score(labels, preds)
    prec, rec, f1, support = precision_recall_fscore_support(
        labels, preds, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
    return {
        "accuracy": float(acc),
        "per_class": {
            LABEL_LIST[i]: {"precision": float(prec[i]), "recall": float(rec[i]),
                            "f1": float(f1[i]), "support": int(support[i])}
            for i in range(3)
        },
        "macro": {"precision": float(np.mean(prec)), "recall": float(np.mean(rec)),
                  "f1": float(np.mean(f1))},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": LABEL_LIST,
    }


def finetune(train, val, test, base_model, output_dir, epochs, batch_size, lr, max_length):
    print(f"[model] loading base: {base_model}")
    tok = AutoTokenizer.from_pretrained(base_model)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=3,
        id2label=ID_TO_LABEL, label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
    )

    train_ds = PostDataset(train, tok, max_length)
    val_ds = PostDataset(val, tok, max_length)
    test_ds = PostDataset(test, tok, max_length)

    args_tr = TrainingArguments(
        output_dir=output_dir, num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1_macro",
        greater_is_better=True, save_total_limit=1,
        logging_steps=20, report_to="none",
    )

    trainer = Trainer(model=mdl, args=args_tr,
                      train_dataset=train_ds, eval_dataset=val_ds,
                      compute_metrics=compute_metrics)
    print("[train] starting fine-tune...")
    trainer.train()

    val_preds = np.argmax(trainer.predict(val_ds).predictions, axis=-1)
    val_labels = trainer.predict(val_ds).label_ids
    val_report = detailed_report(val_preds, val_labels)

    test_preds = np.argmax(trainer.predict(test_ds).predictions, axis=-1)
    test_labels = trainer.predict(test_ds).label_ids
    test_report = detailed_report(test_preds, test_labels)

    print(f"[eval] val  accuracy: {val_report['accuracy']:.4f}  f1_macro: {val_report['macro']['f1']:.4f}")
    print(f"[eval] test accuracy: {test_report['accuracy']:.4f}  f1_macro: {test_report['macro']['f1']:.4f}")
    print(f"[eval] test confusion matrix (rows=true, cols=pred, order={LABEL_LIST}):")
    for row in test_report["confusion_matrix"]:
        print(f"    {row}")

    print(f"[save] writing model to {output_dir}")
    trainer.save_model(output_dir)
    tok.save_pretrained(output_dir)
    return val_report, test_report


def score_all_posts(model_dir, posts, device, batch_size):
    from tqdm import tqdm
    print(f"[score] loading tuned model from {model_dir}")
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    pipe = TextClassificationPipeline(
        model=mdl, tokenizer=tok, framework="pt", device=device,
        truncation=True, max_length=512, batch_size=batch_size,
        function_to_apply="softmax", top_k=None,
    )

    texts = [p["text"] for p in posts]
    out = []
    with torch.no_grad():
        for start in tqdm(range(0, len(texts), batch_size),
                          desc="  scoring", unit="batch"):
            preds = pipe(texts[start:start + batch_size])
            for scores in preds:
                probs = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
                for s in scores:
                    k = s["label"].lower()
                    if "pos" in k:
                        probs["positive"] += float(s["score"])
                    elif "neg" in k:
                        probs["negative"] += float(s["score"])
                    else:
                        probs["neutral"] += float(s["score"])
                total = sum(probs.values())
                if total > 0:
                    probs = {k: v / total for k, v in probs.items()}
                out.append(probs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-sentiment", default="2_post_sentiment.json",
                    help="module 2 output: posts with 3 classifier scores")
    ap.add_argument("--output-sentiment", default="3_post_sentiment_all4.json",
                    help="output: posts with 4 classifier scores")
    ap.add_argument("--model-dir", default="3_finbert_tuned",
                    help="where to save the fine-tuned model")
    ap.add_argument("--report", default="3_finetune_report.json")
    ap.add_argument("--base-model", default="ProsusAI/finbert")
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--pos-threshold", type=float, default=0.01)
    ap.add_argument("--neg-threshold", type=float, default=-0.01)
    ap.add_argument("--train-frac", type=float, default=0.60)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    with open(args.input_sentiment, "r", encoding="utf-8") as f:
        m2 = json.load(f)
    posts = m2["posts"]
    print(f"[load] {len(posts)} posts from {args.input_sentiment}")

    texts_by_id = {}
    with open("1_wsb_posts.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            texts_by_id[r.get("id", "")] = r.get("text", "").strip()

    for p in posts:
        p["text"] = texts_by_id.get(p["id"], "")

    tickers = sorted({t for p in posts for t in p["tickers"]})

    labeled = build_labels([p for p in posts if p["text"]], tickers,
                           args.horizon, args.pos_threshold, args.neg_threshold)
    if not labeled:
        print("no labeled posts; aborting.")
        return

    train, val, test = temporal_splits(labeled, args.train_frac, args.val_frac)
    print(f"[split] train={len(train)} val={len(val)} test={len(test)}")
    if train:
        print(f"[split] train window: {train[0]['date']} .. {train[-1]['date']}")
    if val:
        print(f"[split] val window:   {val[0]['date']} .. {val[-1]['date']}")
    if test:
        print(f"[split] test window:  {test[0]['date']} .. {test[-1]['date']}")
    
    val_report, test_report = finetune(
        train, val, test,
        args.base_model, args.model_dir,
        args.epochs, args.batch_size, args.learning_rate, args.max_length,
    )

    device = int(args.device) if args.device is not None else None
    tuned_scores = score_all_posts(args.model_dir, posts, device, args.batch_size)

    for p, probs in zip(posts, tuned_scores):
        p.pop("text", None)
        p["finbert_tuned"] = {k: round(v, 6) for k, v in probs.items()}

    out = dict(m2)
    out["posts"] = posts
    out["meta"] = dict(m2.get("meta", {}))
    out["meta"]["models"] = dict(out["meta"].get("models", {}))
    out["meta"]["models"]["finbert_tuned"] = args.model_dir

    with open(args.output_sentiment, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nwrote 4-classifier sentiment file -> {args.output_sentiment}")

    report = {
        "base_model": args.base_model,
        "hyperparameters": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "max_length": args.max_length,
            "horizon_trading_days": args.horizon,
            "pos_threshold": args.pos_threshold,
            "neg_threshold": args.neg_threshold,
        },
        "data_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "validation": val_report,
        "test": test_report,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"wrote finetune report -> {args.report}")


if __name__ == "__main__":
    main()
