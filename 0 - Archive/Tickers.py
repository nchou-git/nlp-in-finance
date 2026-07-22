import json
import re
from collections import Counter

ticker_pattern = re.compile(r"\$[A-Z]{1,5}\b")  # matches $TSLA, $AAPL, etc.
ticker_counts = Counter()

with open("wsb_posts.jsonl", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        post = json.loads(line)
        text = f"{post.get('title', '')} {post.get('selftext', '')}"
        tickers = ticker_pattern.findall(text)
        ticker_counts.update(tickers)

top10 = ticker_counts.most_common(10)

print("📈 Top 10 Most Mentioned Tickers:")
for ticker, count in top10:
    print(f"{ticker}: {count}")
