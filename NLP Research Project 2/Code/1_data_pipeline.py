import argparse
import json
import os
import re
import time
from datetime import datetime
from typing import List, Set

import praw

# EXTRA_BLACKLIST = {"ATH", "IPO", "LMAO", "OP", "TACO", "VIX", "LNG", "USD", "IRAN", "PE", "RIP", "COVID", "FUCK", "WTI", "OIL", "LLM", "CPI", "YTD", "QQQ"}
BLACKLIST: Set[str] = {
    "HTTPS", "HTTP", "WWW", "COM", "JPG", "PNG", "GIF", "HTML", "AMP", "PDF",
    "IMGUR", "REDDIT", "TIKTOK", "YOUTUBE", "DISCORD", "LINK", "SUB",
    "YOLO", "FOMO", "CEO", "CFO", "DD", "OTM", "ITM", "ATM", "IV", "USA",
    "WSB", "EDIT", "LOL", "GAIN", "LOSS", "TOS", "PDT", "PM", "AM",
    "ELON", "GOD", "MOON", "APE", "CALL", "PUT", "STONKS", "MEME",
    "AI", "US", "UK", "EU", "OK", "NO", "YES", "NEW", "OLD", "BIG", "TOP",
    "ALL", "NOW", "GET", "SET", "GO", "RUN", "MAKE", "TAKE", "SEE", "USE",
    "AND", "THE", "FOR", "FROM", "WILL", "CAN", "NOT", "BUT", "OR", "MY",
    "THIS", "THAT", "WITH", "THEY", "YOU", "YOUR", "ARE", "WAS", "WERE",
    "HAS", "HAVE", "DO", "DID", "TO", "OF", "IN", "ON", "AT", "BY", "AS",
    "IS", "IT", "ME", "WE", "UP", "OUT", "LIKE", "STILL", "YEAR", "STOCK",
    "CALLS", "POP", "BEST", "NEXT", "BACK", "REAL", "GOOD", "LONG", "HIGH",
    "MUCH", "VERY", "JUST", "MORE", "MOST", "SOME", "MANY", "BOTH", "EACH",
    "FEW", "OTHER", "ONLY", "OWN", "SAME", "SO", "THAN", "TOO", "WELL",
    "BE", "BEEN", "BEING", "HAVING", "HAD", "DOES", "DONE", "DOING",
    "WOULD", "SHOULD", "COULD", "OUGHT", "MAY", "MIGHT", "MUST", "NEED",
    "WANT", "SAID", "SAY", "THINK", "KNOW", "GIVE", "COME",
    "GOT", "GOING", "GONE", "WENT", "LOOK", "FIND", "FIRST", "LAST",
    "SPY", "GLD", "DOE", "TLDR", "GOLD", "EPS", "DR", "SPX", "FML", "ETF", "DCF", "ER",
    "WSJ", "EV", "AF", "FOMC", "SEC", "TSLL", "SLJ",
}

CASHTAG_RE = re.compile(r"\$([a-zA-Z]{1,5})\b", re.IGNORECASE)
UPPERCASE_TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")


def extract_tickers(text: str) -> List[str]:
    if not text:
        return []
    found = set()
    for m in CASHTAG_RE.finditer(text):
        t = m.group(1).upper()
        if t not in BLACKLIST:
            found.add(t)
    for m in UPPERCASE_TICKER_RE.finditer(text):
        t = m.group(1).upper()
        if t not in BLACKLIST:
            found.add(t)
    return sorted(found)


def build_reddit(client_id: str, client_secret: str, user_agent: str) -> praw.Reddit:
    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def scrape(
    reddit: praw.Reddit,
    output_path: str,
    limit: int = 1000,
    subreddit: str = "wallstreetbets",
    status_interval: int = 10,
    sleep_seconds: float = 0.15,
    require_tickers: bool = True,
    include_comments: bool = True,
    comment_more_limit: int = 0,
) -> int:
    sub = reddit.subreddit(subreddit)
    start_time = time.time()
    written = 0
    scanned = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for submission in sub.new(limit=limit):
            scanned += 1

            title = submission.title or ""
            selftext = submission.selftext or ""
            post_text = (title + " " + selftext).strip()
            post_tickers = extract_tickers(post_text)

            post_created_date = datetime.utcfromtimestamp(
                submission.created_utc
            ).strftime("%Y-%m-%d %H:%M:%S")

            if not require_tickers or post_tickers:
                record = {
                    "kind": "post",
                    "id": submission.id,
                    "submission_id": submission.id,
                    "created_utc": int(submission.created_utc),
                    "created_date": post_created_date,
                    "date": post_created_date[:10],
                    "title": title,
                    "selftext": selftext,
                    "text": post_text,
                    "flair": submission.link_flair_text,
                    "score": submission.score,
                    "num_comments": submission.num_comments,
                    "url": submission.url,
                    "author": str(submission.author) if submission.author else "[deleted]",
                    "tickers": post_tickers,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

            if include_comments:
                try:
                    submission.comments.replace_more(limit=comment_more_limit)
                    for comment in submission.comments.list():
                        body = getattr(comment, "body", "") or ""
                        body = body.strip()
                        if not body or body in ("[deleted]", "[removed]"):
                            continue
                        c_tickers = extract_tickers(body)
                        if require_tickers and not c_tickers:
                            continue

                        c_created = datetime.utcfromtimestamp(
                            comment.created_utc
                        ).strftime("%Y-%m-%d %H:%M:%S")

                        c_record = {
                            "kind": "comment",
                            "id": comment.id,
                            "submission_id": submission.id,
                            "parent_id": getattr(comment, "parent_id", None),
                            "created_utc": int(comment.created_utc),
                            "created_date": c_created,
                            "date": c_created[:10],
                            "text": body,
                            "score": getattr(comment, "score", 0),
                            "author": str(comment.author) if comment.author else "[deleted]",
                            "tickers": c_tickers,
                        }
                        f.write(json.dumps(c_record, ensure_ascii=False) + "\n")
                        written += 1
                except Exception as e:
                    print(f"[warn] comments failed on {submission.id}: {e}")

            if written and written % status_interval == 0:
                elapsed = time.time() - start_time
                rate = written / elapsed if elapsed > 0 else 0
                print(
                    f"[{datetime.utcnow().strftime('%H:%M:%S')}] "
                    f"wrote {written} / scanned {scanned} submissions | {rate:.2f} docs/sec"
                )

            time.sleep(sleep_seconds)

    elapsed_total = time.time() - start_time
    print(
        f"\nDone. Wrote {written} records (scanned {scanned} submissions) "
        f"in {elapsed_total / 60:.2f} min -> {output_path}"
    )
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="1_wsb_posts.jsonl")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--subreddit", default="wallstreetbets")
    ap.add_argument("--keep-empty", action="store_true")
    ap.add_argument("--no-comments", action="store_true")
    ap.add_argument("--comment-more-limit", type=int, default=0)
    ap.add_argument(
        "--client-id",
        default=os.environ.get("REDDIT_CLIENT_ID", "2iBHw3CHOrg3kDxQFT2yRg"),
    )
    ap.add_argument(
        "--client-secret",
        default=os.environ.get(
            "REDDIT_CLIENT_SECRET", "U8EfIEGjzEb1-rg9mHog5vwuqOExjA"
        ),
    )
    ap.add_argument(
        "--user-agent",
        default=os.environ.get("REDDIT_USER_AGENT", "wsb-scraper/1.0 (by u/nchou)"),
    )
    args = ap.parse_args()

    reddit = build_reddit(args.client_id, args.client_secret, args.user_agent)
    scrape(
        reddit,
        output_path=args.output,
        limit=args.limit,
        subreddit=args.subreddit,
        require_tickers=not args.keep_empty,
        include_comments=not args.no_comments,
        comment_more_limit=args.comment_more_limit,
    )


if __name__ == "__main__":
    main()
