import os, json, time, praw
from datetime import datetime

# --- Reddit API Setup ---
reddit = praw.Reddit(
    client_id="2iBHw3CHOrg3kDxQFT2yRg",
    client_secret="U8EfIEGjzEb1-rg9mHog5vwuqOExjA",
    user_agent="wsb-scraper/1.0 (by u/nchou)"
)

sub = reddit.subreddit("wallstreetbets")

# --- Config ---
STATUS_INTERVAL = 10  # Print status every 10 posts

start_time = time.time()
count = 0

with open("1_wsb_posts.jsonl", "w", encoding="utf-8") as f:
    for submission in sub.new(limit=1000):
        data = {
            "id": submission.id,
            "created_utc": int(submission.created_utc),
            "created_date": datetime.utcfromtimestamp(submission.created_utc).strftime('%Y-%m-%d %H:%M:%S'),
            "title": submission.title or "",
            "selftext": submission.selftext or "",
            "flair": submission.link_flair_text,
            "score": submission.score,
            "num_comments": submission.num_comments,
            "url": submission.url,
            "author": str(submission.author) if submission.author else "[deleted]"
        }

        f.write(json.dumps(data, ensure_ascii=False) + "\n")
        count += 1

        if count % STATUS_INTERVAL == 0:
            elapsed = time.time() - start_time
            rate = count / elapsed if elapsed > 0 else 0
            print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] Saved {count} posts | {rate:.2f} posts/sec")

        time.sleep(0.15)

elapsed_total = time.time() - start_time
print(f"\n✅ Done! Saved {count} posts total in {elapsed_total/60:.2f} minutes.")
