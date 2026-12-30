"""Read a local CSV from Project 1's tmdb_reviews table, exported for Project 3."""

import argparse
import csv
import html
import math
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
csv.field_size_limit(16 * 1024 * 1024)


def locate_csv(path=None):
    """Use an explicit CSV, the project copy, or a local Windows file picker."""
    if path is not None:
        path = Path(path).expanduser().resolve()
        if path.is_file() and path.suffix.lower() == ".csv":
            return path
        raise ValueError("Choose a .csv file that exists on this laptop.")
    for name in ("tmdb_reviews(1).csv", "tmdb_reviews.csv", "reviews.csv", "data/tmdb_reviews.csv"):
        candidate = ROOT / name
        if candidate.is_file():
            return candidate
    if os.name == "nt":
        try:
            import tkinter as tk
            from tkinter.filedialog import askopenfilename
        except ImportError:
            pass
        else:
            root = tk.Tk()
            root.withdraw()
            try:
                selected = askopenfilename(
                    parent=root, title="Select the Supabase CSV from Project 1",
                    filetypes=[("Exported reviews", "*.csv")])
            finally:
                root.destroy()
            if selected:
                return Path(selected)
    raise ValueError("Save the Supabase export as tmdb_reviews.csv beside data.py, or use --csv PATH.")


def clean(text):
    """Keep this normalization consistent with tokenize in public/app.js."""
    text = html.unescape(text.lower()).replace("’", "'")
    text = re.sub(r"<[^>]*>|https?://\S+", " ", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\s*(?:/|out of)\s*(?:5|10)\b", " ", text)
    text = re.sub(r"\s+n\s*'t\b|n't\b", " not", text)
    return " ".join(re.findall("[a-z]{2,}", text))


def load_reviews(path=None, *, stats=None):
    path = locate_csv(path)
    reviews = {}
    expected = None
    raw = skipped = duplicates = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        text_key = next((k for k in ("review_text", "content", "text") if k in fields), None)
        if not text_key or "rating" not in fields:
            raise ValueError("Use export_reviews.sql. The CSV needs review_text and numeric rating.")
        for row in reader:
            raw += 1
            if "total_rows" in fields:
                try:
                    total = int(row["total_rows"])
                except (ValueError, TypeError):
                    raise ValueError("The total_rows column is damaged. Export the query again.") from None
                if expected is not None and total != expected:
                    raise ValueError("The export contains different row totals. Use a single export.")
                expected = total
            try:
                rating = float(row["rating"])
            except (TypeError, ValueError):
                skipped += 1
                continue
            text = clean(row[text_key] or "")
            if not text or not math.isfinite(rating) or not 0 <= rating <= 10:
                skipped += 1
                continue
            if text in reviews:
                duplicates += 1
                continue
            reviews[text] = rating  # Preserve the original 0-10 score.
    if expected is not None and raw != expected:
        raise ValueError(f"Incomplete export ({raw} of {expected} rows). Remove the dashboard row "
                         "limit, run the query again and export the full result.")
    if len(reviews) < 100:
        raise ValueError(f"Only {len(reviews)} usable reviews. Export all rows from tmdb_reviews.")
    if len(set(reviews.values())) < 2:
        raise ValueError("Expected different numeric ratings. Check the rating column.")
    if stats is not None:
        stats.update(csv_rows=raw, rejected=skipped, duplicates=duplicates,
                     cleaned_reviews=len(reviews), export_count_checked=expected is not None)
    print(f"TMDB rows read: {raw} | Invalid or empty: {skipped} | Repeated: {duplicates}")
    print(f"Usable reviews: {len(reviews)} | Rating range: "
          f"{min(reviews.values()):g} to {max(reviews.values()):g}", flush=True)
    return list(reviews), list(reviews.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the TMDB review export before training.")
    parser.add_argument("--csv", type=Path, help="A CSV exported from Supabase")
    args = parser.parse_args()
    try:
        load_reviews(args.csv)
    except (OSError, csv.Error, ValueError) as exc:
        raise SystemExit(f"Dataset check failed. {exc}") from None
    print("Dataset check passed. Run train.py to start the eight trials.")
