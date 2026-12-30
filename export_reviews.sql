-- Read only. Select all matching rows in the dashboard before exporting CSV.
-- The last column lets data.py detect an incomplete download.
SELECT review_text, rating, COUNT(*) OVER () AS total_rows
FROM public.tmdb_reviews
WHERE review_text IS NOT NULL AND rating IS NOT NULL
ORDER BY review_id;
