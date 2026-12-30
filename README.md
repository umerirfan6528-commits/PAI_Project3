# ReelScore | Movie rating prediction with PyTorch and MLflow

ReelScore estimates the score out of 10 that a reviewer would give a movie. This regression project uses English review text and numeric ratings collected in Project 1 from TMDB. The web app runs the trained network in the browser.

## Try it

Open `public/index.html` in a browser. Keep the files inside `public` together. Paste a review, then click **Predict rating** or press Ctrl+Enter. Under **Experiments**, select a trial to inspect its validation error by epoch. The app works offline without a database connection or a Python installation.

Try these sentences separately to check how the model handles negation.

| Review | Estimated rating in this release |
| --- | ---: |
| The movie was good. | 6.6 |
| The movie was not good. | 4.8 |
| The movie was bad. | 4.0 |
| The movie was not bad. | 7.0 |

A score is an estimate of one person's opinion. Two reviewers can use similar words and give different ratings.

## What changed

The original network relied on TF-IDF word and word-pair weights. The revised model also uses nine numeric features derived from a small English opinion dictionary. This helps when a short review contains a phrase such as “waste of time” or “not very good”. The dictionary describes word strength. The neural network learns the final rating from the TMDB examples.

Both versions used the same CSV, cleaning procedure and review split. Each version selected its best trial and epoch using validation mean absolute error (MAE). The table compares those selected models on the same benchmark.

| Metric | Original | Revised |
| --- | ---: | ---: |
| Validation MAE | 1.2513 | **1.1664** |
| Test MAE, 449 reviews | 1.3308 | **1.2724** |
| Test RMSE | 1.7330 | **1.6304** |
| Test predictions within one point | 218 / 449 | **219 / 449** |
| Test MAE on the 84 reviews with up to 50 cleaned words | 1.8013 | **1.6162** |

The average test error fell by **4.4%**. The change in the share within one point was small, from 48.55% to 48.78%. The short-review comparison is exploratory. The same test set was used in the earlier project version, so this comparison does not measure performance on a fresh collection.

MAE is the average absolute difference between a prediction and the recorded score. For example, a prediction of 7.5 for a rating of 9 has an error of 1.5 points. RMSE gives larger errors more weight. A baseline that always predicts the training median of 7 has a test MAE of 1.8029.

## Data and training

The Project 1 Supabase export contained 2,997 rows. Three had no usable text after cleaning and two repeated a cleaned review. The remaining 2,992 ratings range from 0.5 to 10.

| Split | Reviews | Purpose |
| --- | ---: | --- |
| Training | 2,094 | Fit the vocabulary, IDF weights and network |
| Validation | 449 | Choose the trial and epoch |
| Test | 449 | Evaluate the selected checkpoint |

1. `data.py` checks the export count and ratings, normalizes contractions, strips links, HTML and common explicit score patterns, then removes duplicate cleaned text. The split uses seed 42.
2. `features.py` matches opinion phrases, handles nearby negation and modifiers, and removes common filler words from the term stream. It computes overall and strong opinion balance, positive and negative strength, strong positive and negative counts, opinion density, mixed opinions and the tone of the last three opinion expressions. These nine bounded features are multiplied by 0.8.
3. `train.py` fits TF-IDF on the training text only. It uses unigrams and bigrams with a minimum document frequency of three, sublinear term frequency and a maximum of 5,000 terms. The network receives 5,009 numeric inputs per review in this run.
4. A PyTorch linear layer feeds ReLU and dropout. A second linear layer predicts a single score, clipped to 0–10. AdamW minimizes mean squared error in batches of 64. Each trial has a limit of 18 epochs and stops after four epochs without validation improvement.
5. MLflow records each configuration, its training loss and validation metrics by epoch. The program restores the checkpoint with the lowest validation MAE, evaluates it on the test set, saves the final model and reloads it to verify the predictions. It exports the network weights, vocabulary, rules and report to `public/tmdb_model.js`.

| Trial | Hidden units | Learning rate | Dropout | Best epoch | Validation MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 32 | 0.001 | 15% | 10 | 1.1818 |
| 02 | 32 | 0.001 | 40% | 13 | 1.1800 |
| 03 | 32 | 0.003 | 15% | 4 | 1.1822 |
| **04** | **32** | **0.003** | **40%** | **5** | **1.1664** |
| 05 | 64 | 0.001 | 15% | 7 | 1.1777 |
| 06 | 64 | 0.001 | 40% | 8 | 1.1754 |
| 07 | 64 | 0.003 | 15% | 3 | 1.1772 |
| 08 | 64 | 0.003 | 40% | 4 | 1.1785 |

**Limitations.** Very short reviews, sarcasm and unfamiliar expressions remain challenging. The negation rule checks up to four earlier words and can miss complex sentences. The split is random by review. A movie or author could occur in multiple splits because the export omits their IDs.

## Open the included MLflow history on Windows

The full local ZIP contains `tracking/tmdb.db` and model artifacts. The GitHub package contains the app and exported results. To create a tracking database from a GitHub checkout, follow the training instructions below first.

If the existing Project 3 environment is in `PAI_Project3\.venv`, extract the full ZIP into `PAI_Project3`. Keep the new `TMDB_Improved` folder alongside `.venv`. Open PowerShell in `PAI_Project3` and run both lines.

```powershell
Set-Location .\TMDB_Improved
..\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///tracking/tmdb.db --host 127.0.0.1 --port 5002 --workers 1
```

Visit [MLflow on this laptop](http://127.0.0.1:5002) and select **Project 3 - TMDB rating prediction v2**. Keep the terminal open. Use Ctrl+C to stop the server.

- Expand **Final model | TMDB reviews (Project 1)**. Compare the eight child runs using `best_val_mae`, `hidden`, `learning_rate` and `dropout`.
- Open **Trial 04**. The lowest validation error occurred at epoch 5. Training stopped at epoch 9 and the program restored the epoch 5 weights.
- The parent run shows test scores, source code, TF-IDF vocabulary and tone rules. Open **rating_net** and select **Artifacts → data → model.pth** for the saved network. The network expects a matrix of numeric features. The website converts text into those features.

Start MLflow from the directory containing `train.py` so the relative artifact paths resolve correctly. If the dashboard is empty, check that you extracted the full ZIP and ran the command in that directory.

## Reproduce the experiment

The raw CSV stays private. Use the original 2,997-row export if you have it. A new export using `export_reviews.sql` in Supabase may contain different entries. The query returns `review_text`, `rating` and a row count for checking completeness. Avoid the earlier 100-row preview.

To retrain with the existing environment, stop MLflow and open PowerShell inside `TMDB_Improved`. Place the export beside `train.py` as `tmdb_reviews(1).csv`, use the Windows file picker, or pass `--csv "C:\path\to\reviews.csv"` to both commands.

```powershell
..\.venv\Scripts\python.exe data.py
..\.venv\Scripts\python.exe train.py
```

Retraining creates new MLflow runs and replaces the exported web weights and numeric results. Keep the original ZIP to restore this release. Results can vary slightly between computers.

On a new computer, use 64-bit Python 3.12. From the folder containing `train.py`, create the environment once.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

With this layout, start the training commands or MLflow with `.\.venv\Scripts\` in place of `..\.venv\Scripts\`.

## Project files and submission

- `results/tmdb_results.json` contains split sizes, all trial settings, validation curves, test metrics and MLflow identifiers.
- `results/mlflow_epochs.csv` contains the training MSE, validation MAE, RMSE and within-one fraction for each epoch. `results/test_scores.csv` contains numeric predictions, actual scores and absolute errors without review text.
- For GitHub, use the extracted contents of the GitHub package at the repository root. Keep the local `tracking` folder, personal CSV exports, credentials and `.venv` private.
- For a static website, serve the `public` directory. The included `vercel.json` sets that output directory. The browser needs only the static files.

## Course portal description

ReelScore predicts a movie reviewer's rating out of 10 from English text. We use 2,992 cleaned reviews from the TMDB collection in Project 1. A PyTorch neural network learns from TF-IDF and nine additional features that capture the tone of a review. We compare eight hyperparameter combinations using validation MAE. MLflow records parameters, metrics and the final model. The web app displays predictions and interactive experiment results.

## Credits

The data comes from the group's [TMDB](https://www.themoviedb.org/) review collection. This product uses the TMDB API but is not endorsed or certified by TMDB. The DM Sans license is in `public/FONT-LICENSE.txt`.
