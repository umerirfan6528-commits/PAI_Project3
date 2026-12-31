"""Tune a PyTorch rating regressor, track it in MLflow and export the web demo."""

import argparse
import csv
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow
import mlflow.pytorch
from mlflow.models import infer_signature
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import torch
from torch import nn

from data import load_reviews, locate_csv
from features import extract, rules, FEATURES

ROOT = Path(__file__).resolve().parent
SEED = 42
BATCH = 64
EPOCHS = 18
PATIENCE = 4
GRID = list(product([32, 64], [0.001, 0.003], [0.15, 0.4]))
TONE_SCALE = 0.80
EXPERIMENT = "Project 3 - TMDB rating prediction v2"


def prepare(texts, ratings):
    # 70% for fitting, 15% for model selection and 15% for one final evaluation.
    pool, test = train_test_split(np.arange(len(texts)), test_size=0.15, random_state=SEED)
    train, val = train_test_split(pool, test_size=0.15 / 0.85, random_state=SEED)
    # Fixed language rules use no ratings or corpus statistics.
    documents, tone = zip(*(extract(text) for text in texts))
    tone = np.asarray(tone, dtype=np.float32) * TONE_SCALE
    vec = TfidfVectorizer(lowercase=False, ngram_range=(1, 2), min_df=3, max_features=5000,
                          sublinear_tf=True, dtype=np.float32)
    vec.fit([documents[i] for i in train])  # Vocabulary and IDF use training data only.

    def tensors(indices):
        tfidf = vec.transform([documents[i] for i in indices]).toarray()
        matrix = np.concatenate([tfidf, tone[indices]], axis=1)
        return torch.from_numpy(matrix), torch.tensor([ratings[i] for i in indices], dtype=torch.float32)

    return vec, tensors(train), tensors(val), tensors(test)


def scores(pred, actual):
    errors = (pred - actual).abs()
    return {"mae": errors.mean().item(), "rmse": errors.square().mean().sqrt().item(),
            "within_one": (errors <= 1).float().mean().item()}


def fit_trial(train, val, width, lr, dropout):
    x, y = train
    vx, vy = val
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(width, 1), nn.Hardtanh(0, 10))
    nn.init.constant_(model[3].bias, y.mean().item())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = nn.MSELoss()
    history, epochs, best_mae = [], [], float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for batch in torch.randperm(len(y), generator=rng).split(BATCH):
            optimizer.zero_grad()
            loss = loss_fn(model(x[batch]).squeeze(1), y[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)

        model.eval()
        with torch.no_grad():
            metrics = scores(model(vx).squeeze(1), vy)
        snapshot = {"train_mse": total_loss / len(y), "val_mae": metrics["mae"],
                    "val_rmse": metrics["rmse"], "val_within_one": metrics["within_one"]}
        mlflow.log_metrics(snapshot, step=epoch)
        epochs.append({"epoch": epoch, **snapshot})
        history.append(metrics["mae"])
        if metrics["mae"] < best_mae:
            best_mae, best_epoch = metrics["mae"], epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    mlflow.log_metrics({"best_val_mae": best_mae, "best_epoch": best_epoch, "epochs_run": epoch})
    return model.eval(), best_mae, best_epoch, history, epochs


def export_web(model, vec, report):
    # Plain Numeric weights let the browser run the same network without a server.
    def values(tensor):
        return tensor.detach().numpy().astype(float).round(8).tolist()

    payload = {"rules": rules(), "tone_scale": TONE_SCALE,
               "terms": vec.get_feature_names_out().tolist(),
               "idf": vec.idf_.astype(float).round(8).tolist(),
               "w1": values(model[0].weight), "b1": values(model[0].bias),
               "w2": values(model[3].weight[0]), "b2": model[3].bias.item(),
               "report": report}
    path = Path("public/tmdb_model.js")
    path.parent.mkdir(exist_ok=True)
    text = "window.REEL_MODEL=" + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";\n"
    path.with_suffix(".tmp").write_text(text, encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, help="TMDB export with review_text and rating columns")
    args = parser.parse_args()
    try:
        csv_path = locate_csv(args.csv)
        audit = {}
        texts, ratings = load_reviews(csv_path, stats=audit)
    except (OSError, csv.Error, ValueError) as exc:
        raise SystemExit(f"Dataset check failed. {exc}") from None
    os.chdir(ROOT)
    torch.set_num_threads(2)
    source = "TMDB reviews (Project 1)"
    print("Preparing", source, flush=True)
    vec, train, val, test = prepare(texts, ratings)
    sizes = {"train": len(train[1]), "validation": len(val[1]), "test": len(test[1])}
    print("Reviews:", sizes, flush=True)

    Path("tracking").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///tracking/tmdb.db")
    if not mlflow.get_experiment_by_name(EXPERIMENT):
        mlflow.create_experiment(EXPERIMENT, artifact_location="tracking/tmdb_artifacts")
    mlflow.set_experiment(EXPERIMENT)
    common = {"dataset": source, "table": "tmdb_reviews", "target": "rating",
              "scale": "0-10", **audit, "seed": SEED, "batch_size": BATCH,
              "max_epochs": EPOCHS,
              "patience": PATIENCE, "optimizer": "AdamW", "weight_decay": 0.01,
              "loss": "MSE", "activation": "ReLU", "features": train[0].shape[1],
              "tfidf_features": len(vec.idf_), "tone_features": len(FEATURES),
              "tone_scale": TONE_SCALE, "preprocessing": "phrases, negation, TF-IDF and tone",
              "ngrams": "1,2", "min_df": 3, "max_features": 5000, "sublinear_tf": True,
              "selection": "minimum validation MAE", **sizes}
    trials, epoch_rows = [], []
    winner = None
    with mlflow.start_run(run_name="Final model | " + source) as parent:
        mlflow.log_params(common)
        for i, (width, lr, dropout) in enumerate(GRID, 1):
            settings = {"hidden": width, "learning_rate": lr, "dropout": dropout}
            with mlflow.start_run(run_name=f"Trial {i:02d}", nested=True) as run:
                mlflow.log_params({**common, **settings})
                model, mae, epoch, history, epochs = fit_trial(train, val, width, lr, dropout)
                epoch_rows.extend({"trial": i, "run_id": run.info.run_id, **e} for e in epochs)
                row = {"trial": i, **settings, "epoch": epoch, "val_mae": mae,
                       "history": history, "run_id": run.info.run_id}
                print(f"Trial {i}/{len(GRID)}  validation MAE {mae:.4f}  epoch {epoch}", flush=True)
                if winner is None or mae < winner["val_mae"]:
                    best, winner = model, row
                trials.append(row)

        # Selection is over. The test labels were not used for tuning.
        tx, ty = test
        with torch.no_grad():
            pred = best(tx).squeeze(1)
        metrics = scores(pred, ty)
        median = train[1].median().item()
        baseline = scores(torch.full_like(ty, median), ty)
        within_count = int(((pred - ty).abs() <= 1).sum())
        mlflow.log_metrics({"test_within_one_count": within_count, "median_rating": median})
        mlflow.log_params({k: winner[k] for k in ("hidden", "learning_rate", "dropout", "trial", "epoch")})
        mlflow.set_tag("selected_run", winner["run_id"])
        mlflow.log_metrics({"test_" + k: v for k, v in metrics.items()})
        mlflow.log_metrics({"baseline_mae": baseline["mae"], "best_val_mae": winner["val_mae"]})
        example = tx[:1].numpy()
        signature = infer_signature(example, pred[:1].numpy().reshape(1, 1))
        logged = mlflow.pytorch.log_model(best, name="rating_net", signature=signature,
                                          pip_requirements=["torch==2.8.0", "mlflow==3.5.1", "numpy"])
        # Reload the actual MLflow artifact and verify it before exporting.
        saved = mlflow.pytorch.load_model(logged.model_uri, map_location="cpu").eval()
        with torch.no_grad():
            torch.testing.assert_close(saved(tx).squeeze(1), pred)
        mlflow.set_tag("reload_verified", "yes")
        report = {"source": source, "data": audit, "sizes": sizes, "winner": winner["trial"],
                  "trials": trials, "features": train[0].shape[1], "within_one_count": within_count,
                  "tfidf_features": len(vec.idf_), "tone_features": FEATURES, "tone_scale": TONE_SCALE,
                  "baseline_prediction": median,
                  "test": metrics, "baseline_mae": baseline["mae"], "run_id": parent.info.run_id,
                  "model_uri": logged.model_uri}
        mlflow.log_dict(report, "results.json")
        # Include numeric evaluation evidence without saving the private review text.
        Path("results").mkdir(exist_ok=True)
        with open("results/test_scores.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual", "prediction", "absolute_error"])
            for truth, estimate in zip(ty.tolist(), pred.tolist()):
                writer.writerow([truth, estimate, abs(truth - estimate)])
        with open("results/mlflow_epochs.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(epoch_rows[0]))
            writer.writeheader()
            writer.writerows(epoch_rows)
        mlflow.log_artifact("results/mlflow_epochs.csv")
        mlflow.log_artifact("results/test_scores.csv")
        mlflow.log_dict({"rules": rules(), "tone_scale": TONE_SCALE}, "tone_rules.json")
        mlflow.log_artifact("features.py", "code")
        mlflow.log_dict({"terms": vec.get_feature_names_out().tolist(), "idf": vec.idf_.tolist()},
                        "tfidf.json")
        mlflow.log_artifact("data.py", "code")
        mlflow.log_artifact("train.py", "code")
        export_web(saved, vec, report)
        Path("results/tmdb_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Best trial: {winner['trial']} at epoch {winner['epoch']}")
        print(f"Test MAE: {metrics['mae']:.4f} | RMSE: {metrics['rmse']:.4f} | "
              f"Within one point: {metrics['within_one']:.1%}")
        print(f"Median baseline MAE: {baseline['mae']:.4f}")
        print("Model reloaded successfully.", logged.model_uri)
        print("Open public/index.html to try the new model.")


if __name__ == "__main__":
    main()
