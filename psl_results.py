"""Verify and summarize three-fold PSL recognition artifacts."""
import hashlib
import json
import math
import random
from collections import defaultdict
from statistics import mean

from psl_folds import COUNTS, FOLDS, SPLITS, edits, one, read_csv, write_csv, write_json


def score(rows):
    keys = ("substitutions", "deletions", "insertions", "reference_glosses", "exact")
    totals = {key: sum(row[key] for row in rows) for key in keys}
    totals["takes"] = len(rows)
    totals["wer_percent"] = 100 * sum(totals[key] for key in keys[:3]) / totals["reference_glosses"]
    totals["exact_percent"] = 100 * totals["exact"] / len(rows)
    totals["empty_predictions"] = sum(not row["prediction"].split() for row in rows)
    return totals


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_rows(folder, manifest, fold, split):
    filename = "dev_predictions_best.csv" if split == "dev" else "test_predictions.csv"
    expected = {row["take_id"]: row for row in manifest if row["split"] == split}
    seen = set()
    rows = []
    for row in read_csv(folder / filename):
        take = row["take_id"]
        if take in seen or take not in expected:
            raise ValueError(f"Fold {fold} {split}: duplicate or unexpected take {take}")
        seen.add(take)
        source = expected[take]
        ref, hyp = row["reference"].split(), row["prediction"].split()
        if row["signer_id"] != source["signer_id"] or ref != source["gloss"].split():
            raise ValueError(f"Fold {fold} {split}: signer or reference mismatch for {take}")
        s, d, i = edits(ref, hyp)
        metrics = dict(substitutions=s, deletions=d, insertions=i,
                       reference_glosses=len(ref), exact=int(ref == hyp))
        if any(int(row[key]) != value for key, value in metrics.items()):
            raise ValueError(f"Fold {fold} {split}: saved edits disagree for {take}")
        rows.append(dict(fold=fold, split=split, take_id=take, signer_id=source["signer_id"],
                         sentence_id=source["sentence_id"], num_frames=int(source["num_frames"]),
                         reference=row["reference"], prediction=row["prediction"], status="scored",
                         **metrics))
    if seen != expected.keys():
        raise ValueError(f"Fold {fold} {split}: missing {len(expected.keys() - seen)} predictions")
    return rows


def grouped_scores(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return [{key: value, **score(group)} for value, group in sorted(groups.items())]


def signer_bootstrap(rows, repeats=2000):
    groups = grouped_scores(rows, "signer_id")
    rng = random.Random(42)
    samples = []
    for _ in range(repeats):
        draw = rng.choices(groups, k=len(groups))
        numerator = sum(sum(row[key] for key in ("substitutions", "deletions", "insertions"))
                        for row in draw)
        samples.append(100 * numerator / sum(row["reference_glosses"] for row in draw))
    samples.sort()
    return [samples[int((repeats - 1) * q)] for q in (0.025, 0.975)]


def collect(inputs, output, *, run_stage="continuation", expected_epochs=30):
    output.mkdir(parents=True, exist_ok=True)
    folders = {}
    manifests = {}
    for fold in range(3):
        folders[fold] = one(path.parent for path in inputs.rglob("test_metrics.json")
                            if path.parent.name == f"mslr_fold_{fold}_{run_stage}")
        manifests[fold] = one(path for path in inputs.rglob("manifest.csv")
                              if path.parent.name == f"fold_{fold}"
                              and (path.parent / "mapping.json").is_file())

    all_rows, fold_rows, signer_rows, history_rows, examples = [], [], [], [], []
    for fold, folder in folders.items():
        record = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
        config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
        if record["fold"] != fold or config["fold"] != fold or config["manifest_sha256"] != sha256(manifests[fold]):
            raise ValueError(f"Fold {fold}: run identity or manifest mismatch")
        if [epoch["epoch"] for epoch in history] != list(range(1, expected_epochs + 1)):
            raise ValueError(f"Fold {fold}: expected epochs 1–{expected_epochs}")
        selected = min(history, key=lambda epoch: epoch["dev"]["wer_percent"])
        if selected["epoch"] != record["selected_epoch"]:
            raise ValueError(f"Fold {fold}: checkpoint is not the first minimum dev WER")
        manifest = read_csv(manifests[fold])
        expected = {f"signer{s:02d}": split for split, signers in zip(SPLITS, FOLDS[fold]) for s in signers}
        assert all(expected[row["signer_id"]] == row["split"] for row in manifest)
        assert tuple(sum(row["split"] == split for row in manifest) for split in SPLITS) == COUNTS[fold]
        assert len({row["take_id"] for row in manifest}) == len(manifest)

        best = folder / "best.pt"
        identity = dict(source_commit=config["source_commit"], seed=config["seed"],
                        learning_rate=config["lr"], decoder="CTC greedy",
                        manifest_sha256=config["manifest_sha256"],
                        checkpoint_sha256=sha256(best) if best.is_file() else None,
                        checkpoint_bytes=best.stat().st_size if best.is_file() else None,
                        selected_epoch=selected["epoch"], completed_epochs=len(history),
                        trainable_parameters=config.get("trainable_parameters"),
                        total_parameters=config.get("total_parameters"),
                        training_takes=config["counts"]["train"],
                        selected_optimizer_steps=config["counts"]["train"] * selected["epoch"],
                        completed_optimizer_steps=config["counts"]["train"] * len(history),
                        training_exclusions=len(config["training_ctc_exclusions"]),
                        total_epoch_seconds=(sum(row["epoch_seconds"] for row in history)
                                             if all("epoch_seconds" in row for row in history) else None))
        for epoch in history:
            history_rows.append(dict(fold=fold, epoch=epoch["epoch"],
                                     train_mean_ctc_loss=epoch["train_mean_ctc_loss"],
                                     dev_wer_percent=epoch["dev"]["wer_percent"],
                                     dev_exact_percent=100 * epoch["dev"]["exact"] / epoch["dev"]["takes"],
                                     epoch_seconds=epoch.get("epoch_seconds")))
        for split in ("dev", "test"):
            rows = verified_rows(folder, manifest, fold, split)
            totals = score(rows)
            if any(not math.isclose(totals[key], record[split][key]) for key in (
                "wer_percent", "takes", "substitutions", "deletions", "insertions",
                "reference_glosses", "exact"
            )):
                raise ValueError(f"Fold {fold} {split}: aggregate metrics disagree")
            if split == "dev" and not math.isclose(totals["wer_percent"], selected["dev"]["wer_percent"]):
                raise ValueError(f"Fold {fold}: selected epoch metrics disagree")
            fold_rows.append(dict(fold=fold, split=split, **identity, **totals, intended=len(rows),
                                  scored=len(rows), failed=0, excluded=0, coverage_percent=100.0,
                                  mean_ctc_loss=record[split].get("mean_ctc_loss"),
                                  ctc_loss_takes=record[split].get("ctc_loss_takes")))
            signer_rows.extend(dict(fold=fold, split=split, **entry)
                               for entry in grouped_scores(rows, "signer_id"))
            all_rows.extend(rows)
            if split == "test":
                for category, pool in (
                    ("exact", [row for row in rows if row["exact"]]),
                    ("empty", [row for row in rows if not row["prediction"].split()]),
                    ("high_edit", sorted(rows, key=lambda row: -sum(row[k] for k in (
                        "substitutions", "deletions", "insertions"
                    ))) if any(not row["exact"] for row in rows) else []),
                ):
                    examples.extend(dict(category=category, **row) for row in pool[:3])

    aggregate = {}
    for split in ("dev", "test"):
        rows = [row for row in all_rows if row["split"] == split]
        if len({row["take_id"] for row in rows}) != len(rows):
            raise ValueError(f"Repeated holdout take across folds in {split}")
        fold_scores = [row for row in fold_rows if row["split"] == split]
        aggregate[split] = {
            "pooled": score(rows),
            "mean_fold_wer_percent": mean(row["wer_percent"] for row in fold_scores),
            "mean_signer_wer_percent": mean(row["wer_percent"] for row in grouped_scores(rows, "signer_id")),
            "signer_bootstrap_95_percent_interval": signer_bootstrap(rows),
        }
    all_rows.sort(key=lambda row: (row["fold"], row["split"], row["take_id"]))
    write_csv(output / "fold_metrics.csv", fold_rows)
    write_csv(output / "signer_metrics.csv", signer_rows)
    write_csv(output / "clip_scores.csv", all_rows)
    write_csv(output / "training_history.csv", history_rows)
    if examples:
        write_csv(output / "qualitative_examples.csv", examples)
    efficiency = {
        str(fold): json.loads((folder / "efficiency.json").read_text(encoding="utf-8"))
        for fold, folder in folders.items() if (folder / "efficiency.json").exists()
    }
    summary = dict(aggregate=aggregate, folds=fold_rows, efficiency=efficiency,
                   urdu_retrieval=None, cross_model_matched_step_results=None)
    write_json(output / "results.json", summary)
    return summary
