"""Three-fold PSL training and evaluation for the released Signer-Invariant Conformer."""
import ast
import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

FOLDS = (
    ((2, 3, 4, 5, 7, 8, 10, 11), (1, 6), (9, 12)),
    ((1, 3, 4, 6, 9, 10, 11, 12), (2, 8), (5, 7)),
    ((1, 2, 5, 6, 7, 8, 9, 12), (3, 10), (4, 11)),
)
COUNTS = ((5523, 1360, 1450), (5480, 1474, 1379), (5663, 1363, 1307))
SPLITS = ("train", "dev", "test")
COMMIT = "e5165ce3115cd93d16762b2c0bd8a12aba31e4ca"
LR = 3e-5
SEED = 42
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def one(paths):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"Expected one matching input, found {paths}")
    return paths[0]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare(source, output):
    rows = read_csv(source)
    mapping = json.loads(source.with_name("conformer_pose_mapping.json").read_text(encoding="utf-8"))
    if len(rows) != 8333 or len({r["take_id"] for r in rows}) != len(rows):
        raise ValueError("Expected 8,333 unique takes in the original manifest")
    held_out = sorted(signer for _, dev, test in FOLDS for signer in (*dev, *test))
    assert held_out == list(range(1, 13))
    for fold, groups in enumerate(FOLDS):
        assignments = {
            f"signer{signer:02d}": split
            for split, signers in zip(SPLITS, groups) for signer in signers
        }
        assert len(assignments) == 12
        assigned = [{**row, "split": assignments[row["signer_id"]]} for row in rows]
        assert tuple(sum(row["split"] == split for row in assigned) for split in SPLITS) == COUNTS[fold]
        folder = output / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / "manifest.csv", assigned)
        write_json(folder / "mapping.json", mapping)
        print(f"Fold {fold}: {dict(zip(SPLITS, COUNTS[fold]))}")


def edits(ref, hyp):
    previous = [(0, 0, j) for j in range(len(hyp) + 1)]
    for i, a in enumerate(ref, 1):
        current = [(0, i, 0)]
        for j, b in enumerate(hyp, 1):
            s, d, n = previous[j - 1]
            if a == b:
                current.append((s, d, n))
                continue
            substitution = (s + 1, d, n)
            s, d, n = previous[j]
            deletion = (s, d + 1, n)
            s, d, n = current[-1]
            current.append(min((substitution, deletion, (s, d, n + 1)), key=sum))
        previous = current
    return previous[-1]


def run(fold, stage, repo, fold_dir=None, resume=None, evaluate_test=False, epochs=None):
    import numpy as np
    import torch
    from torch import nn

    if fold not in range(len(FOLDS)):
        raise ValueError(f"Unknown fold {fold}")
    if stage not in {"smoke", "initial", "continuation", "full"}:
        raise ValueError(f"Unknown stage {stage}")
    if stage == "full" and (type(epochs) is not int or not 35 <= epochs <= 40):
        raise ValueError("Set the full-run epoch budget to an integer from 35 to 40")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    shuffle = torch.Generator().manual_seed(SEED)

    if fold_dir is None:
        local = WORK / "mslr_psl_folds" / f"fold_{fold}" / "manifest.csv"
        fold_dir = local.parent if local.exists() else one(
            p for p in INPUT.rglob("manifest.csv")
            if p.parent.name == f"fold_{fold}" and (p.parent / "mapping.json").exists()
        ).parent
    manifest = fold_dir / "manifest.csv"
    rows = read_csv(manifest)
    expected = {
        f"signer{signer:02d}": split
        for split, signers in zip(SPLITS, FOLDS[fold]) for signer in signers
    }
    assert all(expected[row["signer_id"]] == row["split"] for row in rows)
    assert tuple(sum(row["split"] == split for row in rows) for split in SPLITS) == COUNTS[fold]
    sample = rows[0]["pose_relative_path"]
    pose_root = one(p for p in INPUT.rglob("psl") if (p / sample).is_file())
    mapping = json.loads((fold_dir / "mapping.json").read_text(encoding="utf-8"))
    groups = ("right_hand", "left_hand", "lips", "body")
    indices = mapping["landmark_indices"]
    assert mapping["group_order"] == list(groups) and mapping["input_width"] == 172
    assert [len(indices[group]) for group in groups] == [21, 21, 19, 25]

    partitions = {split: [row for row in rows if row["split"] == split] for split in SPLITS}
    skipped = []
    for row in partitions["train"]:
        tokens = row["gloss"].split()
        needed = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
        if not tokens or (int(row["num_frames"]) + 7) // 8 < needed:
            skipped.append(row["take_id"])
    partitions["train"] = [r for r in partitions["train"] if r["take_id"] not in set(skipped)]
    glosses = sorted({word for row in partitions["train"] for word in row["gloss"].split()})
    classes = ["<blank>", "<unk>", *glosses]
    assert len(classes) == len(set(classes))
    vocab = {word: i for i, word in enumerate(classes)}

    def features(row):
        raw = np.load(pose_root / row["pose_relative_path"], mmap_mode="r", allow_pickle=False)
        frames = int(row["num_frames"])
        if raw.shape != (frames, 1662) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid pose for {row['take_id']}")
        blocks = ((195, 258, 21, 3), (132, 195, 21, 3), (258, 1662, 468, 3), (0, 132, 33, 4))
        normalized = []
        for group, (start, end, joints, channels) in zip(groups, blocks):
            xy = raw[:, start:end].reshape(frames, joints, channels)[:, indices[group], :2]
            centered = xy - xy[:, :1]
            scale = np.abs(centered).max(axis=(1, 2), keepdims=True)
            normalized.append(np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0))
        return torch.from_numpy(np.concatenate(normalized, axis=1).reshape(1, frames, 172).astype("float32"))

    source = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{COMMIT}:Update_MSLR-2025/src/mamba_transformer.py"]
    ).decode("utf-8")
    names = {"PositionalEncoding", "ConformerBlock", "SOTA_CSLR"}
    definitions = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name in names]
    assert {node.name for node in definitions} == names
    scope = {"torch": torch, "nn": nn, "math": math}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "mamba_transformer.py", "exec"), scope)
    model = scope["SOTA_CSLR"](len(glosses), SimpleNamespace(HIDDEN_SIZE=512)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CTCLoss(blank=0)

    def forward(row, cached=None):
        clip = features(row) if cached is None else cached
        logits = model(clip.to(device))
        assert logits.shape == (1, (clip.shape[1] + 7) // 8, len(classes))
        return logits

    def update(row, cached=None):
        optimizer.zero_grad(set_to_none=True)
        logits = forward(row, cached)
        labels = [vocab[word] for word in row["gloss"].split()]
        loss = criterion(logits.float().log_softmax(-1).transpose(0, 1),
                         torch.tensor(labels, device=device), [logits.shape[1]], [len(labels)])
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite training loss: {row['take_id']}")
        loss.backward()
        optimizer.step()
        return value

    @torch.inference_mode()
    def evaluate(examples, cache=None, timings=None):
        model.eval()
        predictions = []
        ctc_losses = []
        for row in examples:
            clip = None if cache is None else cache[row["take_id"]]
            if timings is not None:
                clip = features(row)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
            logits = forward(row, clip)
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"Nonfinite predictions: {row['take_id']}")
            path = logits[0].argmax(-1).tolist()
            hyp = [classes[token] for i, token in enumerate(path)
                   if token and (i == 0 or path[i - 1] != token)]
            if timings is not None:
                torch.cuda.synchronize(device)
                timings.append((time.perf_counter() - started) * 1000)
            ref = row["gloss"].split()
            labels = [vocab.get(word, 1) for word in ref]
            required = len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))
            if labels and logits.shape[1] >= required:
                loss = criterion(logits.float().log_softmax(-1).transpose(0, 1),
                                 torch.tensor(labels, device=device), [logits.shape[1]], [len(labels)])
                ctc_losses.append(loss.item())
            s, d, ins = edits(ref, hyp)
            predictions.append(dict(take_id=row["take_id"], signer_id=row["signer_id"],
                                    reference=row["gloss"], prediction=" ".join(hyp),
                                    substitutions=s, deletions=d, insertions=ins,
                                    reference_glosses=len(ref), exact=int(ref == hyp)))
        totals = {key: sum(p[key] for p in predictions) for key in
                  ("substitutions", "deletions", "insertions", "reference_glosses", "exact")}
        totals["wer_percent"] = 100 * sum(totals[k] for k in
            ("substitutions", "deletions", "insertions")) / totals["reference_glosses"]
        totals["takes"] = len(predictions)
        totals["ctc_loss_takes"] = len(ctc_losses)
        totals["mean_ctc_loss"] = sum(ctc_losses) / len(ctc_losses) if ctc_losses else None
        return totals, predictions

    output = WORK / f"mslr_fold_{fold}_{stage}"
    if stage == "full" and any(output.glob("*.pt")):
        raise FileExistsError(f"Full-run checkpoints already exist in {output}. Use a fresh session.")
    output.mkdir(parents=True, exist_ok=True)
    config = dict(fold=fold, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  mapping=mapping, vocabulary=vocab, source_commit=COMMIT, lr=LR, seed=SEED,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  training_ctc_exclusions=skipped, counts={s: len(partitions[s]) for s in SPLITS})
    print(config["counts"], "training exclusions:", skipped, flush=True)
    write_json(output / "run_config.json", config)

    def save(name, state):
        destination = output / name
        temporary = destination.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(destination)

    if stage == "smoke":
        import random

        by_sentence = {}
        for row in partitions["train"]:
            by_sentence.setdefault(row["sentence_id"], []).append(row)
        rng = random.Random(SEED)
        sentences = rng.sample(sorted(s for s, takes in by_sentence.items() if len(takes) >= 3), 4)
        examples = [row for sentence in sentences for row in rng.sample(by_sentence[sentence], 3)]
        cache = {row["take_id"]: features(row) for row in examples}
        history = [dict(epoch=0, **evaluate(examples, cache)[0])]
        for epoch in range(1, 41):
            model.train()
            losses = [update(row, cache[row["take_id"]]) for row in rng.sample(examples, len(examples))]
            if epoch % 5 == 0:
                metrics, predictions = evaluate(examples, cache)
                record = dict(epoch=epoch, train_ctc=sum(losses) / len(losses), **metrics)
                print(record, flush=True)
                history.append(record)
                if metrics["exact"] == len(examples):
                    break
        write_json(output / "history.json", history)
        write_csv(output / "overfit_predictions.csv", predictions)
        save("smoke.pt", model.state_dict())
        model.load_state_dict(torch.load(output / "smoke.pt", map_location="cpu", weights_only=True))
        dev, _ = evaluate(partitions["dev"][:1])
        print("Checkpoint reload and dev decode passed", dev)
        return

    history = []
    best_wer = float("inf")
    first, last = (1, 20) if stage == "initial" else (21, 30)
    if stage == "full":
        first, last = 1, epochs
    if stage == "continuation":
        if resume is None:
            resume = one(p for p in INPUT.rglob("last.pt") if p.parent.name == f"mslr_fold_{fold}_initial")
        state = torch.load(resume, map_location="cpu", weights_only=True)
        legacy_keys = {"trainable_parameters", "total_parameters"} - state["config"].keys()
        resume_config = {key: value for key, value in config.items() if key not in legacy_keys}
        if state["epoch"] != 20 or state["config"] != resume_config:
            raise ValueError("Expected matching epoch-20 checkpoint for this fold")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        shuffle.set_state(state["shuffle_rng"])
        history = state["history"]
        best_wer = state["best_wer"]
        best = torch.load(resume.with_name("best.pt"), map_location="cpu", weights_only=True)
        assert best["config"] == resume_config and best["dev"]["wer_percent"] == best_wer
        best["config"] = config
        save("best.pt", best)
        write_csv(output / "dev_predictions_best.csv", best["predictions"])
        del state, best

    train = partitions["train"]
    for epoch in range(first, last + 1):
        started = time.perf_counter()
        model.train()
        total = 0.0
        for step, index in enumerate(torch.randperm(len(train), generator=shuffle).tolist(), 1):
            total += update(train[index])
            if step % 1000 == 0:
                print(f"Epoch {epoch} | {step}/{len(train)} | CTC {total / step:.4f}", flush=True)
        dev, predictions = evaluate(partitions["dev"])
        history.append(dict(epoch=epoch, train_mean_ctc_loss=total / len(train), dev=dev,
                            epoch_seconds=time.perf_counter() - started))
        if dev["wer_percent"] < best_wer:
            best_wer = dev["wer_percent"]
            save("best.pt", dict(model=model.state_dict(), epoch=epoch, dev=dev,
                                 config=config, predictions=predictions))
            write_csv(output / "dev_predictions_best.csv", predictions)
        save("last.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                             history=history, best_wer=best_wer, config=config, cpu_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device), shuffle_rng=shuffle.get_state()))
        write_json(output / "history.json", history)
        print(f"Fold {fold} | epoch {epoch} | dev WER {dev['wer_percent']:.2f}% | best {best_wer:.2f}%", flush=True)

    if stage in {"continuation", "full"} and evaluate_test:
        best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best["model"])
        warmup = partitions["test"][:5]
        evaluate(warmup)
        timings = []
        metrics, predictions = evaluate(partitions["test"], timings=timings)
        profile_clip = torch.zeros((1, 128, 172), device=device)
        with torch.inference_mode(), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True
        ) as profile:
            model(profile_clip)
        write_json(output / "efficiency.json", dict(
            hardware=torch.cuda.get_device_name(device), pytorch=str(torch.__version__),
            cuda=torch.version.cuda, dtype="FP32", batch_size=1, warmup_takes=len(warmup),
            timed_takes=len(timings), median_ms=float(np.median(timings)),
            p95_ms=float(np.percentile(timings, 95)),
            mean_ms=float(np.mean(timings)),
            timing_boundary="prepared CPU features through transfer, model, greedy CTC decode and synchronization",
            profiler_input=[1, 128, 172],
            profiler_supported_flops=sum(event.flops for event in profile.key_averages()),
            flops_scope="PyTorch profiler supported operators only, forward through logits"
        ))
        result = dict(fold=fold, selected_epoch=best["epoch"], dev=best["dev"], test=metrics)
        write_csv(output / "test_predictions.csv", predictions)
        write_json(output / "test_metrics.json", result)
        print(result)
