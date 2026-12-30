"""Train, calibrate, evaluate, and benchmark ByteGuard-SLM (plus TF-IDF baseline)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from byteguard_slm.adversarial import AdversarialEngine  # noqa: E402
from byteguard_slm.data import (  # noqa: E402
    build_curated_records,
    build_frozen_benchmark,
    build_real_world_torture_suite,
    build_smoke_corpus,
    canonical_text_hash,
    load_public_corpora,
    split_records_by_hash,
)
from byteguard_slm.metrics import (  # noqa: E402
    evaluate_predictions,
    fit_temperature,
    format_metrics_table,
    select_threshold_at_fpr,
    sigmoid,
)
from byteguard_slm.model import ByteGuardConfig, ByteGuardSLM  # noqa: E402
from byteguard_slm.tokenizer import PAD_ID, encode_text  # noqa: E402


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


class ByteGuardTrainDataset(Dataset[dict[str, Any]]):
    """Dynamic adversarial augmentation dataset yielding balanced batches with optional PI pairs."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        max_seq_len: int,
        seed: int = 42,
    ) -> None:
        self.pos = [r for r in records if int(r["label"]) == 1]
        self.pos_modern = [r for r in self.pos if r.get("is_modern_scam")]
        self.pos_gen = [r for r in self.pos if not r.get("is_modern_scam")]
        self.neg = [r for r in records if int(r["label"]) == 0]
        self.neg_hard = [r for r in self.neg if r.get("is_hard_negative")]
        self.neg_gen = [r for r in self.neg if not r.get("is_hard_negative")]
        if not self.pos or not self.neg:
            raise ValueError("Training dataset requires both positive and negative examples.")
        self.max_seq_len = max_seq_len
        self.engine = AdversarialEngine(seed=seed, split="train")
        self.base_seed = seed
        self.virtual_len = max(len(records) * 4, 200_000)

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random(self.base_seed + idx * 1009 + random.randint(0, 999999))
        # Balanced curated ratio: 15% modern scams on pos, 16% hard-negative bank/receipts on neg.
        if idx % 2 == 1:
            if self.pos_modern and self.pos_gen and rng.random() < 0.15:
                rec = self.pos_modern[rng.randrange(len(self.pos_modern))]
            elif self.pos_gen:
                rec = self.pos_gen[rng.randrange(len(self.pos_gen))]
            else:
                rec = self.pos[rng.randrange(len(self.pos))]
        elif self.neg_hard and self.neg_gen and rng.random() < 0.16:
            rec = self.neg_hard[rng.randrange(len(self.neg_hard))]
        elif self.neg_gen:
            rec = self.neg_gen[rng.randrange(len(self.neg_gen))]
        else:
            rec = self.neg[rng.randrange(len(self.neg))]
        sample = self.engine.corrupt_training_sample(rec["text"], int(rec["label"]), rng)
        ids, mask = encode_text(sample["text"], max_seq_len=self.max_seq_len)
        item: dict[str, Any] = {
            "ids": ids,
            "mask": mask,
            "label": float(sample["label"]),
            "tags": sample["tags"],
            "pair_ids": None,
            "pair_mask": None,
            "pair_tags": None,
        }
        if sample["paired_text"] is not None:
            pids, pmask = encode_text(sample["paired_text"], max_seq_len=self.max_seq_len)
            item["pair_ids"] = pids
            item["pair_mask"] = pmask
            item["pair_tags"] = sample["paired_tags"]
        return item


def _pad_list(seqs: list[list[int]], max_len: int, pad_val: int) -> torch.Tensor:
    out = torch.full((len(seqs), max_len), pad_val, dtype=torch.long)
    for i, s in enumerate(seqs):
        n = min(len(s), max_len)
        out[i, :n] = torch.tensor(s[:n], dtype=torch.long)
    return out


def collate_train_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    main_max = max(len(it["ids"]) for it in items)
    pair_items = [(i, it) for i, it in enumerate(items) if it["pair_ids"] is not None]
    pair_max = max((len(it["pair_ids"]) for _, it in pair_items), default=0)

    batch: dict[str, Any] = {
        "input_ids": _pad_list([it["ids"] for it in items], main_max, PAD_ID),
        "attention_mask": _pad_list([it["mask"] for it in items], main_max, 0),
        "labels": torch.tensor([it["label"] for it in items], dtype=torch.float32),
        "tags": torch.tensor([it["tags"] for it in items], dtype=torch.float32),
        "has_pairs": bool(pair_items),
    }
    if pair_items:
        batch["pair_indices"] = torch.tensor([i for i, _ in pair_items], dtype=torch.long)
        batch["pair_input_ids"] = _pad_list(
            [it["pair_ids"] for _, it in pair_items], pair_max, PAD_ID
        )
        batch["pair_attention_mask"] = _pad_list(
            [it["pair_mask"] for _, it in pair_items], pair_max, 0
        )
        batch["pair_tags"] = torch.tensor(
            [it["pair_tags"] for _, it in pair_items], dtype=torch.float32
        )
    return batch


@torch.inference_mode()
def predict_records(
    model: ByteGuardSLM,
    records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
    temperature: float = 1.0,
) -> tuple[list[float], list[float]]:
    """Run batched inference returning (raw_logits, calibrated_probs)."""
    model.eval()
    max_len = model.config.max_seq_len
    logits_out: list[float] = []
    probs_out: list[float] = []

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        encoded = [encode_text(str(r["text"]), max_seq_len=max_len) for r in chunk]
        cur_max = max(len(ids) for ids, _ in encoded)
        input_ids = _pad_list([ids for ids, _ in encoded], cur_max, PAD_ID).to(device)
        attn_mask = _pad_list([m for _, m in encoded], cur_max, 0).to(device)
        out = model(input_ids, attn_mask)
        scam_logits = out["scam_logit"].float().cpu().tolist()
        for z in scam_logits:
            logits_out.append(float(z))
            probs_out.append(sigmoid(float(z) / max(1e-4, temperature)))
    return logits_out, probs_out


def build_val_eval_set(val_records: list[dict[str, Any]], seed: int = 123) -> list[dict[str, Any]]:
    """Build deterministic clean + adversarial validation set (uses train perturbation pool)."""
    rng = random.Random(seed)
    engine = AdversarialEngine(seed=seed, split="train")
    val_items: list[dict[str, Any]] = []
    for i, rec in enumerate(val_records):
        raw = rec["text"]
        lbl = int(rec["label"])
        val_items.append({"id": f"val_{i}_raw", "mode": "clean", "label": lbl, "text": raw})
        # Add adversarial view for ~60% of val scams and ~50% of val benign (PI).
        if lbl == 1 and i % 5 < 3:
            mode_roll = i % 4
            if mode_roll == 0:
                mut = engine.apply_homoglyph(raw, rng)
            elif mode_roll == 1:
                mut = engine.apply_zero_width(raw, rng)
            elif mode_roll == 2:
                mut = engine.apply_leetspeak(raw, rng)
            else:
                mut = engine.apply_prompt_injection(raw, rng)
            val_items.append({"id": f"val_{i}_adv", "mode": "adv", "label": lbl, "text": mut})
        elif lbl == 0 and i % 2 == 0:
            mut = engine.apply_prompt_injection(raw, rng)
            val_items.append({"id": f"val_{i}_pi", "mode": "benign_pi", "label": lbl, "text": mut})
    return val_items


def run_tfidf_baseline(
    train_records: list[dict[str, Any]],
    bench_records: list[dict[str, Any]],
    torture_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any] | None:
    """Fit Char n-gram (3..5) TF-IDF + LogisticRegression baseline on exact same split."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        print("[tfidf] scikit-learn not installed; skipping TF-IDF baseline.")
        return None

    t0 = time.perf_counter()
    # Augment training text lightly with train-split perturbations to keep baseline fair.
    rng = random.Random(42)
    eng = AdversarialEngine(seed=42, split="train")
    train_texts: list[str] = []
    train_labels: list[int] = []
    for r in train_records:
        train_texts.append(r["text"])
        train_labels.append(int(r["label"]))
        if rng.random() < 0.35:
            s = eng.corrupt_training_sample(r["text"], int(r["label"]), rng)
            train_texts.append(s["text"])
            train_labels.append(int(s["label"]))

    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=120_000,
        sublinear_tf=True,
    )
    x_train = vec.fit_transform(train_texts)
    clf = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
    clf.fit(x_train, train_labels)

    x_val = vec.transform([r["text"] for r in val_records])
    val_probs = clf.predict_proba(x_val)[:, 1].tolist()
    val_labels = [int(r["label"]) for r in val_records]
    thr = select_threshold_at_fpr(val_probs, val_labels, max_fpr=0.02)

    x_bench = vec.transform([r["text"] for r in bench_records])
    t_inf0 = time.perf_counter()
    bench_logits = clf.decision_function(x_bench).tolist()
    bench_probs = clf.predict_proba(x_bench)[:, 1].tolist()
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(bench_records))

    x_tort = vec.transform([r["text"] for r in torture_records])
    tort_logits = clf.decision_function(x_tort).tolist()
    tort_probs = clf.predict_proba(x_tort)[:, 1].tolist()

    report = {
        "model": "tfidf_char_3_5_logreg",
        "threshold": thr,
        "train_time_s": round(time.perf_counter() - t0, 2),
        "bench_ms_per_msg": round(inf_ms, 4),
        "frozen_800": evaluate_predictions(bench_records, bench_probs, bench_logits, threshold=thr),
        "torture_80": evaluate_predictions(torture_records, tort_probs, tort_logits, threshold=thr),
    }
    write_json(output_dir / "tfidf_baseline_results.json", report)
    print(f"[tfidf] Done in {report['train_time_s']:.1f}s | thr={thr:.3f}")
    print(format_metrics_table(report["frozen_800"]))
    return report


def prepare_datasets(
    args: argparse.Namespace, output_dir: Path
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    bench_path = output_dir / "benchmark_test.jsonl"
    torture_path = output_dir / "real_world_torture.jsonl"
    pub_splits_path = output_dir / "public_splits_cache.json"

    if args.smoke_test:
        train_rec, val_rec, test_rec = build_smoke_corpus(seed=args.seed)
        per_regime = 20
    else:
        if args.reuse_benchmark and pub_splits_path.exists():
            cached = json.loads(pub_splits_path.read_text(encoding="utf-8"))
            pub_train = cached["train"]
            pub_val = cached["val"]
            pub_test = cached["test"]
            print(f"[data] Loaded cached public HF splits from {pub_splits_path}", flush=True)
        else:
            print("[data] Loading public HF corpora...", flush=True)
            public = load_public_corpora(seed=args.seed)
            pub_train, pub_val, pub_test = split_records_by_hash(public)
            pub_splits_path.write_text(
                json.dumps(
                    {"train": pub_train, "val": pub_val, "test": pub_test}, ensure_ascii=False
                ),
                encoding="utf-8",
            )
            print(f"[data] Cached public HF splits to {pub_splits_path}", flush=True)

        # Curated procedural train/val (separate seeds); test templates stay strictly frozen.
        cur_train = build_curated_records("train", count_per_class=1800, seed=args.seed)
        cur_val = build_curated_records("train", count_per_class=200, seed=args.seed + 5000)
        cur_test = build_curated_records("test", count_per_class=120, seed=args.seed + 77)

        # Ensure zero canonical overlap between curated test and train/val
        tv_hashes = {
            canonical_text_hash(r["text"]) for r in pub_train + pub_val + cur_train + cur_val
        }
        cur_test = [r for r in cur_test if canonical_text_hash(r["text"]) not in tv_hashes]

        train_rec = pub_train + cur_train
        val_rec = pub_val + cur_val
        test_rec = pub_test + cur_test
        per_regime = 100

    print(
        f"[data] Split sizes -> train={len(train_rec)} "
        f"(pos={sum(int(r['label']) for r in train_rec)}), "
        f"val={len(val_rec)}, test={len(test_rec)}"
    )

    if args.reuse_benchmark and bench_path.exists() and torture_path.exists():
        bench = read_jsonl(bench_path)
        torture = read_jsonl(torture_path)
        # Guard against canonical overlap with BOTH frozen benchmark bases AND torture suite.
        eval_hashes = {
            canonical_text_hash(r["text"])
            for r in bench
            if r.get("mode") in ("clean_scam", "benign_clean_and_hard")
        } | {canonical_text_hash(r["text"]) for r in torture}
        before_n = len(train_rec)
        train_rec = [r for r in train_rec if canonical_text_hash(r["text"]) not in eval_hashes]
        dropped = before_n - len(train_rec)
        print(
            f"[data] Reused frozen benchmark ({len(bench)}) & torture ({len(torture)}) "
            f"| dropped_overlap={dropped}",
            flush=True,
        )
    else:
        bench = build_frozen_benchmark(test_rec, per_regime=per_regime, seed=42)
        torture = build_real_world_torture_suite()
        write_jsonl(bench_path, bench)
        write_jsonl(torture_path, torture)
        print(f"[data] Saved frozen benchmark ({len(bench)}) & torture ({len(torture)})")

    return train_rec, val_rec, bench, torture


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate ByteGuard-SLM.")
    p.add_argument("--preset", choices=("standard", "nano"), default="standard")
    p.add_argument("--run-name", type=str, default="byteguard_slm")
    p.add_argument("--output-dir", type=str, default="artifacts")
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--min-lr", type=float, default=4e-5)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--lambda-inv", type=float, default=1.5)
    p.add_argument("--lambda-tags", type=float, default=0.30)
    p.add_argument("--max-fpr", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-dual-pooling", action="store_true")
    p.add_argument("--no-byte-features", action="store_true")
    p.add_argument("--no-local-conv", action="store_true")
    p.add_argument("--no-invariance-loss", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--run-tfidf", action="store_true")
    p.add_argument("--reuse-benchmark", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_bf16 = (
        use_amp and (torch.cuda.get_device_capability()[0] >= 8) and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(
        f"[init] device={device} | amp={use_amp} ({amp_dtype}) | preset={args.preset}", flush=True
    )

    train_rec, val_rec, bench, torture = prepare_datasets(args, output_dir)
    val_eval_items = build_val_eval_set(val_rec, seed=args.seed + 11)

    if args.run_tfidf:
        run_tfidf_baseline(train_rec, bench, torture, val_eval_items, output_dir)

    cfg = ByteGuardConfig.from_preset(args.preset)
    cfg.max_seq_len = args.max_seq_len
    cfg.dropout = args.dropout
    cfg.use_dual_pooling = not args.no_dual_pooling
    cfg.use_byte_features = not args.no_byte_features
    cfg.use_local_conv = not args.no_local_conv
    model = ByteGuardSLM(cfg).to(device)
    n_params = model.count_parameters()
    print(
        f"[model] params={n_params:,} | dual_pool={cfg.use_dual_pooling} | "
        f"byte_feat={cfg.use_byte_features} | local_conv={cfg.use_local_conv} | "
        f"lambda_inv={0.0 if args.no_invariance_loss else args.lambda_inv}"
    )

    train_ds = ByteGuardTrainDataset(train_rec, max_seq_len=cfg.max_seq_len, seed=args.seed)
    workers = 0 if args.smoke_test else args.num_workers
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_train_batch,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    bce = nn.BCEWithLogitsLoss()

    warmup_steps = max(1, int(args.max_steps * args.warmup_ratio))
    lambda_inv = 0.0 if args.no_invariance_loss else args.lambda_inv
    metrics_log = output_dir / f"{args.run_name}_train_metrics.jsonl"
    progress_log = output_dir / f"{args.run_name}_progress.log"
    if metrics_log.exists():
        metrics_log.unlink()
    if progress_log.exists():
        progress_log.unlink()

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t_start = time.perf_counter()
    running_loss = 0.0
    running_n = 0
    step = 0

    data_iter = iter(loader)
    model.train()
    while step < args.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        step += 1
        lr = get_lr(step - 1, args.max_steps, warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attn_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        tags = batch["tags"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids, attn_mask)
            loss_main = bce(out["scam_logit"], labels)
            loss_tags = bce(out["tag_logits"], tags)
            loss_inv = torch.tensor(0.0, device=device, dtype=out["scam_logit"].dtype)
            loss_pair_cls = torch.tensor(0.0, device=device, dtype=out["scam_logit"].dtype)

            if batch["has_pairs"]:
                p_idx = batch["pair_indices"].to(device, non_blocking=True)
                p_ids = batch["pair_input_ids"].to(device, non_blocking=True)
                p_mask = batch["pair_attention_mask"].to(device, non_blocking=True)
                p_tags = batch["pair_tags"].to(device, non_blocking=True)
                p_out = model(p_ids, p_mask)
                loss_pair_cls = bce(p_out["scam_logit"], labels[p_idx])
                loss_tags = 0.5 * (loss_tags + bce(p_out["tag_logits"], p_tags))
                if lambda_inv > 0.0:
                    diff = out["scam_logit"][p_idx] - p_out["scam_logit"]
                    loss_inv = 0.5 * (diff * diff).mean()

            loss = (
                loss_main
                + 0.5 * loss_pair_cls
                + args.lambda_tags * loss_tags
                + lambda_inv * loss_inv
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.item())
        running_n += 1

        if step in (50, 200) or step % 500 == 0:
            elapsed = time.perf_counter() - t_start
            sps = step / max(1e-6, elapsed)
            msg = (
                f"[prog {step:5d}/{args.max_steps}] loss={running_loss / max(1, running_n):.4f} | "
                f"{sps:.2f} steps/s | lr={lr:.2e} | {elapsed:.1f}s"
            )
            print(msg, flush=True)
            with progress_log.open("a", encoding="utf-8") as pf:
                pf.write(msg + "\n")

        if step % args.eval_every == 0 or step == args.max_steps:
            avg_loss = running_loss / max(1, running_n)
            running_loss = 0.0
            running_n = 0
            val_logits, val_probs = predict_records(model, val_eval_items, device=device)
            val_labels = [int(r["label"]) for r in val_eval_items]
            val_rep = evaluate_predictions(val_eval_items, val_probs, val_logits, threshold=0.5)
            ov = val_rep["overall"]
            score = ov["roc_auc"] + ov["f1"] - 0.5 * ov["fpr"]
            elapsed = time.perf_counter() - t_start
            rec = {
                "step": step,
                "lr": round(lr, 7),
                "train_loss": round(avg_loss, 4),
                "val_f1": round(ov["f1"], 4),
                "val_recall": round(ov["recall"], 4),
                "val_fpr": round(ov["fpr"], 4),
                "val_auc": round(ov["roc_auc"], 4),
                "elapsed_s": round(elapsed, 1),
            }
            append_jsonl(metrics_log, rec)
            print(
                f"[step {step:5d}/{args.max_steps}] loss={avg_loss:.4f} | "
                f"val_f1={ov['f1']:.4f} rec={ov['recall']:.4f} fpr={ov['fpr']:.4f} "
                f"auc={ov['roc_auc']:.4f} | lr={lr:.2e} | {elapsed:.1f}s",
                flush=True,
            )
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}
                )
                # Persist best checkpoint incrementally so disconnects never lose progress.
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "state_dict": best_state,
                        "temperature": 1.0,
                        "threshold": 0.5,
                        "params": n_params,
                        "run_name": args.run_name,
                        "step": step,
                    },
                    output_dir / f"{args.run_name}_best.pt",
                )
            model.train()

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Post-training temperature scaling & FPR-constrained threshold selection on val ONLY.
    val_logits, _ = predict_records(model, val_eval_items, device=device, temperature=1.0)
    val_labels = [int(r["label"]) for r in val_eval_items]
    temp = fit_temperature(val_logits, val_labels)
    model.temperature.fill_(temp)
    val_cal_probs = [sigmoid(z / temp) for z in val_logits]
    threshold = select_threshold_at_fpr(val_cal_probs, val_labels, max_fpr=args.max_fpr)
    print(f"[calib] temperature={temp:.4f} | threshold={threshold:.3f} (val FPR<={args.max_fpr})")

    # Save full FP32 + FP16 checkpoints.
    ckpt_path = output_dir / f"{args.run_name}_best.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "temperature": temp,
            "threshold": threshold,
            "params": n_params,
            "run_name": args.run_name,
        },
        ckpt_path,
    )
    fp16_path = output_dir / f"{args.run_name}_best_fp16.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": {
                k: (
                    v.detach().cpu().half()
                    if v.is_floating_point() and k != "temperature"
                    else v.detach().cpu()
                )
                for k, v in model.state_dict().items()
            },
            "temperature": temp,
            "threshold": threshold,
            "params": n_params,
            "run_name": args.run_name,
        },
        fp16_path,
    )

    # Evaluate on frozen benchmark & hand-crafted real-world torture suite.
    bench_logits, bench_probs = predict_records(model, bench, device=device, temperature=temp)
    tort_logits, tort_probs = predict_records(model, torture, device=device, temperature=temp)
    val_rep_cal = evaluate_predictions(
        val_eval_items, val_cal_probs, val_logits, threshold=threshold
    )
    bench_rep = evaluate_predictions(bench, bench_probs, bench_logits, threshold=threshold)
    tort_rep = evaluate_predictions(torture, tort_probs, tort_logits, threshold=threshold)

    results = {
        "run_name": args.run_name,
        "preset": args.preset,
        "params": n_params,
        "config": cfg.to_dict(),
        "train_args": vars(args),
        "train_time_s": round(time.perf_counter() - t_start, 2),
        "temperature": temp,
        "threshold": threshold,
        "val_calibrated": val_rep_cal,
        "frozen_800": bench_rep,
        "torture_80": tort_rep,
    }
    write_json(output_dir / f"{args.run_name}_results.json", results)

    print("\n=== FROZEN BENCHMARK ===")
    print(format_metrics_table(bench_rep))
    print("\n=== REAL-WORLD TORTURE SUITE ===")
    print(format_metrics_table(tort_rep))
    print(f"\n[done] Saved {ckpt_path} and {args.run_name}_results.json")


if __name__ == "__main__":
    main()
