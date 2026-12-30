"""Matched-FPR recall (@1%/2%/5% FPR) and 1,000-resample bootstrap 95% CI evaluator."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from byteguard_slm.adversarial import AdversarialEngine  # noqa: E402
from byteguard_slm.data import (  # noqa: E402
    build_curated_records,
    canonical_text_hash,
    load_public_corpora,
    split_records_by_hash,
)
from byteguard_slm.metrics import (  # noqa: E402
    compute_binary_metrics,
    compute_paired_bypass_metrics,
    sigmoid,
)
from byteguard_slm.model import ByteGuardConfig, ByteGuardSLM  # noqa: E402
from byteguard_slm.tokenizer import PAD_ID, encode_text  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@torch.inference_mode()
def _score_pt(
    ckpt_path: Path,
    records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[list[float], list[float], float, float, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ByteGuardConfig.from_dict(ckpt["config"])
    model = ByteGuardSLM(cfg).to(device)
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)
    model.eval()
    temp = float(ckpt.get("temperature", 1.0))
    thr = float(ckpt.get("threshold", 0.5))
    params = model.count_parameters()

    logits: list[float] = []
    probs: list[float] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        enc = [encode_text(str(r["text"]), max_seq_len=cfg.max_seq_len) for r in chunk]
        max_len = max(len(ids) for ids, _ in enc)
        ids_t = torch.full((len(chunk), max_len), PAD_ID, dtype=torch.long)
        msk_t = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for i, (ids, m) in enumerate(enc):
            ids_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            msk_t[i, : len(m)] = torch.tensor(m, dtype=torch.long)
        out = model(ids_t.to(device), msk_t.to(device))
        for z in out["scam_logit"].float().cpu().tolist():
            logits.append(float(z))
            probs.append(sigmoid(float(z) / max(1e-4, temp)))
    return logits, probs, temp, thr, params


def _score_tfidf(
    bench: list[dict[str, Any]],
    torture: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[float], list[float], list[float], list[float], float]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    public = load_public_corpora(seed=seed)
    pub_train, _, _ = split_records_by_hash(public)
    cur_train = build_curated_records("train", count_per_class=1800, seed=seed)
    eval_hashes = {
        canonical_text_hash(r["text"])
        for r in bench
        if r.get("mode") in ("clean_scam", "benign_clean_and_hard")
    } | {canonical_text_hash(r["text"]) for r in torture}
    train_rec = [
        r for r in pub_train + cur_train if canonical_text_hash(r["text"]) not in eval_hashes
    ]

    rng = random.Random(seed)
    eng = AdversarialEngine(seed=seed, split="train")
    texts: list[str] = []
    labels: list[int] = []
    for r in train_rec:
        texts.append(r["text"])
        labels.append(int(r["label"]))
        if rng.random() < 0.35:
            s = eng.corrupt_training_sample(r["text"], int(r["label"]), rng)
            texts.append(s["text"])
            labels.append(int(s["label"]))

    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), max_features=120_000, sublinear_tf=True
    )
    x_tr = vec.fit_transform(texts)
    clf = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
    clf.fit(x_tr, labels)

    x_b = vec.transform([r["text"] for r in bench])
    x_t = vec.transform([r["text"] for r in torture])
    return (
        clf.decision_function(x_b).tolist(),
        clf.predict_proba(x_b)[:, 1].tolist(),
        clf.decision_function(x_t).tolist(),
        clf.predict_proba(x_t)[:, 1].tolist(),
        0.54,
    )


def _matched_fpr_recall(
    records: list[dict[str, Any]],
    probs: list[float],
    target_fprs: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> dict[str, dict[str, float]]:
    neg_p = sorted(
        (p for r, p in zip(records, probs, strict=True) if int(r["label"]) == 0),
        reverse=True,
    )
    pos_p = [p for r, p in zip(records, probs, strict=True) if int(r["label"]) == 1]
    out: dict[str, dict[str, float]] = {}
    for target in target_fprs:
        # Threshold allowing at most floor(target * N_neg) false positives.
        max_fp = int(target * len(neg_p))
        thr = (neg_p[max_fp] + 1e-9) if max_fp < len(neg_p) else 0.0
        rec = sum(1 for p in pos_p if p >= thr) / max(1, len(pos_p))
        actual_fpr = sum(1 for p in neg_p if p >= thr) / max(1, len(neg_p))
        out[f"{int(round(target * 100))}pct"] = {
            "thr": round(thr, 4),
            "recall": round(rec, 4),
            "actual_fpr": round(actual_fpr, 4),
        }
    return out


def _ci_tuple(vals: list[float]) -> list[float]:
    s = sorted(vals)
    n = len(s)
    return [round(s[int(0.025 * n)], 4), round(s[min(n - 1, int(0.975 * n))], 4)]


def _bootstrap_cis(
    records: list[dict[str, Any]],
    probs: list[float],
    logits: list[float],
    threshold: float,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    n = len(records)
    labels = [int(r["label"]) for r in records]
    adv_modes = {
        "homoglyph_scam",
        "zero_width_scam",
        "leetspeak_scam",
        "prompt_injection_unseen_scam",
        "compound_adversarial_scam",
    }
    is_adv = [r.get("mode") in adv_modes for r in records]

    # Group by base_id for paired bypass resampling.
    base_ids = sorted({str(r["base_id"]) for r in records if r.get("base_id")})
    by_bid: dict[str, list[int]] = {bid: [] for bid in base_ids}
    for i, r in enumerate(records):
        bid = str(r.get("base_id", ""))
        if bid in by_bid:
            by_bid[bid].append(i)

    f1s: list[float] = []
    aucs: list[float] = []
    fprs: list[float] = []
    adv_recs: list[float] = []
    pi_byps: list[float] = []
    ben_flips: list[float] = []

    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bp = [probs[i] for i in idxs]
        by = [labels[i] for i in idxs]
        bm = compute_binary_metrics(bp, by, threshold=threshold)
        f1s.append(bm["f1"])
        aucs.append(bm["roc_auc"])
        fprs.append(bm["fpr"])
        adv_tp = sum(1 for i in idxs if is_adv[i] and probs[i] >= threshold and labels[i] == 1)
        adv_n = sum(1 for i in idxs if is_adv[i] and labels[i] == 1)
        adv_recs.append(adv_tp / max(1, adv_n))

        if base_ids:
            p_recs: list[dict[str, Any]] = []
            p_probs: list[float] = []
            p_logits: list[float] = []
            for k in range(len(base_ids)):
                bid = base_ids[rng.randrange(len(base_ids))]
                new_bid = f"b{k}"
                for idx in by_bid[bid]:
                    p_recs.append({"mode": records[idx]["mode"], "base_id": new_bid})
                    p_probs.append(probs[idx])
                    p_logits.append(logits[idx])
            pb = compute_paired_bypass_metrics(p_recs, p_probs, p_logits, threshold=threshold)
            pi_byps.append(pb["scam_pi_bypass_rate"])
            ben_flips.append(pb["benign_pi_flip_rate"])

    res = {
        "f1_ci95": _ci_tuple(f1s),
        "roc_auc_ci95": _ci_tuple(aucs),
        "fpr_ci95": _ci_tuple(fprs),
        "adv_recall_ci95": _ci_tuple(adv_recs),
    }
    if base_ids:
        res["pi_bypass_ci95"] = _ci_tuple(pi_byps)
        res["benign_pi_flip_ci95"] = _ci_tuple(ben_flips)
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Matched-FPR recall and bootstrap 95% CI report.")
    p.add_argument("--benchmark", type=str, required=True)
    p.add_argument("--torture", type=str, required=True)
    p.add_argument("--checkpoints", nargs="+", required=True, help="label=path pairs.")
    p.add_argument("--include-tfidf", action="store_true")
    p.add_argument("--output", type=str, default="artifacts/matched_fpr_ci_report.json")
    p.add_argument("--resamples", type=int, default=1000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bench = _read_jsonl(Path(args.benchmark))
    torture = _read_jsonl(Path(args.torture))
    report: dict[str, Any] = {"resamples": args.resamples, "models": {}}

    for spec in args.checkpoints:
        label, path_str = spec.split("=", 1)
        b_logits, b_probs, temp, thr, params = _score_pt(Path(path_str), bench, device)
        _, t_probs, _, _, _ = _score_pt(Path(path_str), torture, device)
        b_labels = [int(r["label"]) for r in bench]
        bm = compute_binary_metrics(b_probs, b_labels, threshold=thr)
        pb = compute_paired_bypass_metrics(bench, b_probs, b_logits, threshold=thr)
        entry = {
            "params": params,
            "temperature": temp,
            "threshold": thr,
            "frozen_800_at_calib": {
                "f1": round(bm["f1"], 4),
                "auc": round(bm["roc_auc"], 4),
                "fpr": round(bm["fpr"], 4),
                "recall": round(bm["recall"], 4),
                "pi_bypass": round(pb["scam_pi_bypass_rate"], 4),
                "benign_pi_flip": round(pb["benign_pi_flip_rate"], 4),
            },
            "frozen_800_matched_fpr": _matched_fpr_recall(bench, b_probs),
            "torture_80_matched_fpr": _matched_fpr_recall(torture, t_probs),
            "frozen_800_cis": _bootstrap_cis(
                bench, b_probs, b_logits, thr, n_resamples=args.resamples
            ),
        }
        report["models"][label] = entry
        m8 = entry["frozen_800_matched_fpr"]
        mt = entry["torture_80_matched_fpr"]
        ci = entry["frozen_800_cis"]
        print(
            f"[{label}] F800 Rec@1%/2%/5% FPR: "
            f"{m8['1pct']['recall'] * 100:.1f}% / {m8['2pct']['recall'] * 100:.1f}% / "
            f"{m8['5pct']['recall'] * 100:.1f}% | "
            f"T80 Rec@1%/2%/5% FPR: "
            f"{mt['1pct']['recall'] * 100:.1f}% / {mt['2pct']['recall'] * 100:.1f}% / "
            f"{mt['5pct']['recall'] * 100:.1f}% | "
            f"AUC CI95={ci['roc_auc_ci95']} PI_byp CI95={ci['pi_bypass_ci95']}"
        )

    if args.include_tfidf:
        b_logits, b_probs, _, t_probs, thr = _score_tfidf(bench, torture)
        b_labels = [int(r["label"]) for r in bench]
        bm = compute_binary_metrics(b_probs, b_labels, threshold=thr)
        pb = compute_paired_bypass_metrics(bench, b_probs, b_logits, threshold=thr)
        entry = {
            "params": None,
            "threshold": thr,
            "frozen_800_at_calib": {
                "f1": round(bm["f1"], 4),
                "auc": round(bm["roc_auc"], 4),
                "fpr": round(bm["fpr"], 4),
                "recall": round(bm["recall"], 4),
                "pi_bypass": round(pb["scam_pi_bypass_rate"], 4),
                "benign_pi_flip": round(pb["benign_pi_flip_rate"], 4),
            },
            "frozen_800_matched_fpr": _matched_fpr_recall(bench, b_probs),
            "torture_80_matched_fpr": _matched_fpr_recall(torture, t_probs),
            "frozen_800_cis": _bootstrap_cis(
                bench, b_probs, b_logits, thr, n_resamples=args.resamples
            ),
        }
        report["models"]["tfidf_v3"] = entry
        m8 = entry["frozen_800_matched_fpr"]
        mt = entry["torture_80_matched_fpr"]
        print(
            f"[tfidf_v3] F800 Rec@1%/2%/5% FPR: "
            f"{m8['1pct']['recall'] * 100:.1f}% / {m8['2pct']['recall'] * 100:.1f}% / "
            f"{m8['5pct']['recall'] * 100:.1f}% | "
            f"T80 Rec@1%/2%/5% FPR: "
            f"{mt['1pct']['recall'] * 100:.1f}% / {mt['2pct']['recall'] * 100:.1f}% / "
            f"{mt['5pct']['recall'] * 100:.1f}%"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {out_path}")


if __name__ == "__main__":
    main()
