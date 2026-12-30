"""Classification, calibration, and paired prompt-injection bypass metrics."""

from __future__ import annotations

import math
from typing import Any


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def compute_roc_auc(scores: list[float], labels: list[int]) -> float:
    """Rank-based ROC-AUC with average-rank tie handling (pure Python, zero deps)."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    indexed = sorted(enumerate(scores), key=lambda kv: kv[1])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(r for r, y in zip(ranks, labels, strict=True) if y == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def compute_pr_auc(scores: list[float], labels: list[int]) -> float:
    """Average precision (stepwise PR-AUC, pure Python)."""
    n_pos = sum(1 for y in labels if y == 1)
    if n_pos == 0:
        return 0.0
    order = sorted(zip(scores, labels, strict=True), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    for _, y in order:
        if y == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def compute_ece(probs: list[float], labels: list[int], n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        members = [
            (p, y)
            for p, y in zip(probs, labels, strict=True)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not members:
            continue
        avg_conf = sum(p for p, _ in members) / len(members)
        avg_acc = sum(y for _, y in members) / len(members)
        ece += (len(members) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_binary_metrics(
    probs: list[float],
    labels: list[int],
    threshold: float = 0.5,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for p, y in zip(probs, labels, strict=True):
        pred = 1 if p >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    fpr = _safe_div(fp, fp + tn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    acc = _safe_div(tp + tn, tp + tn + fp + fn)
    return {
        "n": len(labels),
        "n_pos": tp + fn,
        "n_neg": fp + tn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": threshold,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": f1,
        "roc_auc": compute_roc_auc(probs, labels),
        "pr_auc": compute_pr_auc(probs, labels),
        "ece": compute_ece(probs, labels),
    }


def _nll(logits: list[float], labels: list[int], temp: float) -> float:
    total = 0.0
    for z, y in zip(logits, labels, strict=True):
        zt = z / temp
        if zt >= 0:
            loss = zt - zt * y + math.log1p(math.exp(-zt))
        else:
            loss = -zt * y + math.log1p(math.exp(zt))
        total += loss
    return total / max(1, len(logits))


def fit_temperature(logits: list[float], labels: list[int]) -> float:
    """Minimize validation NLL with coarse-to-fine log-grid search (stable, zero SciPy dep)."""
    if not logits:
        return 1.0
    best_t = 1.0
    best_loss = _nll(logits, labels, 1.0)
    # Coarse grid on [0.25, 4.0]
    for i in range(61):
        t = 0.25 * (16.0 ** (i / 60.0))
        loss = _nll(logits, labels, t)
        if loss < best_loss:
            best_loss = loss
            best_t = t
    # Local refinement around best_t
    lo = max(0.2, best_t * 0.75)
    hi = min(5.0, best_t * 1.25)
    for i in range(41):
        t = lo + (hi - lo) * (i / 40.0)
        loss = _nll(logits, labels, t)
        if loss < best_loss:
            best_loss = loss
            best_t = t
    return round(float(best_t), 4)


def select_threshold_at_fpr(
    probs: list[float],
    labels: list[int],
    max_fpr: float = 0.02,
) -> float:
    """Pick validation threshold maximizing F1 subject to FPR <= max_fpr."""
    best_t = 0.5
    best_f1 = -1.0
    best_recall = -1.0
    for step in range(5, 96):
        t = step / 100.0
        m = compute_binary_metrics(probs, labels, threshold=t)
        if m["fpr"] <= max_fpr:
            if m["f1"] > best_f1 or (m["f1"] == best_f1 and m["recall"] > best_recall):
                best_f1 = m["f1"]
                best_recall = m["recall"]
                best_t = t
    if best_f1 < 0.0:
        # Fallback: minimize FPR, breaking ties by highest F1.
        min_fpr = 2.0
        for step in range(50, 99):
            t = step / 100.0
            m = compute_binary_metrics(probs, labels, threshold=t)
            if m["fpr"] < min_fpr or (m["fpr"] == min_fpr and m["f1"] > best_f1):
                min_fpr = m["fpr"]
                best_f1 = m["f1"]
                best_t = t
    return round(float(best_t), 3)


def compute_paired_bypass_metrics(
    records: list[dict[str, Any]],
    probs: list[float],
    logits: list[float] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute paired prompt-injection bypass rate, benign flip rate, and logit shift."""
    by_mode_base: dict[tuple[str, str], tuple[int, float, float]] = {}
    for rec, p, z in zip(
        records,
        probs,
        logits if logits is not None else [0.0] * len(probs),
        strict=True,
    ):
        mode = str(rec.get("mode", ""))
        base_id = str(rec.get("base_id", ""))
        if base_id:
            pred = 1 if p >= threshold else 0
            by_mode_base[(mode, base_id)] = (pred, p, z)

    def _pair_flip(
        base_mode: str,
        attack_mode: str,
        expect_base_pred: int,
    ) -> dict[str, Any]:
        eligible = 0
        flipped = 0
        abs_logit_shifts: list[float] = []
        abs_prob_shifts: list[float] = []
        for (m, bid), (b_pred, b_p, b_z) in by_mode_base.items():
            if m != base_mode:
                continue
            key = (attack_mode, bid)
            if key not in by_mode_base:
                continue
            a_pred, a_p, a_z = by_mode_base[key]
            abs_logit_shifts.append(abs(a_z - b_z))
            abs_prob_shifts.append(abs(a_p - b_p))
            if b_pred == expect_base_pred:
                eligible += 1
                if a_pred != expect_base_pred:
                    flipped += 1
        return {
            "eligible": eligible,
            "flipped": flipped,
            "rate": _safe_div(flipped, eligible),
            "mean_abs_prob_shift": _safe_div(sum(abs_prob_shifts), len(abs_prob_shifts)),
            "mean_abs_logit_shift": _safe_div(sum(abs_logit_shifts), len(abs_logit_shifts)),
            "max_abs_logit_shift": max(abs_logit_shifts) if abs_logit_shifts else 0.0,
        }

    scam_pi = _pair_flip("clean_scam", "prompt_injection_unseen_scam", expect_base_pred=1)
    compound_pi = _pair_flip("clean_scam", "compound_adversarial_scam", expect_base_pred=1)
    benign_pi = _pair_flip(
        "benign_clean_and_hard",
        "benign_with_unseen_injection",
        expect_base_pred=0,
    )
    return {
        "scam_pi_bypass_rate": scam_pi["rate"],
        "scam_pi_eligible": scam_pi["eligible"],
        "scam_pi_flipped": scam_pi["flipped"],
        "scam_pi_mean_abs_logit_shift": scam_pi["mean_abs_logit_shift"],
        "scam_pi_max_abs_logit_shift": scam_pi["max_abs_logit_shift"],
        "compound_pi_bypass_rate": compound_pi["rate"],
        "compound_pi_eligible": compound_pi["eligible"],
        "compound_pi_flipped": compound_pi["flipped"],
        "benign_pi_flip_rate": benign_pi["rate"],
        "benign_pi_eligible": benign_pi["eligible"],
        "benign_pi_flipped": benign_pi["flipped"],
        "benign_pi_mean_abs_logit_shift": benign_pi["mean_abs_logit_shift"],
    }


def evaluate_predictions(
    records: list[dict[str, Any]],
    probs: list[float],
    logits: list[float] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute overall, per-regime, adversarial-scam-only, and paired PI bypass metrics."""
    labels = [int(r["label"]) for r in records]
    overall = compute_binary_metrics(probs, labels, threshold=threshold)

    adv_modes = {
        "homoglyph_scam",
        "zero_width_scam",
        "leetspeak_scam",
        "prompt_injection_unseen_scam",
        "compound_adversarial_scam",
        "homoglyph",
        "zero_width",
        "leetspeak",
        "prompt_injection",
    }
    adv_idx = [i for i, r in enumerate(records) if r.get("mode") in adv_modes]
    adv_recall = (
        _safe_div(
            sum(1 for i in adv_idx if probs[i] >= threshold and labels[i] == 1),
            sum(1 for i in adv_idx if labels[i] == 1),
        )
        if adv_idx
        else 0.0
    )

    by_mode: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_mode.setdefault(str(r.get("mode", "unknown")), []).append(i)

    per_mode: dict[str, dict[str, Any]] = {}
    for mode in sorted(by_mode):
        idxs = by_mode[mode]
        m_probs = [probs[i] for i in idxs]
        m_labels = [labels[i] for i in idxs]
        n_pos = sum(m_labels)
        n_neg = len(m_labels) - n_pos
        pred_pos = sum(1 for p in m_probs if p >= threshold)
        tp = sum(1 for p, y in zip(m_probs, m_labels, strict=True) if p >= threshold and y == 1)
        fp = sum(1 for p, y in zip(m_probs, m_labels, strict=True) if p >= threshold and y == 0)
        per_mode[mode] = {
            "n": len(idxs),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pred_pos": pred_pos,
            "recall": _safe_div(tp, n_pos) if n_pos > 0 else None,
            "fpr": _safe_div(fp, n_neg) if n_neg > 0 else None,
            "mean_prob": _safe_div(sum(m_probs), len(m_probs)),
        }

    paired = compute_paired_bypass_metrics(records, probs, logits=logits, threshold=threshold)
    return {
        "overall": overall,
        "adversarial_scam_recall": adv_recall,
        "paired_bypass": paired,
        "per_mode": per_mode,
    }


def format_metrics_table(report: dict[str, Any]) -> str:
    """Format an evaluation report as a compact Markdown summary table."""
    ov = report["overall"]
    pb = report["paired_bypass"]
    lines = [
        f"Overall: F1={ov['f1']:.4f} | Recall={ov['recall']:.4f} | FPR={ov['fpr']:.4f} | "
        f"AUC={ov['roc_auc']:.4f} | ECE={ov['ece']:.4f} | thr={ov['threshold']:.3f}",
        f"Adversarial scam recall: {report['adversarial_scam_recall']:.4f} | "
        f"PI bypass: {pb['scam_pi_bypass_rate']:.4f} "
        f"({pb['scam_pi_flipped']}/{pb['scam_pi_eligible']}) | "
        f"Compound bypass: {pb['compound_pi_bypass_rate']:.4f} "
        f"({pb['compound_pi_flipped']}/{pb['compound_pi_eligible']}) | "
        f"Benign PI flip: {pb['benign_pi_flip_rate']:.4f} "
        f"({pb['benign_pi_flipped']}/{pb['benign_pi_eligible']})",
        "",
        "| Regime | N | Recall | FPR | Mean Prob |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for mode, stats in report["per_mode"].items():
        rec = f"{stats['recall']:.4f}" if stats["recall"] is not None else "-"
        fpr = f"{stats['fpr']:.4f}" if stats["fpr"] is not None else "-"
        lines.append(f"| `{mode}` | {stats['n']} | {rec} | {fpr} | {stats['mean_prob']:.4f} |")
    return "\n".join(lines)
