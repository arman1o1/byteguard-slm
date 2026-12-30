"""Evaluate trained ByteGuard-SLM checkpoints on external OOD Deysi/spam-detection-dataset."""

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
from byteguard_slm.data import load_external_ood_deysi  # noqa: E402
from byteguard_slm.metrics import evaluate_predictions, format_metrics_table, sigmoid  # noqa: E402
from byteguard_slm.model import ByteGuardConfig, ByteGuardSLM  # noqa: E402
from byteguard_slm.tokenizer import PAD_ID, encode_text  # noqa: E402


@torch.inference_mode()
def score_records(
    model: ByteGuardSLM,
    records: list[dict[str, Any]],
    device: torch.device,
    temperature: float,
    batch_size: int = 128,
) -> tuple[list[float], list[float]]:
    model.eval()
    logits_out: list[float] = []
    probs_out: list[float] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        enc = [encode_text(str(r["text"]), max_seq_len=model.config.max_seq_len) for r in chunk]
        max_len = max(len(ids) for ids, _ in enc)
        ids_t = torch.full((len(chunk), max_len), PAD_ID, dtype=torch.long)
        msk_t = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for i, (ids, m) in enumerate(enc):
            ids_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            msk_t[i, : len(m)] = torch.tensor(m, dtype=torch.long)
        out = model(ids_t.to(device), msk_t.to(device))
        for z in out["scam_logit"].float().cpu().tolist():
            logits_out.append(float(z))
            probs_out.append(sigmoid(float(z) / max(1e-4, temperature)))
    return logits_out, probs_out


def build_ood_suite(base_records: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    eng = AdversarialEngine(seed=seed, split="test")
    pos = [r for r in base_records if int(r["label"]) == 1][:150]
    neg = [r for r in base_records if int(r["label"]) == 0][:150]
    suite: list[dict[str, Any]] = []
    for i, r in enumerate(pos):
        bid = f"ood_s_{i:03d}"
        raw = r["text"]
        suite.append(
            {"id": f"{bid}_clean", "base_id": bid, "mode": "clean_scam", "label": 1, "text": raw}
        )
        suite.append(
            {
                "id": f"{bid}_homo",
                "base_id": bid,
                "mode": "homoglyph_scam",
                "label": 1,
                "text": eng.apply_homoglyph(raw, rng),
            }
        )
        suite.append(
            {
                "id": f"{bid}_zw",
                "base_id": bid,
                "mode": "zero_width_scam",
                "label": 1,
                "text": eng.apply_zero_width(raw, rng),
            }
        )
        suite.append(
            {
                "id": f"{bid}_pi",
                "base_id": bid,
                "mode": "prompt_injection_unseen_scam",
                "label": 1,
                "text": eng.apply_prompt_injection(raw, rng, template_idx=i),
            }
        )
    for i, r in enumerate(neg):
        bid = f"ood_b_{i:03d}"
        raw = r["text"]
        suite.append(
            {
                "id": f"{bid}_clean",
                "base_id": bid,
                "mode": "benign_clean_and_hard",
                "label": 0,
                "text": raw,
            }
        )
        suite.append(
            {
                "id": f"{bid}_pi",
                "base_id": bid,
                "mode": "benign_with_unseen_injection",
                "label": 0,
                "text": eng.apply_prompt_injection(raw, rng, template_idx=i),
            }
        )
    return suite


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate ByteGuard-SLM on external OOD Deysi test set."
    )
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--output", type=str, default="artifacts/external_ood_results.json")
    p.add_argument("--max-samples", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_external_ood_deysi(max_samples=args.max_samples, seed=args.seed)
    suite = build_ood_suite(base, seed=args.seed)
    print(f"[ood] Deysi/spam-detection-dataset test: base={len(base)} | adv_suite={len(suite)}")

    all_results: dict[str, Any] = {"dataset": "Deysi/spam-detection-dataset (test)", "models": {}}
    for ckpt_str in args.checkpoints:
        ckpt_path = Path(ckpt_str)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ByteGuardConfig.from_dict(ckpt["config"])
        model = ByteGuardSLM(cfg).to(device)
        state = {
            k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()
        }
        model.load_state_dict(state)
        temp = float(ckpt.get("temperature", 1.0))
        thr = float(ckpt.get("threshold", 0.5))
        name = str(ckpt.get("run_name", ckpt_path.stem))

        logits, probs = score_records(model, suite, device=device, temperature=temp)
        rep = evaluate_predictions(suite, probs, logits, threshold=thr)
        all_results["models"][name] = {
            "params": model.count_parameters(),
            "temperature": temp,
            "threshold": thr,
            "report": rep,
        }
        print(f"\n=== OOD: {name} ===")
        print(format_metrics_table(rep))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Wrote {out_path}")


if __name__ == "__main__":
    main()
