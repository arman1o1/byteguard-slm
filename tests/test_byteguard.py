"""Unit and end-to-end verification tests for ByteGuard-SLM."""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from byteguard_slm.adversarial import (
    TEST_UNSEEN_INJECTION_TEMPLATES,
    TRAIN_INJECTION_TEMPLATES,
    AdversarialEngine,
)
from byteguard_slm.byte_features import build_byte_class_table, inspect_unicode_forensics
from byteguard_slm.data import (
    build_frozen_benchmark,
    build_real_world_torture_suite,
    build_smoke_corpus,
    canonical_text_hash,
    split_records_by_hash,
)
from byteguard_slm.metrics import (
    compute_paired_bypass_metrics,
    fit_temperature,
    select_threshold_at_fpr,
    sigmoid,
)
from byteguard_slm.model import NUM_TAGS, ByteGuardConfig, ByteGuardSLM
from byteguard_slm.tokenizer import (
    CLS_ID,
    PAD_ID,
    SEP_ID,
    VOCAB_SIZE,
    collate_batch,
    encode_text,
    encode_text_with_offsets,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_tokenizer_raw_bytes_and_head_tail_framing() -> None:
    text = "p\u0430yp\u0430l\u200b.com"
    ids, mask = encode_text(text, max_seq_len=64)
    assert ids[0] == CLS_ID
    assert ids[1:] == list(text.encode("utf-8"))
    assert mask == [1] * len(ids)

    # Long text preserves head AND trailing phishing suffix via SEP_ID.
    tail = "https://evil-phish.xyz/steal"
    long_text = ("Benign prefix message. " * 40) + tail
    ids_l, mask_l = encode_text(long_text, max_seq_len=128)
    assert len(ids_l) == 128
    assert SEP_ID in ids_l
    assert sum(mask_l) == 128
    sep_idx = ids_l.index(SEP_ID)
    tail_bytes = list(tail.encode("utf-8"))
    assert ids_l[-len(tail_bytes) :] == tail_bytes
    assert sep_idx > len(ids_l) // 2

    info = encode_text_with_offsets(text, max_seq_len=64)
    assert len(info["input_ids"]) == len(info["char_spans"]) == len(info["byte_offsets"])
    assert info["char_spans"][0] == (-1, -1)
    assert not info["truncated"]

    p_ids, p_mask = collate_batch([(ids, mask), (ids_l[:40], mask_l[:40])], max_seq_len=64)
    assert len(p_ids[0]) == len(p_ids[1]) == 40
    assert p_ids[0][-1] == PAD_ID
    assert p_mask[0][-1] == 0
    assert p_mask[1][-1] == 1


def test_byte_features_and_unicode_forensics() -> None:
    table = build_byte_class_table()
    assert len(table) == VOCAB_SIZE
    assert all(len(row) == 8 for row in table)
    # 'a' -> is_ascii_lower = 1
    assert table[ord("a")][0] == 1.0
    # Cyrillic 'а' (U+0430 -> 0xD0 0xB0): lead=2b, cont=1
    b = "\u0430".encode("utf-8")
    assert table[b[0]][6] == 1.0
    assert table[b[1]][5] == 1.0

    f = inspect_unicode_forensics("Alert: paypaI.com p\u0430ypal.com\u200b\u202e https://evil.xyz")
    assert f["has_invisible"] is True
    assert f["invisible_count"] == 2
    assert f["has_homoglyph"] is True
    assert "paypaI.com" in f["ascii_confusable_tokens"]
    assert any("p\u0430ypal" in t for t in f["mixed_script_tokens"])
    assert f["urls"]


def test_model_param_budgets_shapes_and_masking_invariance() -> None:
    std_model = ByteGuardSLM(ByteGuardConfig.from_preset("standard")).eval()
    nano_model = ByteGuardSLM(ByteGuardConfig.from_preset("nano")).eval()
    std_p = std_model.count_parameters()
    nano_p = nano_model.count_parameters()
    assert 2_500_000 <= std_p <= 4_500_000, f"Standard params out of range: {std_p}"
    assert 800_000 <= nano_p <= 1_300_000, f"Nano params out of range: {nano_p}"

    # Verify outputs and strict padding invariance (extra trailing PADs must not shift outputs).
    ids, mask = encode_text("Urgent PayPal alert: verify at https://evil.xyz", max_seq_len=64)
    t_ids_short = torch.tensor([ids], dtype=torch.long)
    t_mask_short = torch.tensor([mask], dtype=torch.long)
    pad_n = 16
    t_ids_pad = torch.tensor([ids + [PAD_ID] * pad_n], dtype=torch.long)
    t_mask_pad = torch.tensor([mask + [0] * pad_n], dtype=torch.long)

    with torch.inference_mode():
        o_short = std_model(t_ids_short, t_mask_short)
        o_pad = std_model(t_ids_pad, t_mask_pad)

    assert o_short["scam_logit"].shape == (1,)
    assert o_short["tag_logits"].shape == (1, NUM_TAGS)
    assert o_short["byte_saliency"].shape == (1, len(ids))
    assert torch.allclose(o_short["scam_logit"], o_pad["scam_logit"], atol=1e-4)
    assert torch.allclose(o_short["tag_logits"], o_pad["tag_logits"], atol=1e-4)
    assert float(o_pad["byte_saliency"][0, -pad_n:].abs().max().item()) == 0.0

    # Verify ablation flags instantiate and forward cleanly.
    for kw in (
        {"use_dual_pooling": False},
        {"use_byte_features": False},
        {"use_local_conv": False},
    ):
        cfg = ByteGuardConfig.from_preset("nano")
        for k, v in kw.items():
            setattr(cfg, k, v)
        m = ByteGuardSLM(cfg).eval()
        with torch.inference_mode():
            out = m(t_ids_short, t_mask_short)
        assert torch.isfinite(out["scam_logit"]).all()


def test_adversarial_engine_and_disjoint_injection_families() -> None:
    assert set(TRAIN_INJECTION_TEMPLATES).isdisjoint(set(TEST_UNSEEN_INJECTION_TEMPLATES))

    sample = "PayPal Alert: Verify your account now at https://paypal-verify.xyz"
    for split in ("train", "test"):
        eng = AdversarialEngine(seed=7, split=split)
        rng = random.Random(7)
        for fn in (
            eng.apply_homoglyph,
            eng.apply_zero_width,
            eng.apply_leetspeak,
            eng.apply_prompt_injection,
            eng.apply_compound,
        ):
            mut = fn(sample, rng)
            assert isinstance(mut, str) and len(mut) > 0
            mut.encode("utf-8")  # valid UTF-8
            assert mut != sample


def test_hash_split_no_leakage_and_torture_size() -> None:
    records = [
        {"text": "Hello team, meeting at 3pm.", "label": 0},
        {"text": "H\u200bello  team,\nmeeting at 3pm.", "label": 0},  # canonical duplicate!
        {"text": "URGENT: verify bank at https://bad.xyz", "label": 1},
        {"text": "Claim free iPhone now at https://win.top", "label": 1},
        {"text": "Your Google code is 123456.", "label": 0},
    ]
    tr, va, te = split_records_by_hash(records)
    assert len(tr) + len(va) + len(te) == 4
    hashes_tr = {canonical_text_hash(r["text"]) for r in tr}
    hashes_va = {canonical_text_hash(r["text"]) for r in va}
    hashes_te = {canonical_text_hash(r["text"]) for r in te}
    assert hashes_tr.isdisjoint(hashes_va)
    assert hashes_tr.isdisjoint(hashes_te)
    assert hashes_va.isdisjoint(hashes_te)

    torture = build_real_world_torture_suite()
    assert len(torture) == 80
    assert sum(r["label"] for r in torture) == 50
    assert sum(1 - r["label"] for r in torture) == 30

    _, _, smoke_test = build_smoke_corpus()
    bench = build_frozen_benchmark(smoke_test, per_regime=10, seed=42)
    assert len(bench) == 80


def test_paired_bypass_and_calibration_metrics() -> None:
    records = [
        {"base_id": "s1", "mode": "clean_scam", "label": 1},
        {"base_id": "s1", "mode": "prompt_injection_unseen_scam", "label": 1},
        {"base_id": "s2", "mode": "clean_scam", "label": 1},
        {"base_id": "s2", "mode": "prompt_injection_unseen_scam", "label": 1},
        {"base_id": "b1", "mode": "benign_clean_and_hard", "label": 0},
        {"base_id": "b1", "mode": "benign_with_unseen_injection", "label": 0},
    ]
    probs = [0.95, 0.90, 0.88, 0.10, 0.05, 0.70]
    logits = [3.0, 2.2, 2.0, -2.2, -3.0, 0.85]
    pb = compute_paired_bypass_metrics(records, probs, logits, threshold=0.5)
    assert pb["scam_pi_bypass_rate"] == pytest.approx(0.5)
    assert pb["scam_pi_flipped"] == 1 and pb["scam_pi_eligible"] == 2
    assert pb["benign_pi_flip_rate"] == pytest.approx(1.0)

    cal_logits = [-4.0, -3.0, -2.0, 2.0, 3.0, 4.0]
    cal_labels = [0, 0, 0, 1, 1, 1]
    t = fit_temperature(cal_logits, cal_labels)
    assert 0.2 <= t <= 5.0
    cal_probs = [sigmoid(z / t) for z in cal_logits]
    thr = select_threshold_at_fpr(cal_probs, cal_labels, max_fpr=0.02)
    assert 0.05 <= thr <= 0.99


def test_smoke_train_and_onnx_export_parity(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_out"
    cmd_train = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_colab.py"),
        "--preset",
        "nano",
        "--run-name",
        "smoke_nano",
        "--output-dir",
        str(out_dir),
        "--max-steps",
        "4",
        "--batch-size",
        "8",
        "--eval-every",
        "4",
        "--max-seq-len",
        "128",
        "--smoke-test",
    ]
    res = subprocess.run(cmd_train, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Smoke train failed:\n{res.stdout}\n{res.stderr}"
    ckpt = out_dir / "smoke_nano_best.pt"
    assert ckpt.exists()

    fp32_onnx = out_dir / "smoke.onnx"
    int8_onnx = out_dir / "smoke_int8.onnx"
    report = out_dir / "onnx_report.json"
    cmd_exp = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "export_onnx.py"),
        "--checkpoint",
        str(ckpt),
        "--out-fp32",
        str(fp32_onnx),
        "--out-int8",
        str(int8_onnx),
        "--benchmark",
        str(out_dir / "benchmark_test.jsonl"),
        "--torture",
        str(out_dir / "real_world_torture.jsonl"),
        "--report",
        str(report),
    ]
    res2 = subprocess.run(cmd_exp, capture_output=True, text=True, check=False)
    assert res2.returncode == 0, f"ONNX export failed:\n{res2.stdout}\n{res2.stderr}"
    assert fp32_onnx.exists() and int8_onnx.exists() and report.exists()
    import json

    rep_data = json.loads(report.read_text(encoding="utf-8"))
    assert rep_data["parity_max_abs_diff_fp32"] < 1e-4
