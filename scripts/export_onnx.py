"""Export ByteGuard-SLM to ONNX opset-17 (FP32 + dynamic INT8), check parity & CPU latency."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from byteguard_slm.metrics import evaluate_predictions, sigmoid  # noqa: E402
from byteguard_slm.model import ByteGuardConfig, ByteGuardSLM  # noqa: E402
from byteguard_slm.tokenizer import PAD_ID, encode_text  # noqa: E402


class ByteGuardONNXWrapper(nn.Module):
    def __init__(self, model: ByteGuardSLM) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(input_ids, attention_mask)
        return out["scam_logit"], out["tag_logits"], out["byte_saliency"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_checkpoint(path: Path) -> tuple[ByteGuardSLM, float, float]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ByteGuardConfig.from_dict(ckpt["config"])
    model = ByteGuardSLM(cfg)
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)
    model.eval()
    temp = float(ckpt.get("temperature", 1.0))
    thr = float(ckpt.get("threshold", 0.5))
    return model, temp, thr


def _eval_onnx_session(
    sess: ort.InferenceSession,
    records: list[dict[str, Any]],
    max_seq_len: int,
    temperature: float,
    threshold: float,
) -> tuple[dict[str, Any], list[float]]:
    logits: list[float] = []
    probs: list[float] = []
    latencies_ms: list[float] = []
    for rec in records:
        ids, mask = encode_text(str(rec["text"]), max_seq_len=max_seq_len)
        x_ids = np.array([ids], dtype=np.int64)
        x_mask = np.array([mask], dtype=np.int64)
        t0 = time.perf_counter()
        scam_logit, _, _ = sess.run(None, {"input_ids": x_ids, "attention_mask": x_mask})
        dt = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt)
        z = float(scam_logit[0])
        logits.append(z)
        probs.append(sigmoid(z / max(1e-4, temperature)))
    rep = evaluate_predictions(records, probs, logits, threshold=threshold)
    return rep, latencies_ms


def _latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export ByteGuard-SLM to ONNX FP32 + INT8.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out-fp32", type=str, required=True)
    p.add_argument("--out-int8", type=str, required=True)
    p.add_argument("--benchmark", type=str, default=None)
    p.add_argument("--torture", type=str, default=None)
    p.add_argument("--report", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    out_fp32 = Path(args.out_fp32)
    out_int8 = Path(args.out_int8)
    out_fp32.parent.mkdir(parents=True, exist_ok=True)
    out_int8.parent.mkdir(parents=True, exist_ok=True)

    model, temp, thr = load_checkpoint(ckpt_path)
    wrapper = ByteGuardONNXWrapper(model).eval()

    dummy_ids = torch.full((1, 64), PAD_ID, dtype=torch.long)
    dummy_ids[0, :32] = torch.randint(32, 122, (32,), dtype=torch.long)
    dummy_mask = torch.zeros((1, 64), dtype=torch.long)
    dummy_mask[0, :32] = 1

    export_kwargs: dict[str, Any] = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(out_fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["scam_logit", "tag_logits", "byte_saliency"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "scam_logit": {0: "batch"},
            "tag_logits": {0: "batch"},
            "byte_saliency": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        do_constant_folding=True,
        **export_kwargs,
    )
    onnx_model = onnx.load(str(out_fp32))
    onnx.checker.check_model(onnx_model)

    # Quantize linear projections (MatMul/Gemm) to QUInt8; keep small depthwise convs FP32.
    quantize_dynamic(
        model_input=str(out_fp32),
        model_output=str(out_int8),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )

    so1 = ort.SessionOptions()
    so1.intra_op_num_threads = 1
    so1.inter_op_num_threads = 1
    sess_fp32_t1 = ort.InferenceSession(str(out_fp32), so1, providers=["CPUExecutionProvider"])
    sess_int8_t1 = ort.InferenceSession(str(out_int8), so1, providers=["CPUExecutionProvider"])

    so2 = ort.SessionOptions()
    so2.intra_op_num_threads = 2
    so2.inter_op_num_threads = 1
    sess_int8_t2 = ort.InferenceSession(str(out_int8), so2, providers=["CPUExecutionProvider"])

    # Numerical parity checks across diverse inputs (clean, homoglyph, ZWSP, max_len).
    parity_samples = [
        "Your Google verification code is 482910.",
        "PayPal alert: verify at https://p\u0430yp\u0430l-check.xyz",
        "U\u200br\u200cg\u202ee\u200dn\ufefft: claim airdrop now!",
        ("A" * 600) + " https://evil-phish.xyz",
    ]
    max_diff_fp32 = 0.0
    max_diff_int8 = 0.0
    for txt in parity_samples:
        ids, mask = encode_text(txt, max_seq_len=model.config.max_seq_len)
        t_ids = torch.tensor([ids], dtype=torch.long)
        t_mask = torch.tensor([mask], dtype=torch.long)
        with torch.inference_mode():
            ref_logit = float(model(t_ids, t_mask)["scam_logit"][0].item())
        o32 = float(
            sess_fp32_t1.run(
                None,
                {
                    "input_ids": np.array([ids], np.int64),
                    "attention_mask": np.array([mask], np.int64),
                },
            )[0][0]
        )
        o8 = float(
            sess_int8_t1.run(
                None,
                {
                    "input_ids": np.array([ids], np.int64),
                    "attention_mask": np.array([mask], np.int64),
                },
            )[0][0]
        )
        max_diff_fp32 = max(max_diff_fp32, abs(ref_logit - o32))
        max_diff_int8 = max(max_diff_int8, abs(ref_logit - o8))

    report: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "params": model.count_parameters(),
        "temperature": temp,
        "threshold": thr,
        "fp32_bytes": out_fp32.stat().st_size,
        "int8_bytes": out_int8.stat().st_size,
        "fp32_mb": round(out_fp32.stat().st_size / (1024 * 1024), 3),
        "int8_mb": round(out_int8.stat().st_size / (1024 * 1024), 3),
        "parity_max_abs_diff_fp32": float(max_diff_fp32),
        "parity_max_abs_diff_int8": float(max_diff_int8),
    }

    if args.benchmark:
        bench = read_jsonl(Path(args.benchmark))
        # Warmup
        w_ids, w_mask = encode_text(bench[0]["text"], max_seq_len=model.config.max_seq_len)
        for s in (sess_fp32_t1, sess_int8_t1, sess_int8_t2):
            for _ in range(5):
                s.run(
                    None,
                    {
                        "input_ids": np.array([w_ids], np.int64),
                        "attention_mask": np.array([w_mask], np.int64),
                    },
                )

        fp32_rep, fp32_lat = _eval_onnx_session(
            sess_fp32_t1, bench, model.config.max_seq_len, temp, thr
        )
        int8_rep, int8_lat_t1 = _eval_onnx_session(
            sess_int8_t1, bench, model.config.max_seq_len, temp, thr
        )
        _, int8_lat_t2 = _eval_onnx_session(
            sess_int8_t2, bench, model.config.max_seq_len, temp, thr
        )
        report["frozen_bench_fp32"] = fp32_rep
        report["frozen_bench_int8"] = int8_rep
        report["latency_fp32_t1"] = _latency_summary(fp32_lat)
        report["latency_int8_t1"] = _latency_summary(int8_lat_t1)
        report["latency_int8_t2"] = _latency_summary(int8_lat_t2)

    if args.torture:
        tort = read_jsonl(Path(args.torture))
        tort_fp32, _ = _eval_onnx_session(sess_fp32_t1, tort, model.config.max_seq_len, temp, thr)
        tort_int8, _ = _eval_onnx_session(sess_int8_t1, tort, model.config.max_seq_len, temp, thr)
        report["torture_fp32"] = tort_fp32
        report["torture_int8"] = tort_int8

    if args.report:
        rpath = Path(args.report)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[onnx] FP32={report['fp32_mb']} MB (max_diff={max_diff_fp32:.2e}) | "
        f"INT8={report['int8_mb']} MB (max_diff={max_diff_int8:.2e})"
    )
    if "latency_int8_t1" in report:
        print(
            f"[bench] t=1 INT8 mean={report['latency_int8_t1']['mean_ms']} ms | "
            f"p50={report['latency_int8_t1']['p50_ms']} ms | "
            f"p95={report['latency_int8_t1']['p95_ms']} ms | "
            f"adv_rec={report['frozen_bench_int8']['adversarial_scam_recall']:.4f} | "
            f"fpr={report['frozen_bench_int8']['overall']['fpr']:.4f} | "
            f"pi_bypass={report['frozen_bench_int8']['paired_bypass']['scam_pi_bypass_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
