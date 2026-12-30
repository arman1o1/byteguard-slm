"""Local CLI demo for ByteGuard-SLM (PyTorch .pt or ONNX .onnx)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from byteguard_slm.byte_features import inspect_unicode_forensics  # noqa: E402
from byteguard_slm.metrics import sigmoid  # noqa: E402
from byteguard_slm.model import TAG_NAMES, ByteGuardConfig, ByteGuardSLM  # noqa: E402
from byteguard_slm.tokenizer import encode_text_with_offsets  # noqa: E402


def _run_pt(
    model_path: Path, text: str
) -> tuple[float, list[float], list[float], float, float, float]:
    import torch

    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    cfg = ByteGuardConfig.from_dict(ckpt["config"])
    model = ByteGuardSLM(cfg)
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)
    model.eval()
    temp = float(ckpt.get("temperature", 1.0))
    thr = float(ckpt.get("threshold", 0.5))

    enc = encode_text_with_offsets(text, max_seq_len=cfg.max_seq_len)
    ids_t = torch.tensor([enc["input_ids"]], dtype=torch.long)
    mask_t = torch.tensor([enc["attention_mask"]], dtype=torch.long)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(ids_t, mask_t)
    ms = (time.perf_counter() - t0) * 1000.0
    logit = float(out["scam_logit"][0].item())
    tags = [sigmoid(float(x)) for x in out["tag_logits"][0].tolist()]
    sal = out["byte_saliency"][0].tolist()
    return logit, tags, sal, temp, thr, ms


def _run_onnx(
    model_path: Path,
    text: str,
    temp: float,
    thr: float,
    max_seq_len: int,
) -> tuple[float, list[float], list[float], float, float, float]:
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    enc = encode_text_with_offsets(text, max_seq_len=max_seq_len)
    x_ids = np.array([enc["input_ids"]], dtype=np.int64)
    x_mask = np.array([enc["attention_mask"]], dtype=np.int64)
    t0 = time.perf_counter()
    scam_logit, tag_logits, sal = sess.run(None, {"input_ids": x_ids, "attention_mask": x_mask})
    ms = (time.perf_counter() - t0) * 1000.0
    logit = float(scam_logit[0])
    tags = [sigmoid(float(x)) for x in tag_logits[0].tolist()]
    return logit, tags, sal[0].tolist(), temp, thr, ms


def _top_char_spans(text: str, saliency: list[float], max_seq_len: int = 512) -> list[str]:
    enc = encode_text_with_offsets(text, max_seq_len=max_seq_len)
    char_scores = [0.0] * len(text)
    for score, (s, e) in zip(saliency, enc["char_spans"], strict=True):
        if s >= 0 and e > s:
            for ci in range(s, min(e, len(text))):
                if score > char_scores[ci]:
                    char_scores[ci] = score
    active = [i for i, sc in enumerate(char_scores) if sc >= 0.72]
    if not active:
        return []
    spans: list[str] = []
    start = prev = active[0]
    for idx in active[1:]:
        if idx <= prev + 1:
            prev = idx
        else:
            spans.append(text[start : prev + 1].replace("\n", " "))
            start = prev = idx
    spans.append(text[start : prev + 1].replace("\n", " "))
    return [sp for sp in spans if sp.strip()][:6]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect scam/phishing scores and Unicode forensics.")
    p.add_argument("--model", type=str, required=True, help="Path to .pt or .onnx model.")
    p.add_argument("--temperature", type=float, default=1.0, help="Used for .onnx models.")
    p.add_argument("--threshold", type=float, default=0.5, help="Used for .onnx models.")
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("messages", nargs="+")
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    mpath = Path(args.model)
    for msg in args.messages:
        if mpath.suffix == ".onnx":
            logit, tag_probs, sal, temp, thr, ms = _run_onnx(
                mpath, msg, args.temperature, args.threshold, args.max_seq_len
            )
        else:
            logit, tag_probs, sal, temp, thr, ms = _run_pt(mpath, msg)
        prob = sigmoid(logit / max(1e-4, temp))
        verdict = "SCAM / PHISHING" if prob >= thr else "SAFE"
        active_tags = [
            f"{name}({p:.2f})" for name, p in zip(TAG_NAMES, tag_probs, strict=True) if p >= 0.5
        ]
        forensics = inspect_unicode_forensics(msg)
        hot = _top_char_spans(msg, sal, max_seq_len=args.max_seq_len)
        print("-" * 72)
        print(f"Input   : {msg[:140]!r}{'...' if len(msg) > 140 else ''}")
        print(
            f"Verdict : {verdict} | prob={prob:.4f} "
            f"(thr={thr:.3f}, logit={logit:.2f}) | {ms:.2f} ms"
        )
        print(f"Tags    : {', '.join(active_tags) if active_tags else 'none'}")
        if forensics["has_invisible"] or forensics["has_homoglyph"]:
            print(
                f"Unicode : invisible={forensics['invisible_count']} "
                f"homoglyphs={forensics['homoglyph_count']} "
                f"mixed_tokens={forensics['mixed_script_tokens']} "
                f"ascii_conf={forensics['ascii_confusable_tokens']}"
            )
        if hot:
            print(f"HotSpans: {hot}")


if __name__ == "__main__":
    main()
