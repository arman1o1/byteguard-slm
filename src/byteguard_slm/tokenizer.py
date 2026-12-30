"""Raw UTF-8 byte tokenizer with head+tail framing and character-span offsets."""

from __future__ import annotations

from typing import Any

PAD_ID = 256
CLS_ID = 257
SEP_ID = 258
MASK_ID = 259
VOCAB_SIZE = 260
DEFAULT_MAX_SEQ_LEN = 512


def _frame_byte_indices(
    raw_len: int,
    max_seq_len: int,
) -> tuple[list[int], int]:
    """Return raw byte indices (with -1 placeholder for SEP) for head+tail framing."""
    if max_seq_len < 4:
        raise ValueError(f"max_seq_len must be >= 4, got {max_seq_len}")
    budget = max_seq_len - 1  # reserve slot 0 for CLS_ID
    if raw_len <= budget:
        return list(range(raw_len)), 0

    content_budget = max_seq_len - 2  # reserve CLS_ID and SEP_ID
    head_len = int(content_budget * 0.75)
    tail_len = content_budget - head_len
    head_idx = list(range(head_len))
    tail_idx = list(range(raw_len - tail_len, raw_len))
    return head_idx + [-1] + tail_idx, 1


def encode_text(
    text: str,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> tuple[list[int], list[int]]:
    """Encode raw UTF-8 bytes with ZERO normalization or invisible-char stripping.

    Long inputs use head+tail framing (75% head + [SEP] + 25% tail) so trailing
    phishing links or injected suffixes are preserved inside the context window.
    """
    raw = text.encode("utf-8", errors="replace")
    framed_indices, _ = _frame_byte_indices(len(raw), max_seq_len)
    input_ids = [CLS_ID]
    for idx in framed_indices:
        if idx == -1:
            input_ids.append(SEP_ID)
        else:
            input_ids.append(raw[idx])
    attention_mask = [1] * len(input_ids)
    return input_ids, attention_mask


def encode_text_with_offsets(
    text: str,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> dict[str, Any]:
    """Encode text and map each sequence slot back to its Python char span (start, end).

    Special tokens (CLS, SEP, PAD) receive span (-1, -1).
    """
    byte_values: list[int] = []
    byte_to_char: list[tuple[int, int]] = []
    for char_idx, ch in enumerate(text):
        encoded = ch.encode("utf-8", errors="replace")
        for b in encoded:
            byte_values.append(b)
            byte_to_char.append((char_idx, char_idx + 1))

    framed_indices, truncated = _frame_byte_indices(len(byte_values), max_seq_len)
    input_ids = [CLS_ID]
    spans: list[tuple[int, int]] = [(-1, -1)]
    byte_offsets: list[int] = [-1]
    for idx in framed_indices:
        if idx == -1:
            input_ids.append(SEP_ID)
            spans.append((-1, -1))
            byte_offsets.append(-1)
        else:
            input_ids.append(byte_values[idx])
            spans.append(byte_to_char[idx])
            byte_offsets.append(idx)

    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "char_spans": spans,
        "byte_offsets": byte_offsets,
        "truncated": bool(truncated),
        "raw_byte_len": len(byte_values),
    }


def collate_batch(
    batch: list[tuple[list[int], list[int]]],
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    pad_to_max: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pad a batch of (input_ids, attention_mask) sequences to batch max or max_seq_len."""
    if not batch:
        return [], []
    if pad_to_max:
        target_len = max_seq_len
    else:
        target_len = min(max_seq_len, max(len(ids) for ids, _ in batch))

    padded_ids: list[list[int]] = []
    padded_masks: list[list[int]] = []
    for ids, mask in batch:
        cur_ids = ids[:target_len]
        cur_mask = mask[:target_len]
        pad_len = target_len - len(cur_ids)
        if pad_len > 0:
            cur_ids = cur_ids + [PAD_ID] * pad_len
            cur_mask = cur_mask + [0] * pad_len
        padded_ids.append(cur_ids)
        padded_masks.append(cur_mask)
    return padded_ids, padded_masks
