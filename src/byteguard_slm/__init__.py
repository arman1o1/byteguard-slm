"""ByteGuard-SLM: Prompt-injection-proof byte-level scam and phishing guard."""

from byteguard_slm.model import NUM_TAGS, TAG_NAMES, ByteGuardConfig, ByteGuardSLM
from byteguard_slm.tokenizer import (
    CLS_ID,
    DEFAULT_MAX_SEQ_LEN,
    MASK_ID,
    PAD_ID,
    SEP_ID,
    VOCAB_SIZE,
    collate_batch,
    encode_text,
    encode_text_with_offsets,
)

__all__ = [
    "ByteGuardConfig",
    "ByteGuardSLM",
    "CLS_ID",
    "DEFAULT_MAX_SEQ_LEN",
    "MASK_ID",
    "NUM_TAGS",
    "PAD_ID",
    "SEP_ID",
    "TAG_NAMES",
    "VOCAB_SIZE",
    "collate_batch",
    "encode_text",
    "encode_text_with_offsets",
]
