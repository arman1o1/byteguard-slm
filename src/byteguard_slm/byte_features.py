"""Deterministic UTF-8 byte-class priors and pure-Python Unicode forensic scanner."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from byteguard_slm.tokenizer import VOCAB_SIZE

# 8 binary structural features per byte ID (0..255 plus 4 special tokens).
# [is_ascii_lower, is_ascii_upper, is_ascii_digit, is_url_syntax,
#  is_ws_or_ctrl, is_utf8_cont, is_utf8_2byte_lead, is_utf8_3_4byte_lead]
NUM_BYTE_FEATURES = 8

_URL_SYNTAX_BYTES = frozenset(b":/?#[]@!$&'()*+,;=-._~%")

INVISIBLE_CODEPOINTS: dict[int, str] = {
    0x00AD: "SHY",
    0x034F: "CGJ",
    0x061C: "ALM",
    0x180E: "MVS",
    0x200B: "ZWSP",
    0x200C: "ZWNJ",
    0x200D: "ZWJ",
    0x200E: "LRM",
    0x200F: "RLM",
    0x202A: "LRE",
    0x202B: "RLE",
    0x202C: "PDF",
    0x202D: "LRO",
    0x202E: "RLO",
    0x2060: "WJ",
    0x2061: "FA",
    0x2062: "IT",
    0x2063: "IS",
    0x2064: "IP",
    0x2066: "LRI",
    0x2067: "RLI",
    0x2068: "FSI",
    0x2069: "PDI",
    0xFE0E: "VS15",
    0xFE0F: "VS16",
    0xFEFF: "BOM",
}

_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+"
    r"|(?:[a-zA-Z0-9\u0080-\uFFFF-]+\.)+(?:com|net|org|io|co|xyz|top|info|biz|ru|cn|tk|ml|ga|cf|gq|click|link|shop|live|online|site|vip|app|dev|me|in|uk|us|de|fr|es|pay|support|secure)(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[^\s/\\:?#&=@\"'<>()\[\]{},;!]+")


def build_byte_class_table() -> list[list[float]]:
    """Build deterministic [260, 8] UTF-8 structural byte-class table."""
    table: list[list[float]] = []
    for byte_id in range(VOCAB_SIZE):
        if byte_id >= 256:
            table.append([0.0] * NUM_BYTE_FEATURES)
            continue
        is_lower = 1.0 if ord("a") <= byte_id <= ord("z") else 0.0
        is_upper = 1.0 if ord("A") <= byte_id <= ord("Z") else 0.0
        is_digit = 1.0 if ord("0") <= byte_id <= ord("9") else 0.0
        is_url = 1.0 if byte_id in _URL_SYNTAX_BYTES else 0.0
        is_ws_ctrl = 1.0 if (byte_id <= 0x20 or byte_id == 0x7F) else 0.0
        is_cont = 1.0 if 0x80 <= byte_id <= 0xBF else 0.0
        is_2b = 1.0 if 0xC2 <= byte_id <= 0xDF else 0.0
        is_34b = 1.0 if 0xE0 <= byte_id <= 0xF4 else 0.0
        table.append([is_lower, is_upper, is_digit, is_url, is_ws_ctrl, is_cont, is_2b, is_34b])
    return table


def _char_script_category(ch: str) -> str:
    cp = ord(ch)
    if cp < 0x80:
        if ch.isalpha():
            return "LATIN"
        return "ASCII_OTHER"
    if 0x0400 <= cp <= 0x04FF or 0x0500 <= cp <= 0x052F:
        return "CYRILLIC"
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return "GREEK"
    if 0x1D400 <= cp <= 0x1D7FF:
        return "MATH_ALNUM"
    if 0xFF01 <= cp <= 0xFF60:
        return "FULLWIDTH"
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF:
        return "LATIN_EXT"
    name = unicodedata.name(ch, "")
    if "CYRILLIC" in name:
        return "CYRILLIC"
    if "GREEK" in name:
        return "GREEK"
    if "LATIN" in name:
        return "LATIN_EXT"
    if "MATHEMATICAL" in name:
        return "MATH_ALNUM"
    if "FULLWIDTH" in name:
        return "FULLWIDTH"
    if ch.isalpha():
        return "OTHER_ALPHA"
    return "OTHER"


def inspect_unicode_forensics(text: str) -> dict[str, Any]:
    """Scan text for invisible/BiDi codepoints, homoglyph scripts, punycode, and URLs.

    Used strictly for diagnostic reporting and auxiliary tagging, never as model rules.
    """
    invisible_hits: list[dict[str, Any]] = []
    homoglyph_hits: list[dict[str, Any]] = []
    scripts_seen: set[str] = set()

    for idx, ch in enumerate(text):
        cp = ord(ch)
        if cp in INVISIBLE_CODEPOINTS or unicodedata.category(ch) == "Cf":
            label = INVISIBLE_CODEPOINTS.get(cp, unicodedata.name(ch, f"U+{cp:04X}"))
            invisible_hits.append(
                {
                    "index": idx,
                    "codepoint": f"U+{cp:04X}",
                    "label": label,
                    "utf8_hex": ch.encode("utf-8").hex(" "),
                }
            )
            continue

        script = _char_script_category(ch)
        if script in ("CYRILLIC", "GREEK", "MATH_ALNUM", "FULLWIDTH", "LATIN_EXT"):
            scripts_seen.add(script)
            homoglyph_hits.append(
                {
                    "index": idx,
                    "char": ch,
                    "codepoint": f"U+{cp:04X}",
                    "script": script,
                    "name": unicodedata.name(ch, "UNKNOWN"),
                }
            )
        elif script == "LATIN":
            scripts_seen.add("LATIN")

    # Detect mixed-script tokens and classic ASCII visual confusables like paypaI or arnazon.
    mixed_script_tokens: list[str] = []
    ascii_confusable_tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        tok_scripts = {
            _char_script_category(c)
            for c in tok
            if _char_script_category(c)
            in ("LATIN", "CYRILLIC", "GREEK", "MATH_ALNUM", "FULLWIDTH", "LATIN_EXT")
        }
        if len(tok_scripts) > 1:
            mixed_script_tokens.append(tok)
        # Flag capital I sandwiched inside lowercase letters (e.g., paypaI, appIe)
        if re.search(r"[a-z]I[a-z\.]", tok) or re.search(r"^[a-z]+I$", tok):
            ascii_confusable_tokens.append(tok)

    urls = [m.group(0) for m in _URL_RE.finditer(text)]
    has_punycode = "xn--" in text.lower()
    has_homoglyph = bool(homoglyph_hits or ascii_confusable_tokens or has_punycode)

    return {
        "has_invisible": bool(invisible_hits),
        "invisible_count": len(invisible_hits),
        "invisible_hits": invisible_hits[:32],
        "has_homoglyph": has_homoglyph,
        "homoglyph_count": len(homoglyph_hits),
        "homoglyph_hits": homoglyph_hits[:32],
        "mixed_script_tokens": mixed_script_tokens[:16],
        "ascii_confusable_tokens": ascii_confusable_tokens[:16],
        "has_punycode": has_punycode,
        "scripts_seen": sorted(scripts_seen),
        "urls": urls[:16],
    }
