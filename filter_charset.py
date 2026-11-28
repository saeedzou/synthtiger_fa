#!/usr/bin/env python3
"""Filter a corpus to keep only lines with allowed characters.

This script removes lines containing characters outside the character sets
defined in constants.py. Run it after normalize_corpus.py and before prep_fonts.py:

    # Keep both Persian and English (default)
    python filter_charset.py corpus/fa.norm.txt --out corpus/fa.filtered.txt

    # Keep only Persian characters
    python filter_charset.py corpus/fa.norm.txt --out corpus/fa.filtered.txt --mode persian-only

Modes:
    persian+english  - Keep Persian and English characters (default)
    persian-only     - Keep only Persian characters
"""
import argparse
import sys
from pathlib import Path

from tqdm import tqdm

# Import character sets from constants
from constants import (
    PERSIAN_CHARS,
    PERSIAN_DIGITS,
    PERSIAN_DIACRITICS,
    PERSIAN_EXTENSION_CHARS,
    PERSIAN_PUNCTUATION,
    ENGLISH_CHARS,
    ENGLISH_DIGITS,
    ENGLISH_PUNCTUATION,
)

# Build the allowed character set
ALLOWED_CHARS = set(
    PERSIAN_CHARS +
    PERSIAN_DIGITS +
    PERSIAN_DIACRITICS +
    PERSIAN_EXTENSION_CHARS +
    PERSIAN_PUNCTUATION +
    ENGLISH_CHARS +
    ENGLISH_DIGITS +
    ENGLISH_PUNCTUATION +
    " "  # space
    "‌"  # ZWNJ (Zero Width Non-Joiner) - used in Persian
    "‍"  # ZWJ (Zero Width Joiner)
    "‎"  # LRM (Left-to-Right Mark)
    "‏"  # RLM (Right-to-Left Mark)
    "\t"  # tab (sometimes appears)
    "\n"  # newline (handled by line reading)
)


def build_allowed_chars(mode: str) -> set:
    """Build the allowed character set based on mode."""
    # Common characters for all modes
    common = {
        " ",          # space
        "‌",          # ZWNJ (Zero Width Non-Joiner)
        "‍",          # ZWJ (Zero Width Joiner)
        "‎",          # LRM (Left-to-Right Mark)
        "‏",          # RLM (Right-to-Left Mark)
        "\t",         # tab
        "\n",         # newline
    }

    persian = set(
        PERSIAN_CHARS +
        PERSIAN_DIGITS +
        PERSIAN_DIACRITICS +
        PERSIAN_EXTENSION_CHARS +
        PERSIAN_PUNCTUATION
    )

    english = set(
        ENGLISH_CHARS +
        ENGLISH_DIGITS +
        ENGLISH_PUNCTUATION
    )

    if mode == "persian-only":
        return persian | common
    elif mode == "persian+english":
        return persian | english | common
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'persian-only' or 'persian+english'")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("corpus", help="Input corpus file")
    ap.add_argument("--out", required=True, help="Filtered corpus output file")
    ap.add_argument(
        "--mode",
        choices=["persian-only", "persian+english"],
        default="persian+english",
        help="Character set mode: 'persian-only' keeps only Persian chars, 'persian+english' keeps both (default)"
    )
    ap.add_argument("--min-chars", type=int, default=3, help="Minimum characters per line")
    ap.add_argument("--max-chars", type=int, default=100, help="Maximum characters per line")
    ap.add_argument("--report-removed", action="store_true", help="Print removed characters with counts")
    a = ap.parse_args()

    corpus_path = Path(a.corpus)
    out_path = Path(a.out)

    if not corpus_path.exists():
        sys.exit(f"Corpus file not found: {corpus_path}")

    # Build allowed chars based on mode
    ALLOWED_CHARS = build_allowed_chars(a.mode)

    # Count total lines for progress bar
    with open(corpus_path, encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    kept = total = 0
    removed_chars = {}
    chars = set()

    with open(corpus_path, encoding="utf-8") as src, open(out_path, "w", encoding="utf-8") as dst:
        for line in tqdm(src, total=total_lines, desc="Filtering corpus", unit="line"):
            line = line.rstrip("\n")
            total += 1

            # Check for disallowed characters
            line_chars = set(line)
            disallowed = line_chars - ALLOWED_CHARS

            if disallowed:
                for c in disallowed:
                    removed_chars[c] = removed_chars.get(c, 0) + 1
                continue

            # Length filter
            if not (a.min_chars <= len(line) <= a.max_chars):
                continue

            dst.write(line + "\n")
            kept += 1
            chars.update(line)

    print(f"kept {kept}/{total} lines -> {out_path}")

    # Write charset file next to output
    charset_path = out_path.with_suffix(".charset.txt")
    charset_path.write_text("".join(sorted(chars)) + "\n", encoding="utf-8")
    print(f"{len(chars)} distinct chars -> {charset_path}")

    if a.report_removed and removed_chars:
        print("\nCharacters removed (and their line counts):")
        for c, count in sorted(removed_chars.items(), key=lambda kv: -kv[1]):
            # Use escaped representation for Windows console compatibility
            char_repr = c.encode('unicode_escape').decode('ascii')
            print(f"  U+{ord(c):04X} {char_repr} x{count}")

    if kept == 0:
        sys.exit("No lines kept after filtering. Check your character sets.")


if __name__ == "__main__":
    main()