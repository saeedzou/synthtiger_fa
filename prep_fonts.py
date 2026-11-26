#!/usr/bin/env python3
"""Prepare fonts for SynthTIGER and drop corpus lines no font can render.

1. Writes <font>.txt (renderable characters) next to every .ttf/.otf; SynthTIGER
   needs these files to pick a font that can draw a given line.
2. Optionally filters a corpus so every kept line is fully renderable by at least
   one font, and reports characters that NO font covers.

    python prep_fonts.py fonts/
    python prep_fonts.py fonts/ --corpus corpus/fa.txt --out corpus/fa.render.txt
"""
import argparse
import sys
from pathlib import Path

from fontTools.ttLib import TTCollection, TTFont
from tqdm import tqdm

# Handled by the shaping engine, usually absent from the font's cmap
# (ZWNJ/ZWJ matter for Persian, Urdu, Kurdish; LRM/RLM for mixed text).
SHAPING_CONTROLS = "‌‍‎‏"


def font_chars(path):
    try:
        font = TTCollection(path).fonts[0] if path.suffix.lower() == ".ttc" else TTFont(path, lazy=True)
        cmap = font.getBestCmap() or {}
    except Exception as e:
        print(f"  skip {path.name}: {e}", file=sys.stderr)
        return None
    return {chr(cp) for cp in cmap} | set(" ") | set(SHAPING_CONTROLS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("font_dir")
    ap.add_argument("--corpus", help="corpus file to check/filter")
    ap.add_argument("--out", help="filtered corpus output (default: <corpus>.render.txt)")
    a = ap.parse_args()

    fonts = {}
    font_paths = [p for p in sorted(Path(a.font_dir).rglob("*")) if p.suffix.lower() in (".ttf", ".otf")]
    for p in tqdm(font_paths, desc="Processing fonts", unit="font"):
        chars = font_chars(p)
        if chars:
            p.with_suffix(".txt").write_text("".join(sorted(chars)), encoding="utf-8")
            fonts[p.name] = chars
    if not fonts:
        sys.exit(f"No usable .ttf/.otf in {a.font_dir}")
    print(f"{len(fonts)} fonts, charset files written next to them.")

    if not a.corpus:
        return
    sets = list(fonts.values())
    union = set().union(*sets)
    corpus = Path(a.corpus)
    out = Path(a.out) if a.out else corpus.with_suffix(".render.txt")

    kept = total = 0
    missing = {}
    cache = {}
    with open(corpus, encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in tqdm(src, desc="Filtering corpus", unit="line"):
            line = line.rstrip("\n")
            total += 1
            cs = frozenset(line)
            if cs not in cache:
                cache[cs] = any(cs <= s for s in sets)
                if len(cache) > 2_000_000:
                    cache.clear()
                    # Re-add current key since clear() removed it
                    cache[cs] = any(cs <= s for s in sets)
            if cache[cs]:
                dst.write(line + "\n")
                kept += 1
            else:
                for c in cs - union:
                    missing[c] = missing.get(c, 0) + 1
    print(f"kept {kept}/{total} lines -> {out}")
    if missing:
        top = sorted(missing.items(), key=lambda kv: -kv[1])[:20]
        print("Characters in NO font (lines containing them were dropped):")
        print("  " + "  ".join(f"U+{ord(c):04X} {c!r} x{n}" for c, n in top))
    if kept == 0:
        sys.exit("No corpus line is renderable. Check that the fonts cover your script.")


if __name__ == "__main__":
    main()
