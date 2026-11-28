#!/usr/bin/env python3
"""Normalize a Persian corpus with hazm (Arabic ي/ك -> ی/ک, ZWNJ spacing, Persian digits, ...).

Persian only. Run it on the output of get_corpus.py, before prep_fonts.py:

    python normalize_corpus.py corpus/fa.dryrun.txt --out corpus/fa.norm.txt
    python normalize_corpus.py corpus/fa.txt        --out corpus/fa.norm.txt

Lines are re-deduplicated and re-filtered by length afterwards, because
normalization can change them. A new charset file is written next to --out.
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

from hazm import Normalizer
from tqdm import tqdm

_norm = None


def _init(opts):
    global _norm
    _norm = Normalizer(**opts)


def _work(line):
    return " ".join(_norm.normalize(line).split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--max-chars", type=int, default=100)
    ap.add_argument("--keep-diacritics", action="store_true", help="don't strip harakat (hazm default strips them)")
    ap.add_argument("--keep-digits", action="store_true", help="don't convert Latin/Arabic digits to Persian digits")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    a = ap.parse_args()

    opts = dict(remove_diacritics=not a.keep_diacritics, persian_numbers=not a.keep_digits, persian_style=False)
    with open(a.corpus, encoding="utf-8") as fp:
        src = [l.rstrip("\n") for l in tqdm(fp, desc="Reading corpus", unit=" lines") if l.strip()]

    seen, chars, kept, changed = set(), set(), 0, 0
    examples = []
    with mp.Pool(a.workers, _init, (opts,)) as pool, open(a.out, "w", encoding="utf-8") as dst:
        for old, new in tqdm(zip(src, pool.imap(_work, src, chunksize=256)),
                              total=len(src), desc="Normalizing", unit=" lines"):
            if new != old:
                changed += 1
                if len(examples) < 3:
                    examples.append((old, new))
            if not (a.min_chars <= len(new) <= a.max_chars) or new in seen:
                continue
            seen.add(new)
            chars.update(new)
            dst.write(new + "\n")
            kept += 1

    Path(a.out).with_suffix(".charset.txt").write_text("".join(sorted(chars)) + "\n", encoding="utf-8")
    print(f"{len(src)} lines in, {changed} changed by hazm, {kept} kept -> {a.out}")
    for old, new in examples:
        print(f"  {old!r}\n  -> {new!r}")
    if kept == 0:
        sys.exit("Nothing left after normalization; check --min-chars/--max-chars.")


if __name__ == "__main__":
    main()
