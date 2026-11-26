#!/usr/bin/env python3
"""Build a line-per-sample text corpus from the Wikipedia dump of one language.

Download the dump to disk first, then process from the local file. This allows
resuming interrupted downloads and avoids re-downloading on subsequent runs.

    python get_corpus.py fa --dry-run              # ~300 articles, quick check
    python get_corpus.py fa                        # whole language edition
    python get_corpus.py fa --max-lines 2000000    # whole dump, capped output
    python get_corpus.py fa --dump-file fawiki-latest-pages-articles.xml.bz2
"""
import argparse
import bz2
import itertools
import multiprocessing as mp
import random
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from pathlib import Path

import mwparserfromhell
import requests
from tqdm import tqdm

DUMP_URL = "https://dumps.wikimedia.org/{w}/latest/{w}-latest-pages-articles.xml.bz2"
USER_AGENT = "ocr-corpus-builder/1.0 (personal research; python-requests)"

# [[Category:x]], [[File:x]], [[en:x]] ... (single-token namespace prefix)
NS_LINK = re.compile(r"\[\[[^\[\]|:\s]{1,30}:[^\[\]]*\]\]")
JUNK = re.compile(r"[\[\]{}<>|=_#*~^\\]|https?:|www\.")
SENT_SPLIT = re.compile(r"(?<=[.!?؟۔।။。！？…])\s+")
WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- download
def download_dump(url: str, out_path: Path, chunk_size: int = 1 << 20) -> None:
    """Download dump to disk with resume support and progress bar."""
    headers = {"User-Agent": USER_AGENT}
    existing = out_path.stat().st_size if out_path.exists() else 0
    if existing:
        headers["Range"] = f"bytes={existing}-"
        print(f"Resuming download from {existing / 1e6:.1f} MB", file=sys.stderr)

    with requests.get(url, stream=True, timeout=60, headers=headers) as r:
        if r.status_code == 416:  # Range not satisfiable - already complete
            print("Download already complete", file=sys.stderr)
            return
        if r.status_code == 404:
            sys.exit(f"404: no dump at {url}\nCheck lang_id (e.g. fa, ar, ur, he, simple).")
        r.raise_for_status()

        total = int(r.headers.get("Content-Length", 0)) + existing
        mode = "ab" if existing else "wb"
        with open(out_path, mode) as fp:
            downloaded = existing
            for data in r.iter_content(chunk_size):
                fp.write(data)
                downloaded += len(data)
                if total:
                    pct = downloaded / total * 100
                    print(f"\rDownloading: {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end="", file=sys.stderr)
    if total:
        print(file=sys.stderr)


# --------------------------------------------------------------------------- IO
def file_chunks(path, chunk=1 << 20):
    with open(path, "rb") as fp:
        while data := fp.read(chunk):
            yield data


def bz2_stream(chunks):
    """Decompress bz2, including multi-stream files."""
    dec = bz2.BZ2Decompressor()
    for data in chunks:
        while data:
            out = dec.decompress(data)
            if out:
                yield out
            if dec.eof:
                data, dec = dec.unused_data, bz2.BZ2Decompressor()
            else:
                data = b""


class Reader:
    """File-like wrapper so ElementTree.iterparse can pull from a generator."""

    def __init__(self, gen):
        self.gen, self.buf = gen, bytearray()

    def read(self, n=1 << 16):
        while len(self.buf) < n:
            try:
                self.buf += next(self.gen)
            except StopIteration:
                break
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


def article_texts(fileobj):
    """Yield wikitext of main-namespace, non-redirect pages."""
    it = ET.iterparse(fileobj, events=("start", "end"))
    _, root = next(it)
    for ev, el in it:
        if ev == "end" and el.tag.endswith("}page"):
            if el.findtext("{*}ns") == "0" and el.find("{*}redirect") is None:
                text = el.findtext("{*}revision/{*}text")
                if text:
                    yield text
            root.clear()


# ---------------------------------------------------------------------- cleaning
def make_lines(text, min_c, max_c):
    """wikitext -> list of short plain-text lines (min_c..max_c chars)."""
    text = NS_LINK.sub("", text)
    try:
        text = mwparserfromhell.parse(text).strip_code(normalize=True, collapse=True)
    except Exception:
        return []
    rng = random.Random(zlib.crc32(text[:200].encode("utf-8")))  # deterministic
    out = []

    def flush(cur):
        if len(cur) >= min_c:
            out.append(cur)

    for para in text.split("\n"):
        para = WS.sub(" ", para).strip()
        if len(para) < min_c or JUNK.search(para):
            continue
        for sent in SENT_SPLIT.split(para):
            cur, target = "", rng.randint(min_c, max_c)
            for w in sent.split():
                if len(w) > max_c:
                    flush(cur)
                    cur = ""
                    continue
                cand = f"{cur} {w}" if cur else w
                if len(cand) <= target:
                    cur = cand
                else:
                    flush(cur)
                    cur, target = w, rng.randint(min_c, max_c)
            flush(cur)
    return out


def _work(args):
    return make_lines(*args)


def script_of(ch):
    return unicodedata.name(ch, "").split(" ")[0]


def script_filter(lines, ratio, script, probe=3000):
    """Keep lines whose letters are >= `ratio` in the dominant script."""
    buf = list(itertools.islice(lines, probe))
    if script is None:
        counts = Counter(script_of(c) for l in buf for c in l if c.isalpha())
        script = counts.most_common(1)[0][0] if counts else None
    print(f"Script filter: {script} (>= {ratio:.0%} of letters)", file=sys.stderr)

    def ok(line):
        letters = [c for c in line if c.isalpha()]
        return bool(letters) and sum(script_of(c) == script for c in letters) / len(letters) >= ratio

    for line in itertools.chain(buf, lines):
        if script is None or ok(line):
            yield line


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lang_id", help="Wikipedia language code, e.g. fa, ar, ur, he, simple")
    ap.add_argument("--out-dir", default="corpus")
    ap.add_argument("--dry-run", action="store_true", help="only process the first --max-articles (default 300)")
    ap.add_argument("--max-articles", type=int, default=None)
    ap.add_argument("--max-lines", type=int, default=None, help="stop after this many output lines")
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--max-chars", type=int, default=100, help="max chars per line (controls image width)")
    ap.add_argument("--script", default=None, help="Unicode script to keep, e.g. ARABIC (default: auto-detect)")
    ap.add_argument("--script-ratio", type=float, default=0.8)
    ap.add_argument("--no-script-filter", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    ap.add_argument("--dump-file", help="use a local *.xml.bz2 instead of downloading")
    ap.add_argument("--dump-url", help="override dump URL")
    ap.add_argument("--download-dir", default="downloads", help="directory to store downloaded dumps")
    a = ap.parse_args()

    if a.dry_run and a.max_articles is None:
        a.max_articles = 300
    wiki = a.lang_id.replace("-", "_") + "wiki"

    # Determine dump file path
    download_dir = Path(a.download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    dump_filename = f"{wiki}-latest-pages-articles.xml.bz2"
    dump_path = download_dir / dump_filename

    # Download if not provided
    if a.dump_file:
        dump_path = Path(a.dump_file)
    else:
        dump_url = a.dump_url or DUMP_URL.format(w=wiki)
        print(f"Downloading dump to {dump_path}", file=sys.stderr)
        download_dump(dump_url, dump_path)

    # Process from local file
    chunks = file_chunks(dump_path)
    texts = article_texts(Reader(bz2_stream(chunks)))
    if a.max_articles:
        texts = itertools.islice(texts, a.max_articles)

    jobs = ((t, a.min_chars, a.max_chars) for t in texts)
    pool = mp.Pool(a.workers)

    def all_lines():
        total = a.max_articles if a.max_articles else None
        with tqdm(total=total, desc="Processing articles", unit="art") as pbar:
            for n, lines in enumerate(pool.imap(_work, jobs, chunksize=16), 1):
                yield from lines
                pbar.update(1)

    lines = all_lines()
    if not a.no_script_filter:
        lines = script_filter(lines, a.script_ratio, a.script)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.lang_id}.dryrun" if a.dry_run else a.lang_id
    out_path, charset_path = out_dir / f"{tag}.txt", out_dir / f"{tag}.charset.txt"

    seen, chars, n = set(), set(), 0
    with open(out_path, "w", encoding="utf-8") as fp:
        for line in lines:
            h = hash(line)
            if h in seen:
                continue
            seen.add(h)
            chars.update(line)
            fp.write(line + "\n")
            n += 1
            if a.max_lines and n >= a.max_lines:
                break
    pool.terminate()
    charset_path.write_text("".join(sorted(chars)) + "\n", encoding="utf-8")
    print(f"{n} lines -> {out_path}\n{len(chars)} distinct chars -> {charset_path}")
    if n == 0:
        sys.exit("No lines produced. Try --no-script-filter or a larger --max-articles.")


if __name__ == "__main__":
    main()
