# OCR line-image data generation with SynthTIGER

Wikipedia text + your fonts → synthetic text-line images for training a recognizer.
Handles right-to-left scripts (Arabic, Persian, Urdu, Hebrew, …).

```
get_corpus.py   Wikipedia dump → clean one-line-per-sample corpus   (step 3)
normalize_corpus.py  hazm normalization, Persian only               (step 3b)
filter_charset.py   remove lines with chars outside constants.py    (step 3c)
prep_fonts.py   font charset files + drop lines no font can render  (step 4)
template.py     SynthTIGER template (RTL-aware)                      (step 6)
config.yaml     paths and augmentation settings                      (step 5)
```

Examples below use Persian (`fa`). Replace with your `lang_id`.

## 1. Environment

SynthTIGER 1.2.1 breaks on NumPy 2 and Pillow 10+, so pin them. Use Python 3.11.

```bash
conda create -n synthtiger python=3.11 -y
conda activate synthtiger
pip install "numpy<2" "pillow<10" synthtiger mwparserfromhell requests fonttools hazm
```

(`hazm` is only needed for **optional** step 3b; it pins NumPy 1.24, which is fine here.)

Check that complex-script shaping is available (must print `True`). If not,
install it: `sudo apt install libfribidi0 libharfbuzz0b libraqm0`.

```bash
python -c "from PIL import features; print(features.check('raqm'))"
```

## 2. Fonts

Put your `.ttf` / `.otf` files in `fonts/`.

## 2b. Textures (DTD)

The `p_texture` augmentation uses photos/paper textures from the Describable Textures Dataset (DTD).
Download and extract once:

```bash
wget https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
tar -xzf dtd-r1.0.1.tar.gz
# Creates dtd/images/ with 5640 texture images
```

The `config.yaml` already points to `dtd/images/`.

## 3. Corpus from Wikipedia

`lang_id` is the Wikipedia language code (`fa`, `ar`, `ur`, `he`, …).

```bash
# Dry run: streams only the first ~300 articles (a few MB), writes corpus/fa.dryrun.txt
python get_corpus.py fa --dry-run

# Look at it, then run the real thing (streams the whole dump, no big file kept on disk)
head -n 20 corpus/fa.dryrun.txt
python get_corpus.py fa
```

Outputs `corpus/fa.txt` (one 3–40 char line per row, deduplicated) and
`corpus/fa.charset.txt` (every distinct character, useful as the model's dictionary).

Useful options: `--max-articles N`, `--max-lines N` (cap a huge dump), `--max-chars N`
(longer lines → wider images), `--script ARABIC` / `--no-script-filter`,
`--dump-file X.xml.bz2` (use a dump you already downloaded).

## 3b. (Optional) Normalize with hazm — Persian only

Unifies Arabic/Persian letter variants (ي→ی, ك→ک), applies ZWNJ spacing (می‌رود),
converts digits to Persian, and strips diacritics. **Skip this step for other languages.**

```bash
python normalize_corpus.py corpus/fa.txt --out corpus/fa.norm.txt --keep-diacritics --keep-digits    # dry run: use corpus/fa.dryrun.txt
```

Options: `--keep-diacritics`, `--keep-digits`. The output is re-deduplicated and
re-filtered by length, and a new `corpus/fa.norm.charset.txt` is written (use this one as the dictionary).

## 3c. Filter by allowed character set (NEW)

Remove lines containing characters outside the sets defined in `constants.py`
(Persian letters, digits, diacritics, extension chars, punctuation + English
letters/digits/punct + formatting controls). Run after `normalize_corpus.py` and
before `prep_fonts.py`:

```bash
python filter_charset.py corpus/fa.norm.txt --out corpus/fa.filtered.txt --report-removed
```

Options: `--min-chars N`, `--max-chars N` (re-filter by length), `--report-removed`
(prints characters that caused lines to be dropped with their counts).
The output is `corpus/fa.filtered.txt` + `corpus/fa.filtered.charset.txt`.

Without step 3b, use `corpus/fa.txt` as the input.

## 4. Prepare fonts and filter the corpus

```bash
python prep_fonts.py fonts/ --corpus corpus/fa.filtered.txt --out corpus/fa.render.txt
```

(Without step 3b/3c, use `corpus/fa.txt` as the input.)

This writes `fonts/<name>.txt` (required by SynthTIGER), keeps only lines that at least
one font can fully render, and prints characters **no font** covers. If characters you
need are listed, add a font that covers them before continuing.

## 5. Configure

Edit `config.yaml`: set `corpus.paths` to `corpus/fa.render.txt` and `rtl: true`
(`false` for left-to-right scripts). Size, padding and effect probability are in the same file.

## 6. Generate

Run everything from this directory (paths are relative).

```bash
# Smoke test: 20 images, then look at them
synthtiger -o out/test -c 20 -s 0 -v template.py OCRLine config.yaml

# Optional: hold out validation text so it never appears in training
shuf corpus/fa.render.txt > /tmp/shuf.txt
head -n 20000 /tmp/shuf.txt > corpus/val.txt
tail -n +20001 /tmp/shuf.txt > corpus/train.txt
sed 's#corpus/fa.render.txt#corpus/train.txt#' config.yaml > config_train.yaml
sed 's#corpus/fa.render.txt#corpus/val.txt#'   config.yaml > config_val.yaml

# Full runs (-w = worker processes, -s = seed, -c = number of images)
synthtiger -o out/train -c 1000000 -w 8 -s 1 template.py OCRLine config_train.yaml
```

Output:

```
out/train/gt.txt                       images/0/0.jpg<TAB>label
out/train/images/<idx // 1000>/<idx>.jpg
```

Labels are in logical (typing) order, which is what recognizers expect. This `path<TAB>label`
format is accepted directly by PaddleOCR's recognition training (`SimpleDataSet`).

## Gotchas

- **Don't pre-shape RTL text.** The template renders with libraqm (shaping + bidi). Do not
  run `arabic_reshaper` / `python-bidi` on the corpus: it gets shaped twice and comes out scrambled.
- **Memory:** the corpus is loaded in every worker. Expect roughly (workers + 1) × the corpus size in RAM. Cap with `--max-lines`.
- **ZWNJ / ZWJ** (U+200C/U+200D) are kept in the text and always allowed by `prep_fonts.py`.
- **Rare characters:** dedup and random sampling under-represent them. Check counts in the
  generated `gt.txt` before training and oversample lines that contain your new characters.
- `404` from `get_corpus.py` means the language code has no dump at `dumps.wikimedia.org`.
- Seeded runs (`-s`) are reproducible; a different `-s` gives a different set.