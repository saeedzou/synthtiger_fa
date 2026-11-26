#!/usr/bin/env python3
"""Debug script: render test Persian text with each font to verify coverage.

Usage:
    python debug_fonts.py fonts/ --out debug_fonts/
    python debug_fonts.py fonts/ --corpus corpus/fa.txt --out debug_fonts/
"""
import argparse
import sys
from pathlib import Path

from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


# Test strings covering Persian characters, digits, punctuation, ZWNJ
TEST_STRINGS = [
    "سلام دنیا",
    "این یک تست است",
    "کتاب‌ها و کتاب‌های",
    "ما می‌رویم",
    "شما می‌دانید",
    "سلام! چطوری؟",
    "۱۲۳۴۵۶۷۸۹۰",
    "، ؛ ؟ « »",
    "آ ا ب پ ت ث ج چ ح خ د ذ ر ز ژ س ش ص ض ط ظ ع غ ف ق ک گ ل م ن و ه ی",
    "پایتون python",
    "ایران Iran",
    "تستِ ساده",
    "سازمانِ ملل متحد",
]


def font_chars(path):
    """Extract renderable characters from a font."""
    try:
        font = TTCollection(path).fonts[0] if path.suffix.lower() == ".ttc" else TTFont(path, lazy=True)
        cmap = font.getBestCmap() or {}
    except Exception as e:
        print(f"  skip {path.name}: {e}", file=sys.stderr)
        return None
    return {chr(cp) for cp in cmap} | set(" ") | set("‌‍‎‏")


def can_render(font_chars_set, text):
    """Check if font can render all characters in text."""
    return set(text) <= font_chars_set


def render_text(font_path, text, font_size=48, img_width=800, img_height=120):
    """Render text with the given font, return PIL Image."""
    try:
        pil_font = ImageFont.truetype(str(font_path), font_size)
    except Exception as e:
        return None

    # Create image with white background
    img = Image.new("RGB", (img_width, img_height), "white")
    draw = ImageDraw.Draw(img)

    # Get text size
    bbox = draw.textbbox((0, 0), text, font=pil_font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Center text
    x = (img_width - text_w) // 2
    y = (img_height - text_h) // 2

    # Draw text in black
    draw.text((x, y), text, font=pil_font, fill="black")

    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("font_dir")
    ap.add_argument("--out", default="debug_fonts", help="output directory for rendered images")
    ap.add_argument("--corpus", help="optional corpus file to test random lines from")
    ap.add_argument("--font-size", type=int, default=48, help="font size for rendering")
    ap.add_argument("--samples", type=int, default=3, help="number of random corpus lines per font (if --corpus)")
    a = ap.parse_args()

    font_dir = Path(a.font_dir)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect fonts
    font_paths = [p for p in sorted(font_dir.rglob("*")) if p.suffix.lower() in (".ttf", ".otf", ".ttc")]
    if not font_paths:
        sys.exit(f"No .ttf/.otf/.ttc files in {font_dir}")

    # Load corpus lines if provided
    corpus_lines = []
    if a.corpus:
        with open(a.corpus, encoding="utf-8") as f:
            corpus_lines = [line.strip() for line in f if line.strip()]

    print(f"Found {len(font_paths)} fonts, outputting to {out_dir}/")

    for font_path in tqdm(font_paths, desc="Rendering fonts", unit="font"):
        chars = font_chars(font_path)
        if chars is None:
            continue

        font_name = font_path.stem
        font_out_dir = out_dir / font_name
        font_out_dir.mkdir(exist_ok=True)

        # Test with predefined strings
        test_texts = list(TEST_STRINGS)
        if corpus_lines:
            import random
            test_texts += random.sample(corpus_lines, min(a.samples, len(corpus_lines)))

        for i, text in enumerate(test_texts):
            can = can_render(chars, text)
            status = "OK" if can else "MISSING"
            missing_chars = set(text) - chars if not can else set()

            img = render_text(font_path, text, font_size=a.font_size)
            if img is None:
                print(f"  {font_name}: failed to load for rendering")
                continue

            # Save with status in filename
            safe_text = "".join(c if c.isalnum() or c in " _-" else "_" for c in text)[:50]
            out_path = font_out_dir / f"{i:02d}_{status}_{safe_text}.png"
            img.save(out_path)

            if not can:
                missing_str = "".join(sorted(missing_chars))
                print(f"  {font_name}: missing chars in test {i}: {missing_str!r}")

        # Write charset file
        (font_out_dir / "charset.txt").write_text("".join(sorted(chars)), encoding="utf-8")

    print(f"\nDone! Results in {out_dir}/")
    print("Each font has its own subdirectory with rendered test images.")
    print("Images prefixed with 'OK_' are fully renderable; 'MISSING_' have missing glyphs.")


if __name__ == "__main__":
    main()