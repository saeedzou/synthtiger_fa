"""SynthTIGER template: one text line per image, optional right-to-left shaping.

Output (PaddleOCR / generic recognizer format):
    <out>/images/<shard>/<idx>.jpg
    <out>/gt.txt             "images/<shard>/<idx>.jpg<TAB>label"   (label = logical order)
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from synthtiger import components, layers, templates


class _TextLayer(layers.TextLayer):
    """Stock TextLayer is hard-wired to direction='ltr'; this one can use 'rtl'."""

    def __init__(self, text, rtl=False, **kwargs):
        self._rtl = rtl
        super().__init__(text, **kwargs)

    def _get_direction(self, vertical):
        if vertical:
            return "ttb"
        return "rtl" if self._rtl else "ltr"

    def _get_bbox(self, text, font, vertical):
        # Stock version calls font.getsize(), removed in Pillow 10.
        if vertical:
            return super()._get_bbox(text, font, vertical)
        direction = self._get_direction(vertical)

        # Use font.getbbox() for actual glyph extents relative to baseline.
        # Base TextLayer._get_image() draws at (0, 0) in internal image.
        # Glyph top in internal image = ascent + top_actual.
        # If ascent + top_actual < 0, glyph clips at internal image top (y=0).
        # Fix: compute draw_y offset to shift text down so glyph top >= 0.
        # Then inflate image height and adjust bbox accordingly.
        ascent, descent = font.getmetrics()
        bbox = font.getbbox(text, direction=direction)
        left, top, right, bottom = bbox
        width = max(math.ceil(font.getlength(text, direction=direction)), right - left)

        # Required vertical shift so glyph top >= 0 in internal image:
        #   draw_y + ascent + top >= 0  →  draw_y >= -ascent - top
        draw_y = max(0, -ascent - top)

        # Small extra padding above glyph top (inside internal image)
        TOP_PAD = 10
        draw_y += TOP_PAD

        # Image height must cover: draw_y (shift) + ascent + bottom (glyph bottom)
        # Original height was ascent + descent; now we need more for shifted glyphs
        layer_height = draw_y + ascent + bottom

        # Bbox in layer coordinates (origin at baseline, y up):
        #   Layer top = -ascent - draw_y
        #   Layer height = draw_y + ascent + bottom
        return [0, -ascent - draw_y, width, layer_height]

    def _get_image(self, text, font, color, bold, vertical):
        """Override to draw text at correct vertical position in internal image."""
        stroke_width = 1 if bold else 0
        direction = self._get_direction(vertical)

        # Get the corrected bbox with draw_y already computed
        bbox = self._get_bbox(text, font, vertical)
        left, top, width, height = bbox

        # Compute draw_y from bbox: layer top = -ascent - draw_y = top
        # So draw_y = -ascent - top
        ascent, descent = font.getmetrics()
        draw_y = -ascent - top

        # Create internal image with corrected height
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.text(
            (0, draw_y),
            text,
            fill=color,
            font=font,
            stroke_width=stroke_width,
            direction=direction,
        )
        image = np.array(image, dtype=np.float32)

        return image, bbox


class OCRLine(templates.Template):
    def __init__(self, config=None):
        config = config or {}
        self.rtl = bool(config.get("rtl", False))
        self.padding = config.get("padding", [4, 16])  # random pad on each side (px)
        self.min_contrast = config.get("min_contrast", 90)
        self.effect_prob = config.get("effect_prob", 0.3)
        self.corpus = components.BaseCorpus(**config["corpus"])
        self.font = components.BaseFont(**config["font"])
        self.effects = [
            components.GaussianBlur(sigma=(1, 2)),
            components.MotionBlur(k=(3, 5)),
            components.AdditiveGaussianNoise(scale=(4, 16)),
            components.JpegCompression(compression=(30, 80)),
            components.Contrast(alpha=(0.7, 1.3)),
            components.Resample(size=(0.5, 0.9)),
        ]
        self.p_elastic = config.get("p_elastic", 0.3)
        self.p_rotate = config.get("p_rotate", 0.5)
        self.p_texture = config.get("p_texture", 0.5)
        self.elastic = components.ElasticDistortion(alpha=(2, 6), sigma=(3, 4))
        self.rotate = components.Rotate(angle=(0, 3), ccw=0.5)          # +-3 degrees
        tex_dir = config.get("texture_dir", "textures")
        self.texture = (
            components.BaseTexture(paths=[tex_dir], weights=[1], alpha=(0.3, 0.7), grayscale=0.3, crop=1)
            if os.path.isdir(tex_dir) and os.listdir(tex_dir) else None
        )

    def _colors(self):
        while True:
            fg, bg = np.random.randint(0, 256, size=2)
            if abs(int(fg) - int(bg)) >= self.min_contrast:
                return int(fg), int(bg)

    def generate(self):
        text = self.corpus.data(self.corpus.sample())
        font = self.font.sample({"text": text})
        fg, bg = self._colors()

        text_layer = _TextLayer(
            text,
            rtl=self.rtl,
            path=font["path"],
            size=font["size"],
            bold=font["bold"],
            color=(fg, fg, fg, 255),
        )

        if np.random.rand() < self.p_elastic:
            self.elastic.apply([text_layer])
        if np.random.rand() < self.p_rotate:
            self.rotate.apply([text_layer])

        # Top clipping fix: boost pad_top so glyphs don't hit image top.
        # Base class draws at baseline_y = ascent from layer top.
        # Glyph top in layer = ascent + top_actual (top_actual < 0 from getbbox).
        # Layer positioned at y=pad_top in background.
        # Absolute glyph top = pad_top + ascent + top_actual.
        # Need >= 0 → pad_top >= -ascent - top_actual.
        from PIL import ImageFont
        pil_font = ImageFont.truetype(font["path"], font["size"])
        direction = "rtl" if self.rtl else "ltr"
        ascent, _ = pil_font.getmetrics()
        bbox = pil_font.getbbox(text, direction=direction)
        top_actual = bbox[1]  # negative
        min_pad_top = max(0, -ascent - top_actual) + 4  # +4 extra safety

        left, right, top, bottom = (np.random.randint(self.padding[0], self.padding[1] + 1) for _ in range(4))
        if top < min_pad_top:
            top = min_pad_top

        width, height = text_layer.width + left + right, text_layer.height + top + bottom
        text_layer.topleft = (left, top)
        bg_layer = layers.RectLayer((width, height), color=(bg, bg, bg, 255))
        bg_layer.topleft = (0, 0)
        if self.texture is not None and np.random.rand() < self.p_texture:
            self.texture.apply([bg_layer])
            # re-pick the text colour from the final background so it stays legible
            lum = float(bg_layer.image[..., :3].mean())
            if abs(fg - lum) < self.min_contrast:
                fg2 = 20 if lum > 128 else 235
                text_layer.image[..., :3] = fg2
        image_layer = layers.Group([text_layer, bg_layer]).merge()

        for effect in self.effects:
            if np.random.rand() < self.effect_prob:
                effect.apply([image_layer])

        image = image_layer.output()[..., :3].clip(0, 255).astype(np.uint8)
        return {"image": image, "label": text, "font": os.path.basename(font["path"])}

    def init_save(self, root):
        os.makedirs(os.path.join(root, "images"), exist_ok=True)
        self._gt = open(os.path.join(root, "gt.txt"), "w", encoding="utf-8")

    def save(self, root, data, idx):
        rel = os.path.join("images", str(idx // 1000), f"{idx}.jpg")
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
        Image.fromarray(data["image"]).save(os.path.join(root, rel), quality=95)
        label = data["label"].replace("\t", " ").replace("\n", " ")
        self._gt.write(f"{rel}\t{label}\n")

    def end_save(self, root):
        self._gt.close()