"""Caption overlay with correct Bangla rendering.

OpenCV's ``putText`` only draws ASCII. Pillow can draw Unicode, but Bangla
needs *text shaping* (vowel signs like ি placed before the consonant,
conjuncts like ক্ষ). Pillow only shapes when its optional Raqm library is
present, which is usually missing on Windows. So text is shaped with
HarfBuzz (``uharfbuzz``) and the glyphs are drawn with FreeType
(``freetype-py``). Both install as pip wheels. Plain Pillow is the fallback.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

# Fonts that cover both Latin and Bengali script, tried in order.
_CANDIDATE_FONTS = [
    os.environ.get("LETSTALK_FONT", ""),
    "C:/Windows/Fonts/Nirmala.ttc",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/vrinda.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansBengali-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc",
    "C:/Windows/Fonts/arial.ttf",
]


def find_font(explicit: str | None = None) -> str | None:
    for f in [explicit, *_CANDIDATE_FONTS]:
        if f and Path(f).exists():
            return f
    return None


class ShapedText:
    """Renders text to an 8-bit alpha mask using HarfBuzz + FreeType."""

    def __init__(self, font_path: str, size: int):
        import freetype
        import uharfbuzz as hb

        self._hb, self._ft = hb, freetype
        self.size = size
        self.ft_face = freetype.Face(font_path, 0)
        self.ft_face.set_pixel_sizes(0, size)
        self.hb_font = hb.Font(hb.Face(hb.Blob.from_file_path(font_path), 0))
        self.scale = size / self.hb_font.face.upem
        m = self.ft_face.size
        self.ascender, self.descender = m.ascender / 64, -m.descender / 64

    @lru_cache(maxsize=64)
    def render(self, text: str) -> np.ndarray:
        hb, ft = self._hb, self._ft
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb_font, buf, {})

        glyphs, x = [], 0.0
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            self.ft_face.load_glyph(info.codepoint, ft.FT_LOAD_RENDER)
            g = self.ft_face.glyph
            bmp = g.bitmap
            arr = np.array(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, bmp.pitch)[:, : bmp.width] if bmp.rows else None
            glyphs.append((arr, x + pos.x_offset * self.scale + g.bitmap_left, -pos.y_offset * self.scale - g.bitmap_top))
            x += pos.x_advance * self.scale

        h = int(np.ceil(self.ascender + self.descender)) + 4
        w = int(np.ceil(x)) + self.size
        mask = np.zeros((h, w), np.uint8)
        base = int(round(self.ascender)) + 2
        for arr, gx, gy in glyphs:
            if arr is None:
                continue
            x0, y0 = int(round(gx)), base + int(round(gy))
            ys, xs = slice(max(y0, 0), min(y0 + arr.shape[0], h)), slice(max(x0, 0), min(x0 + arr.shape[1], w))
            sub = arr[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0]
            np.maximum(mask[ys, xs], sub, out=mask[ys, xs])
        return mask


def _blend(frame: np.ndarray, mask: np.ndarray, x: int, y: int, color: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    mh, mw = min(mask.shape[0], h - y), min(mask.shape[1], w - x)
    if mh <= 0 or mw <= 0:
        return
    a = mask[:mh, :mw, None].astype(np.float32) / 255
    roi = frame[y : y + mh, x : x + mw]
    roi[:] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)


class Overlay:
    def __init__(self, font_path: str | None = None, size: int = 32):
        self.font_path = find_font(font_path)
        self.size = size
        self._shaped = None
        if self.font_path:
            try:
                self._shaped = (ShapedText(self.font_path, size), ShapedText(self.font_path, int(size * 0.6)))
            except ImportError:
                pass  # uharfbuzz / freetype-py not installed -> Pillow fallback
        if self._shaped is None:
            from PIL import ImageFont

            if self.font_path:
                self._pil = (ImageFont.truetype(self.font_path, size), ImageFont.truetype(self.font_path, int(size * 0.6)))
            else:
                self._pil = (ImageFont.load_default(),) * 2

    def _text(self, frame: np.ndarray, text: str, x: int, y: int, big: bool, color=(255, 255, 255)) -> None:
        if self._shaped is not None:
            _blend(frame, self._shaped[0 if big else 1].render(text), x, y, color[::-1])
        else:
            from PIL import Image, ImageDraw

            img = Image.fromarray(frame[:, :, ::-1])
            ImageDraw.Draw(img).text((x, y), text, font=self._pil[0 if big else 1], fill=color)
            frame[:] = np.asarray(img)[:, :, ::-1]

    def draw(self, frame_bgr: np.ndarray, sentence: str, status: str, signing: bool) -> np.ndarray:
        import cv2

        out = frame_bgr.copy()
        h, w = out.shape[:2]
        bar = int(h * 0.17)
        shade = out[h - bar :].astype(np.float32) * 0.35
        out[h - bar :] = shade.astype(np.uint8)
        self._text(out, sentence or "…", 16, h - bar + 4, big=True)
        self._text(out, status, 16, h - int(self.size * 0.95), big=False, color=(200, 200, 200))
        cv2.circle(out, (w - 24, 24), 10, (60, 60, 230) if signing else (90, 200, 90), -1, cv2.LINE_AA)
        return out
