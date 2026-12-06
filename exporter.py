"""
악보 이미지 내보내기 (PNG/JPG ZIP, A4 PDF) + 화질/용량 설정.

화질 설정은 docs/app.js 의 EXPORT_QUALITY 와 같은 값을 쓴다.
악보는 대부분 흑백이라 흑백 JPEG 로 저장하면 글자 선명도는 유지하면서
용량이 원본 PNG 의 수십 분의 1 수준으로 줄어든다.
"""

from __future__ import annotations

import io
import zipfile

from fpdf import FPDF
from PIL import Image

# key: (표시 이름, 최대 가로 px 또는 None, 흑백 여부, JPEG 품질 또는 None=PNG)
QUALITY_PRESETS = {
    "original": ("원본 (PNG, 용량 큼)", None, False, None),
    "high": ("고화질 (컬러 JPEG, 가로 2000px)", 2000, False, 92),
    "standard": ("보통 · 권장 (흑백 JPEG, 가로 1600px)", 1600, True, 85),
    "small": ("작게 (흑백 JPEG, 가로 1200px)", 1200, True, 75),
}
DEFAULT_QUALITY = "standard"

PX_TO_MM = 0.264583


def prepare_image(img: Image.Image, quality: str) -> tuple[bytes, str]:
    """화질 설정에 맞게 이미지를 줄이고 인코딩. (데이터, 확장자) 반환."""
    _, max_w, gray, jpeg_q = QUALITY_PRESETS[quality]
    im = img
    if max_w and im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    if gray:
        im = im.convert("L")
    elif im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    buf = io.BytesIO()
    if jpeg_q is None:
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "png"
    im.save(buf, format="JPEG", quality=jpeg_q, optimize=True)
    return buf.getvalue(), "jpg"


def create_image_zip(images: list[Image.Image], base_name: str = "score", quality: str = DEFAULT_QUALITY) -> bytes:
    """이미지 ZIP 생성 (원본은 PNG, 그 외는 JPG)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, img in enumerate(images):
            data, ext = prepare_image(img, quality)
            zf.writestr(f"{base_name}_{i + 1:03d}.{ext}", data)
    return buf.getvalue()


def create_auto_layout_pdf(
    images: list[Image.Image], margin_mm: float, spacing_mm: float, quality: str = DEFAULT_QUALITY
) -> bytes:
    """A4 PDF - 이미지를 위에서부터 순서대로 배치."""
    pdf = FPDF(unit="mm", format="A4")
    page_w, page_h = 210, 297
    content_w = page_w - 2 * margin_mm

    pdf.set_auto_page_break(auto=False)
    pdf.add_page()
    cursor_y = margin_mm

    for img in images:
        data, _ = prepare_image(img, quality)
        img_w, img_h = img.size
        display_w = content_w
        display_h = content_w * img_h / img_w

        # 페이지 넘침 시 새 페이지
        if cursor_y + display_h > page_h - margin_mm and cursor_y > margin_mm:
            pdf.add_page()
            cursor_y = margin_mm

        pdf.image(io.BytesIO(data), x=margin_mm, y=cursor_y, w=display_w, h=display_h)
        cursor_y += display_h + spacing_mm

    return bytes(pdf.output())


def create_individual_pdf(images: list[Image.Image], quality: str = DEFAULT_QUALITY) -> bytes:
    """개별 PDF - 1이미지 = 1 A4 페이지, 중앙 배치."""
    pdf = FPDF(unit="mm", format="A4")
    page_w, page_h = 210, 297
    margin = 10
    content_w = page_w - 2 * margin
    content_h = page_h - 2 * margin

    for img in images:
        pdf.add_page()
        data, _ = prepare_image(img, quality)
        img_w, img_h = img.size
        scale = min(content_w / img_w, content_h / img_h)
        display_w = img_w * scale
        display_h = img_h * scale
        x = (page_w - display_w) / 2
        y = (page_h - display_h) / 2
        pdf.image(io.BytesIO(data), x=x, y=y, w=display_w, h=display_h)

    return bytes(pdf.output())
