"""PDF and image input preparation for OMR engines."""

from __future__ import annotations

from pathlib import Path
import shutil

from omr_engines.base import OmrEngineError

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
SUPPORTED_PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = SUPPORTED_IMAGE_EXTS | SUPPORTED_PDF_EXTS


def render_pdf_to_images(
    pdf_path: Path, target_dir: Path, dpi: int = 300, max_dim: int = 3800
) -> list[Path]:
    """Render each page of a PDF file into high-resolution PNG images via pypdfium2."""
    try:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]
    except ImportError as exc:
        raise OmrEngineError(
            "pypdfium2 is required for PDF input. Install it in .venv."
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    base_scale = dpi / 72.0
    rendered: list[Path] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page_count = len(doc)
        if page_count == 0:
            raise OmrEngineError(f"PDF has zero pages: {pdf_path}")
        for idx in range(page_count):
            page = doc[idx]
            try:
                pw, ph = float(page.get_width()), float(page.get_height())
                scale = base_scale
                longest = max(pw, ph)
                if max_dim > 0 and longest * scale > max_dim:
                    scale = max_dim / longest
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil()
                out_img = target_dir / f"page_{idx + 1:03d}.png"
                pil_image.save(out_img, format="PNG")
                rendered.append(out_img)
            finally:
                page.close()
    finally:
        doc.close()
    return rendered


def prepare_input_images(input_path: Path, work_dir: Path, dpi: int = 300) -> list[Path]:
    """Validate input file and return local PNG/image paths inside work_dir."""
    if not input_path.is_file():
        raise OmrEngineError(f"Input file not found: {input_path}")

    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise OmrEngineError(
            f"Unsupported file format '{ext}'. Supported: .pdf, .png, .jpg, .jpeg"
        )

    pages_dir = work_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    if ext in SUPPORTED_PDF_EXTS:
        return render_pdf_to_images(input_path, pages_dir, dpi=dpi)

    dest = pages_dir / f"page_001{ext}"
    shutil.copy2(input_path, dest)
    return [dest]
