"""Indonesian Not Angka (numerical notation) OMR backend -> SATB MusicXML."""

from __future__ import annotations

from pathlib import Path

from omr_engines.base import OmrEngine, OmrEngineError, OmrResult, validate_musicxml
from omr_engines.not_angka.compiler import compile_dsl_to_musicxml
from omr_engines.not_angka.dsl import parse_dsl
from omr_engines.not_angka.ocr_opencv import _get_rapidocr, find_tesseract, scan_with_opencv
from omr_engines.not_angka.preprocess import (
    load_grayscale_image,
    preprocess_page_image,
    segment_page,
)


class NotAngkaEngine(OmrEngine):
    """Lightweight offline OMR backend for Indonesian Not Angka choral scores (OpenCV + RapidOCR)."""

    name = "not_angka"

    def is_available(self) -> bool:
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
        except Exception:
            return False
        try:
            import rapidocr  # noqa: F401

            return True
        except Exception:
            return find_tesseract() is not None

    def run(
        self,
        image_paths: list[Path],
        work_dir: Path,
        output_path: Path,
        source_input: Path | None = None,
    ) -> OmrResult:
        if not image_paths:
            raise OmrEngineError("NotAngkaEngine received no page images.")
        if not self.is_available():
            raise OmrEngineError(
                "NotAngkaEngine requires opencv-python, numpy, and rapidocr (or tesseract)."
            )

        rapid_ocr = _get_rapidocr()
        layouts = []
        for idx, img_path in enumerate(image_paths):
            gray = load_grayscale_image(str(img_path))
            pre = preprocess_page_image(gray)
            layouts.append(segment_page(pre, page_index=idx, rapid_ocr=rapid_ocr))

        dsl_text = scan_with_opencv(layouts)
        score = parse_dsl(dsl_text)
        if not any(score.measures_by_voice.values()):
            raise OmrEngineError(
                "No Not Angka choral measures were detected in the scan."
            )

        xml_str, _report = compile_dsl_to_musicxml(
            score, layout="short_satb", tb_octave_shift=True
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(xml_str, encoding="utf-8")
        validate_musicxml(output_path)

        return OmrResult(
            engine=self.name,
            input_path=source_input or image_paths[0],
            output_musicxml=output_path,
            pages_processed=len(image_paths),
        )
