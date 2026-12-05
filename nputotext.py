import argparse
from collections import Counter
from hashlib import sha256
from itertools import groupby
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pymupdf as pdf


LANGUAGES = {"en": "English", "de": "German", "uk": "Ukrainian"}


def language_votes(text: str, votes: Counter):
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    DetectorFactory.seed = 0
    words = text.split()
    for start in range(0, len(words), 70):
        sample = " ".join(words[start:start + 70])
        letters = sum(char.isalpha() for char in sample)
        if letters < 25:
            continue
        try:
            guess = detect_langs(sample)[0]
        except LangDetectException:
            continue
        if guess.lang in LANGUAGES and guess.prob >= 0.85:
            votes[guess.lang] += letters


def covered_by_text(rect: "pdf.Rect", words: list["pdf.Rect"]) -> bool:
    if rect.is_empty:
        return True
    intervals = []
    vertical = rect.width < rect.height
    for word in words:
        shared = rect & word
        if shared.is_empty:
            continue
        if vertical and shared.width >= min(rect.width, word.width) * 0.5:
            intervals.append((shared.y0, shared.y1))
        elif not vertical and shared.height >= min(rect.height, word.height) * 0.5:
            intervals.append((shared.x0, shared.x1))
    end = rect.y0 if vertical else rect.x0
    coverage = 0.0
    for start, stop in sorted(intervals):
        coverage += max(0, stop - max(start, end))
        end = max(end, stop)
    return coverage >= (rect.height if vertical else rect.width) * 0.55


def add_layer(page, lines, to_page, font):
    import pymupdf as pdf

    names = {entry[4] for entry in page.get_fonts()}
    font_names = {}
    fallback = None
    shape = page.new_shape()
    inserted = []
    for line in lines:
        top_left, top_right, bottom_right, bottom_left = to_page(line.quad)
        across = ((top_right - top_left) + (bottom_right - bottom_left)) * 0.5
        down = ((bottom_left - top_left) + (bottom_right - top_right)) * 0.5
        height = abs(down)
        if height < 0.1 or abs(across) < 0.1:
            continue
        font_size = height / (font.ascender - font.descender)
        spans = []
        for supported, characters in groupby(line.text, key=lambda char: bool(font.has_glyph(ord(char)))):
            span_font = font
            if not supported:
                if fallback is None:
                    fallback = pdf.Font("cjk")
                span_font = fallback
            text = "".join(characters)
            spans.append((text, span_font, span_font.text_length(text, fontsize=font_size)))
        advance = sum(width for _, _, width in spans)
        if advance <= 0:
            continue
        baseline = top_left + down * (font.ascender / (font.ascender - font.descender))
        # PyMuPDF's morph matrix uses PDF coordinates, with positive y pointing up.
        transform = pdf.Matrix(across.x / advance, -across.y / advance,
                               -down.x / height, down.y / height, 0, 0)
        offset = 0.0
        written = 0
        for text, span_font, width in spans:
            if span_font not in font_names:
                name = "NPUtoText"
                while name in names:
                    name += "_"
                names.add(name)
                page.insert_font(fontname=name, fontbuffer=span_font.buffer)
                font_names[span_font] = name
            origin = baseline + across * (offset / advance)
            written += shape.insert_text(origin, text, fontsize=font_size, fontname=font_names[span_font],
                                         render_mode=3, morph=(origin, transform))
            offset += width
        if written:
            inserted.append(line.text)
    shape.commit()
    return inserted


def render_signature(page):
    import pymupdf as pdf

    scale = min(2, 3000 / max(page.rect.width, page.rect.height))
    pixmap = page.get_pixmap(matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB)
    return pixmap.width, pixmap.height, sha256(pixmap.samples_mv).digest()


def ocr_page(page, get_ocr):
    import numpy as np
    import pymupdf as pdf

    from _nputotext_ocr import reading_order

    words = [word for word in page.get_text("words") if any(c.isalnum() for c in word[4])]
    native = " ".join(word[4] for word in words)
    if not page.get_contents() or (words and not page.get_image_info()):
        return [], native, None

    # Render for recognition only. Keep the high-resolution raster for line crops.
    rect = page.rect
    zoom = min(300 / 72, 4200 / max(rect.width, rect.height))
    pixmap = page.get_pixmap(matrix=pdf.Matrix(zoom, zoom), colorspace=pdf.csRGB, annots=False)
    rgb = np.frombuffer(pixmap.samples_mv, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
    matrix = pdf.Matrix(1 / zoom, 1 / zoom) * page.derotation_matrix

    def to_page(quad):
        return [pdf.Point(float(x) + pixmap.x, float(y) + pixmap.y) * matrix for x, y in quad]

    existing = [pdf.Rect(word[:4]) for word in words]

    def covered(quad):
        if not existing:
            return False
        points = to_page(quad)
        bounds = pdf.Rect(min(p.x for p in points), min(p.y for p in points),
                          max(p.x for p in points), max(p.y for p in points))
        return covered_by_text(bounds, existing)

    lines = reading_order(get_ocr().recognize(rgb, covered))
    if not lines:
        return [], native, None
    signature = render_signature(page)
    font = pdf.Font(script=pdf.mupdf.UCDN_SCRIPT_LATIN)
    inserted = add_layer(page, lines, to_page, font)
    return inserted, native, signature


def process_pdf(source: Path, destination: Path, get_ocr):
    import pymupdf as pdf

    votes = Counter()
    line_count = empty_pages = 0
    signatures = {}
    with NamedTemporaryFile(prefix=".nputotext-", suffix=".tmp", dir=destination.parent,
                            delete=False) as pending:
        staged = Path(pending.name)
    try:
        with pdf.open(source) as document:
            if not document.is_pdf or not document.page_count:
                raise ValueError("a non-empty PDF is required")
            if document.needs_pass:
                raise ValueError("PDF requires a password")
            for index, page in enumerate(document, 1):
                progress = sys.stderr.isatty()
                if progress:
                    print(f"\r  Page {index}/{document.page_count}", end="", file=sys.stderr, flush=True)
                try:
                    lines, native, signature = ocr_page(page, get_ocr)
                finally:
                    if progress:
                        print("\r" + " " * 24 + "\r", end="", file=sys.stderr, flush=True)
                if lines:
                    signatures[index - 1] = signature
                line_count += len(lines)
                empty_pages += not lines and not native
                language_votes("\n".join([native, *lines]), votes)
            if line_count:
                document.save(staged, deflate=True, encryption=pdf.PDF_ENCRYPT_KEEP)
            else:
                shutil.copyfile(source, staged)
        if signatures:
            with pdf.open(staged) as output:
                for page_number, signature in signatures.items():
                    if render_signature(output[page_number]) != signature:
                        raise RuntimeError(f"page {page_number + 1} changed visually after adding OCR")
        # Publish only a finished file, and let either of two simultaneous runs win safely.
        if os.name == "nt":
            staged.rename(destination)
        else:
            os.link(staged, destination)
    finally:
        staged.unlink(missing_ok=True)

    threshold = max(25, sum(votes.values()) * 0.15)
    languages = [LANGUAGES[code] for code, count in votes.most_common() if count >= threshold]
    return line_count, empty_pages, ", ".join(languages) or "undetermined"


def run(root: Path) -> int:
    paths = []
    walk_errors = []
    for folder, dirs, names in os.walk(root, onerror=walk_errors.append):
        directory = Path(folder)
        if hasattr(os.path, "isjunction"):
            dirs[:] = [name for name in dirs if not os.path.isjunction(directory / name)]
        for name in names:
            path = directory / name
            if path.suffix.casefold() == ".pdf" and not path.stem.casefold().endswith("-ocred") and path.is_file():
                paths.append(path)
    paths.sort(key=lambda path: str(path).casefold())
    if not paths and not walk_errors:
        print("No PDFs found in this directory or its subfolders.")
        return 0

    ocr = None
    initialization_error = None

    def get_ocr():
        nonlocal ocr, initialization_error
        if initialization_error is not None:
            raise RuntimeError(initialization_error)
        if ocr is None:
            from filelock import FileLock

            from _nputotext_ocr import Ocr

            cache = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "NPUtoText" / "models"
            try:
                cache.mkdir(parents=True, exist_ok=True)
                with FileLock(cache / "download.lock", timeout=300):
                    ocr = Ocr(cache)
            except Exception as error:
                initialization_error = f"OCR initialization failed: {error}"
                raise RuntimeError(initialization_error) from error
        return ocr

    written = skipped = 0
    failed = len(walk_errors)
    for error in walk_errors:
        print(f"Cannot scan {error.filename}: {error.strerror}", file=sys.stderr)
    for index, path in enumerate(paths, 1):
        destination = path.with_name(f"{path.stem}-OCRED.pdf")
        print(f"[{index}/{len(paths)}] {path.relative_to(root)}", flush=True)
        if os.path.lexists(destination):
            print("  Skipped (output already exists).")
            skipped += 1
            continue
        try:
            lines, empty_pages, language = process_pdf(path, destination, get_ocr)
        except Exception as error:
            if isinstance(error, FileExistsError) and os.path.lexists(destination):
                print("  Skipped (output already exists).")
                skipped += 1
            else:
                print(f"  Failed: {error}", file=sys.stderr)
                failed += 1
        else:
            print(f"  {destination.name} · {lines} OCR lines added · {language}")
            if empty_pages:
                print(f"  No selectable text found on {empty_pages} page(s), including any blank pages.")
            written += 1
    print(f"{written} written · {skipped} skipped · {failed} failed")
    return int(bool(failed))


def main() -> int:
    parser = argparse.ArgumentParser(description="Add selectable text to PDFs in this directory and its subfolders.")
    parser.parse_args()
    try:
        return run(Path.cwd())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
