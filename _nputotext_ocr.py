from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import median
import sys

import numpy as np


@dataclass
class Line:
    text: str
    quad: np.ndarray  # In text order: top left, top right, bottom right, bottom left.


class NpuDetector:
    def __init__(self, cpu, model_path: Path):
        self.cpu = cpu
        self.model_path = model_path
        self.core = None
        self.requests = {}
        self.used_npu = False
        try:
            from openvino import Core

            core = Core()
            if any(device.split(".")[0] == "NPU" for device in core.available_devices):
                core.set_property({"CACHE_DIR": str(model_path.parent / "openvino")})
                self.core = core
        except (ImportError, OSError, RuntimeError):
            pass
        if self.core is None:
            print("OCR device: CPU (Intel NPU unavailable).", file=sys.stderr)

    def __call__(self, tensor: np.ndarray) -> np.ndarray:
        if self.core is None:
            return self.cpu(tensor)

        height, width = tensor.shape[-2:]
        # The detector runs at up to about 2000 px. Two fixed shapes cover common paper sizes.
        short_side = 1536 if min(height, width) <= 1536 else 2016
        shape = (2016, short_side) if height >= width else (short_side, 2016)
        unavailable = shape in self.requests and self.requests[shape] is None
        if height > shape[0] or width > shape[1] or unavailable:
            return self.cpu(tensor)

        try:
            request = self.requests.get(shape)
            if request is None:
                print("Preparing Intel NPU for text detection…", file=sys.stderr)
                model = self.core.read_model(self.model_path)
                model.reshape([1, 3, *shape])
                request = self.core.compile_model(model, "NPU").create_infer_request()
                self.requests[shape] = request
            # White padding in PP-OCRv6 detector input space. Crop the score map back.
            padded = np.ones((1, 3, *shape), dtype=np.float32)
            padded[:, :, :height, :width] = tensor
            scores = request.infer([padded])[0]
            if scores.shape != (1, 1, *shape):
                raise RuntimeError(f"unexpected detector output shape {scores.shape}")
            scores = scores[:, :, :height, :width]
            if not np.isfinite(scores).all():
                raise RuntimeError("detector returned invalid scores")
            if not self.used_npu:
                print("OCR device: Intel NPU for detection, CPU for recognition.", file=sys.stderr)
                self.used_npu = True
            return scores
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            self.requests[shape] = None
            reason = str(error).partition("\n")[0] or type(error).__name__
            print(f"Intel NPU detection unavailable for {shape[1]}×{shape[0]}. Using CPU. {reason}",
                  file=sys.stderr)
            return self.cpu(tensor)


class Ocr:
    def __init__(self, cache: Path):
        from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR
        from rapidocr.ch_ppocr_rec import TextRecognizer

        print("Loading OCR models (downloaded once on first use)…", file=sys.stderr)
        self.engine = RapidOCR(params={
            "Global.model_root_dir": str(cache),
            "Global.log_level": "warning",
            "Det.lang_type": LangDet.MULTI,
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": ModelType.MEDIUM,
            "Det.limit_type": "max",
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": ModelType.MEDIUM,
            "Rec.rec_batch_num": 4,
        })
        det = self.engine.text_det
        det.session = NpuDetector(det.session, cache / "PP-OCRv6_det_medium.onnx")
        eastern = deepcopy(self.engine.cfg.Rec)
        eastern.ocr_version = OCRVersion.PPOCRV5
        eastern.model_type = ModelType.MOBILE
        eastern.lang_type = LangRec.ESLAV
        self.eastern = TextRecognizer(eastern)

    def recognize(self, rgb: np.ndarray, covered) -> list[Line]:
        from rapidocr.ch_ppocr_rec import TextRecInput
        from rapidocr.utils.process_img import get_rotate_crop_image

        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        detected = self.engine.text_det(bgr)
        if detected.boxes is None:
            return []

        quads, crops = [], []
        for box in detected.boxes:
            if covered(box):
                continue
            box = box.astype(np.float32)
            width = max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3]))
            height = max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2]))
            if min(width, height) < 2:
                continue
            crop = get_rotate_crop_image(bgr, box)
            if int(height) / int(width) >= 1.5:
                box = np.roll(box, -1, axis=0)
            quads.append(box)
            crops.append(crop)
        if not crops:
            return []

        oriented = self.engine.text_cls(crops)
        for index, (angle, confidence) in enumerate(oriented.cls_res):
            if angle == "180" and confidence > self.engine.text_cls.cls_thresh:
                quads[index] = np.roll(quads[index], -2, axis=0)

        eastern = self.eastern(TextRecInput(img=oriented.img_list, return_word_box=False))
        results = list(zip(eastern.txts, eastern.scores, strict=True))
        # Clear Cyrillic runs can skip the larger Latin model. Recheck ambiguous and Latin lines.
        ambiguous = [index for index, (text, score) in enumerate(results)
                     if score < 0.96 or cyrillic_evidence(text) < 3]
        if ambiguous:
            latin = self.engine.text_rec(TextRecInput(
                img=[oriented.img_list[index] for index in ambiguous], return_word_box=False,
            ))
            for index, text, score in zip(ambiguous, latin.txts, latin.scores, strict=True):
                results[index] = choose_text(results[index], (text, score))

        return [Line(" ".join(text.split()), box) for box, (text, score) in zip(quads, results, strict=True)
                if text.strip() and score >= 0.50]


def cyrillic_evidence(text: str) -> int:
    # Letters without an ordinary Latin lookalike give stronger script evidence.
    return sum(letter in "бгґджзийлпфцчшщьюяєїыэъё" for letter in text.lower())


def choose_text(eastern, latin):
    east_text, east_score = eastern
    latin_text, latin_score = latin
    recognized_letters = [c for c in east_text if c.isalpha()]
    cyrillic_count = sum("\u0400" <= c <= "\u052f" for c in recognized_letters)
    evidence = cyrillic_evidence(east_text)
    if cyrillic_count >= 2 and evidence and east_score >= max(0.55, latin_score - 0.10):
        return eastern
    if cyrillic_count == 0 and east_score >= latin_score + 0.15 and not any(c in "ÄÖÜäöüßẞ" for c in latin_text):
        # Names and abbreviations can still benefit from a second recognizer.
        return eastern
    if not latin_text.strip():
        return eastern
    return latin


def reading_order(lines: list[Line]) -> list[Line]:
    if len(lines) < 2:
        return lines
    directions = [line.quad[1] - line.quad[0] for line in lines]
    turns = [round(np.arctan2(y, x) / (np.pi / 2)) % 4 for x, y in directions]
    turn = Counter(turns).most_common(1)[0][0]
    axis = np.array(((1, 0), (0, 1), (-1, 0), (0, -1))[turn])
    down = np.array((-axis[1], axis[0]))
    boxes = []
    for line in lines:
        x, y = line.quad @ axis, line.quad @ down
        boxes.append((x.min(), y.min(), x.max(), y.max(), line))

    def gaps(items, axis):
        end = items[0][axis + 2]
        for index, item in enumerate(items[1:], 1):
            yield item[axis] - end, index
            end = max(end, item[axis + 2])

    def order(items):
        by_row = sorted(items, key=lambda item: item[1])
        height = max(1, median(item[3] - item[1] for item in items))
        gap, split = max(gaps(by_row, 1), key=lambda cut: (cut[0], -abs(cut[1] - len(items) / 2)),
                         default=(0, 0))
        if len(items) >= 6 and gap >= height * 1.25:
            return order(by_row[:split]) + order(by_row[split:])
        by_column = sorted(items, key=lambda item: item[0])
        for gap, split in sorted(gaps(by_column, 0), reverse=True):
            if gap < height * 1.5:
                break
            left, right = by_column[:split], by_column[split:]
            if min(len(left), len(right)) < 3:
                continue
            overlap = min(max(item[3] for item in side) for side in (left, right))
            overlap -= max(min(item[1] for item in side) for side in (left, right))
            if overlap >= height * 2:
                return order(left) + order(right)
        result, row = [], []
        for item in by_row:
            if row and item[1] - row[0][1] > height * 0.5:
                result.extend(sorted(row, key=lambda entry: entry[0]))
                row = []
            row.append(item)
        result.extend(sorted(row, key=lambda entry: entry[0]))
        return result

    return [item[-1] for item in order(boxes)]
