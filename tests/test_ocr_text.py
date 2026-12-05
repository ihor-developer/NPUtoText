from types import SimpleNamespace
import unittest

import numpy as np
import pymupdf as pdf

from _nputotext_ocr import Ocr
from nputotext import add_layer


class OcrTextTests(unittest.TestCase):
    def test_selectable_text_preserves_symbols_and_both_alphabets(self):
        expected = (
            "Check ✓, sum ∑ and limit ≤. Grüße!",
            "Нехай i позначає індекс. Ґанок і вхід відкриті.",
            "Ґанок ≤ 5. 中文 і український текст.",
        )
        boxes = np.array([[(72, y), (450, y), (450, y + 20), (72, y + 20)]
                          for y in (90, 130, 170)])
        recognition = SimpleNamespace(txts=expected, scores=(0.93, 0.97, 0.97))
        ocr = Ocr.__new__(Ocr)
        ocr.eastern = lambda inputs: recognition
        ocr.engine = SimpleNamespace(
            text_det=lambda image: SimpleNamespace(boxes=boxes),
            text_cls=lambda crops: SimpleNamespace(cls_res=[("0", 1.0)] * len(crops), img_list=crops),
            text_rec=lambda inputs: SimpleNamespace(txts=(expected[0],), scores=(0.99,)),
        )
        lines = ocr.recognize(np.full((595, 842, 3), 255, dtype=np.uint8), lambda box: False)
        self.assertEqual(expected, tuple(line.text for line in lines))

        font = pdf.Font(script=pdf.mupdf.UCDN_SCRIPT_LATIN)
        for rotation in (0, 90, 180, 270):
            with self.subTest(rotation=rotation), pdf.open() as document:
                page = document.new_page()
                page.set_cropbox(pdf.Rect(25, 30, 550, 750))
                page.draw_rect(pdf.Rect(30, 30, 200, 150), fill=(0.4, 0.5, 0.6))
                page.set_rotation(rotation)
                original_pixels = page.get_pixmap(dpi=144).samples

                def to_page(quad):
                    return [pdf.Point(*point) * page.derotation_matrix for point in quad]

                self.assertEqual(list(expected), add_layer(page, lines, to_page, font))
                with pdf.open(stream=document.tobytes()) as output:
                    self.assertEqual(list(expected), output[0].get_text().splitlines())
                    self.assertEqual(original_pixels, output[0].get_pixmap(dpi=144).samples)


if __name__ == "__main__":
    unittest.main()
