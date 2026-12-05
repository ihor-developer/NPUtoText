# NPUtoText

Run `nputt` from the directory you want to process. It searches that directory and its subfolders for PDFs and writes a searchable `name-OCRED.pdf` alongside each source. It skips existing outputs and reports failures per file.

## Install on Windows

Use 64-bit Python 3.11 or newer. From the project directory, install the CLI with `uv` if you have it:

```powershell
uv tool install .
```

Alternatively, run `python -m pip install .`. Then switch to the directory containing your PDFs and run:

```powershell
nputt
```

The first scanned PDF triggers a model download. On Windows the models and compiled NPU cache live under `%LOCALAPPDATA%\NPUtoText\models`. OCR runs locally. Intel NPU detection requires an installed [Intel NPU driver](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html). The same detector runs on the CPU if OpenVINO cannot use the NPU.

## What goes into the PDF

The tool renders pages in memory for recognition and adds invisible Unicode text to the original page contents. Images, vectors, page rotation, and annotations stay in the PDF. Before publishing, it compares rendered pixels for every changed page. It keeps existing selectable text and checks image-bearing pages for text that is still missing. Copies that need no new layer are byte-identical to their source.

PP-OCRv6 Medium detects text and reads English and German. The PP-OCRv5 East Slavic recognizer reads Ukrainian and helps route mixed-script pages line by line. The tool corrects text-line orientation for recognition, uses whitespace to estimate column reading order, and reports likely document languages in the terminal. Short samples can produce an undetermined language. [PP-OCRv6 models and benchmarks](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html) · [PP-OCRv5 language coverage](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html)
