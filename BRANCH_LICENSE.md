# Branch license notice

**Branch:** `feature/yolo26-paddleocr-pytorch`

This branch is a **mixed-license** delivery and has its own license notice,
separate from `main`:

| Scope | License |
|---|---|
| `yoloocr/`, `configs/yolo26_text/`, `converter/yolo26_text_converter.py`, OCR entry points/validation scripts that import `yoloocr`, and converted YOLO26-Text weights | **AGPL-3.0-only** (see [`yoloocr/LICENSE`](yoloocr/LICENSE) and [`yoloocr/README.md`](yoloocr/README.md)) |
| Everything else in this branch, including `pytorchocr/`, PP-OCRv6 configs/conversion and `ptstructure/` | **Apache-2.0** (see [`LICENSE`](LICENSE)) |

The full inventory is in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## What this means

- `main` remains Apache-2.0. This branch's AGPL-3.0 scope does not relicense
  `main` or files that are not part of this branch.
- A git branch is **not** a legal boundary. If this branch is published,
  merged, or packaged, the AGPL-3.0 obligations follow the component files and
  the converted YOLO26-Text weights wherever they are distributed.
- If `main` must stay purely Apache-2.0, do not merge the AGPL-3.0 component
  into it; publish the component separately or keep this branch isolated.
- Distributing the combined work under AGPL-3.0 would require replacing the
  root license and meeting AGPL source/network-use obligations.
- The converted YOLO26-Text weights are not committed. If distributed, they
  are part of the AGPL-3.0 component.

This is technical information, not legal advice.
