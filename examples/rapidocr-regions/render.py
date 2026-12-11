"""Run OCR on synthetic text frames. No desktop capture, model training or translator."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont
import rapidocr

# Scene membership and exact render strings come from the fixture, independent
# of the recognized text, the engine's output ordering or the association code.
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
SHIFTS = [(0, 0), (2, 1), (-2, 0), (0, 2), (-1, 0), (2, -1), (-2, 1), (0, 0)]
POSITIONS = {
    "total": (55, 35),
    "order": (55, 130),
    "left": (55, 232),
    "right": (655, 232),
}


def frame(number, font):
    dx, dy = SHIFTS[(number - 1) % len(SHIFTS)]
    labels = {
        "total": "Total 2450" if number <= 2 else "Total 2459",
        "order": "Order ready" if number <= 4 else "Order not ready",
        "left": "Copy",
        "right": "Copy",
    }
    if number in (7, 8):
        del labels["right"]
    if number == 11:
        labels.clear()
    if number == 13:
        labels["total"] = "Total 2458"
    image = Image.new("RGB", (960, 336), "white")
    draw = ImageDraw.Draw(image)
    truth = {}
    for key, text in labels.items():
        x, y = POSITIONS[key]
        xy = (x + dx, y + dy)
        draw.text(xy, text, font=font, fill="black")
        truth[key] = {"text": text, "bounds": draw.textbbox(xy, text, font=font)}
    return image, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="a new output directory")
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=False)
    font = ImageFont.truetype(str(FONT), 46)
    ocr = rapidocr.RapidOCR()
    models = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(rapidocr.__file__).parent.rglob("*.onnx")
    }
    manifest = Path(__file__).parent / "fixtures" / "models.sha256"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split()
        if models.get(name) != expected:
            raise SystemExit(f"Model file changed or missing: {name}")
    header = dict(op="reset", generation=1, space="canvas-960x336")
    raw = [header]
    sizes = []
    for index in range(1, 16):
        image, truth = frame(index, font)
        image.save(directory / f"frame-{index:02}.png")
        start = perf_counter()
        result = ocr(image, use_cls=False)
        elapsed_ms = (perf_counter() - start) * 1000
        if result.boxes is None:
            assert not result.txts and not result.scores
            items = []
        else:
            items = [
                [box.tolist(), text, float(score)]
                for box, text, score in zip(
                    result.boxes, result.txts, result.scores, strict=True
                )
            ]
        raw.append(
            dict(
                op="frame",
                generation=1,
                seq=index,
                time_ms=(index - 1) * 100,
                items=items,
            )
        )
        sizes.append(dict(seq=index, truth=truth, recognition_ms=elapsed_ms))
        print(index, [r[1] for r in items], round(elapsed_ms, 1))
    (directory / "frames.jsonl").write_text(
        "".join(json.dumps(s, allow_nan=False) + "\n" for s in raw)
    )
    report = {
        "versions": {
            p: version(p) for p in ("rapidocr", "onnxruntime", "pillow", "numpy")
        },
        "font_sha256": hashlib.sha256(FONT.read_bytes()).hexdigest(),
        "frames": sizes,
    }
    (directory / "scene.json").write_text(json.dumps(report, indent=2) + "\n")
    assert len(raw) == 16 and not raw[11]["items"]
    assert all(raw[i]["items"] for i in [1, 2, 3, 5, 6, 12, 14])


if __name__ == "__main__":
    main()
