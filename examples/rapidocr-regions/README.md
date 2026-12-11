# Replaying OCR regions

I wanted to test a specific case from [my downstream RFC](https://github.com/RapidAI/RapidOCR/discussions/762#discussioncomment-19444696). When “Pay $10” changes to “Pay $18” in the same place, the old translation must disappear on the **first** changed frame, even when the next translation waits for confirmation.

Run the synthetic trace with Python 3.10+ and the standard library.

```sh
python replay.py --settle 2 < example.jsonl
python replay.py --settle 1 < example.jsonl
python -m unittest -v
python measure.py
```

In the first run, line 3 requests a translation. Line 4 supplies a fake reply. On line 5 the region still has ID 1, its revision is 2 and its translation is empty. The late reply on line 9 is discarded because the region disappeared.

## What changed when I waited for two reads

I rendered 15 frames and ran RapidOCR 3.10.1 once per frame on CPU. The labels move by a few pixels. Two say `Copy`. A number changes, an order gains the word `not`, and one frame is blank. I replayed the same [OCR observations](fixtures/frames.jsonl) with an immediate fake reply to each request.

| What I counted | First read | Second matching read |
|---|---:|---:|
| Recognized regions across the 15 frames | 54 | 54 |
| Same ID on consecutive appearances | 45/45 | 45/45 |
| Text revisions detected | 4/4 | 4/4 |
| Visible translations cleared on a change | 4 | 2 |
| Removals on the first absent frame | 5/5 | 5/5 |
| Translation requests | 13 | 11 |

The two saved requests have a cost. After the blank frame, the counter reads `2459 → 2458 → 2459 → 2459`. Waiting for a repeat skips the first two readings, including the real change to `2458`. The output stays empty until the last frame. I would use immediate invalidation either way.

`measure.py` assigns each detected polygon to a [rendered label](fixtures/scene.json) by its center, independently of the tracker. It checks text, identity, revisions, removals and request timing. It repeats the checks with the OCR order reversed on even frames. These are fixed synthetic cases. The fake replies have no network delay. I test delayed replies separately in the unit tests.

### Optional fresh OCR run

I used Python 3.12 on Ubuntu 24.04 with DejaVu Sans. In a clean environment with `fonts-dejavu-core` installed, run the following from this directory. The first run may download model files. The script checks the [recorded model hashes](fixtures/models.sha256) and writes to a new directory.

```sh
python -m pip install -r requirements-ocr.txt
python render.py /tmp/ocr-scenes
python measure.py /tmp/ocr-scenes
```

I disabled the angle classifier for upright text. The 100 ms timestamps are a virtual clock. The per-frame recognition times in the JSON include startup effects and depend on the machine.

## Input and output

Each UTF-8 JSON line produces one output line. The replay reads completed observations. It captures no screen and calls no translator.

* `reset` starts a strictly higher integer generation and names its coordinate space. Reset on a new source, crop, transform, OCR profile, grouping policy, translator configuration or scene. IDs restart at 1 within each generation.
* `frame` carries a generation, increasing integer `seq`, nondecreasing `time_ms` and `items`. Each item is `[polygon, text, confidence]` with four `[x,y]` corners of a strictly convex quadrilateral in either winding order, exact nonempty text and confidence in [0, 1]. An empty array removes all regions immediately. For `status` equal to `failed` or `cancelled`, omit `items`. These frames advance ordering but leave observations and settling counts intact. Older frames return `stale`.
* Live outputs include `visible`, `events` and `dispatches`. To simulate a reply, copy a dispatch intact and add `"op":"result"` and a string `translation`. A reply is eligible just once, for the current generation, ID, revision and source text. It uses the latest polygon.
* `snapshot` takes only `items` and returns them without touching the live session.

For a successful, nonempty [RapidOCROutput](https://github.com/RapidAI/RapidOCR/blob/0eef63ec6f4c73b61d94779a18aa9c164971bc4c/python/rapidocr/utils/output.py), convert aligned results with

```python
items = [[box.tolist(), text, float(score)]
         for box, text, score in zip(output.boxes, output.txts, output.scores, strict=True)]
```

### Assumptions to test

I use axis-aligned bounding boxes and require intersection over union of at least 0.5. If another box on either side covers at least half the smaller box, I retire the ambiguous identity. That extra check catches an unequal split where the smaller fragment has low IoU. It can also drop IDs in crowded layouts. Large jumps and crossing tracks remain unreliable.

New regions emit `added`. Exact text changes emit `changed` and invalidate any reply. Geometry changes alone emit `moved`. A successful absence emits `removed`. Two-observation mode delays only dispatch until the same ID and text recur. It can wait indefinitely on changing text. One-observation mode dispatches immediately.

This experiment measures event behavior on supplied observations. OCR accuracy, display latency, caching across regions and a timed fallback are outside this example.
