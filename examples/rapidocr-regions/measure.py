"""Check the replay against the original screen layout rather than OCR order."""

import argparse
import json
from pathlib import Path

from replay import Replay


def slot(polygon, labels):
    # The fixture has four large, non-overlapping label rectangles.
    x = sum(p[0] for p in polygon) / 4
    y = sum(p[1] for p in polygon) / 4
    hits = [
        key
        for key, label in labels.items()
        for x0, y0, x1, y1 in [label["bounds"]]
        if x0 <= x <= x1 and y0 <= y <= y1
    ]
    assert len(hits) == 1, (polygon, hits)
    return hits[0]


def check(records, truth, settle, reorder):
    tracker = Replay(settle)
    assert tracker.step(records[0])["status"] == "reset"
    previous = {}
    seen_ids = set()
    dispatches = []
    removals = []
    changes = []
    cleared = []
    missed = []
    observations = 0
    continuations = 0
    for raw, scene in zip(records[1:], truth, strict=True):
        seq = scene["seq"]
        assert seq == raw["seq"]
        labels = scene["truth"]
        if reorder and seq % 2 == 0:
            raw = {**raw, "items": raw["items"][::-1]}
        outcome = tracker.step(raw)
        assert outcome["status"] == "ok"
        live = {slot(row["polygon"], labels): row for row in outcome["visible"]}
        assert len(live) == len(labels) == len(outcome["visible"])
        assert len({row["id"] for row in live.values()}) == len(live)
        expected_removed = {row["id"] for k, row in previous.items() if k not in live}
        actual_removed = {e["id"] for e in outcome["events"] if e["kind"] == "removed"}
        assert expected_removed == actual_removed
        expected_changes = {
            (previous[key]["id"], previous[key]["revision"] + 1)
            for key, label in labels.items()
            if key in previous and previous[key]["text"] != label["text"]
        }
        actual_changes = [
            (event["id"], event["revision"])
            for event in outcome["events"]
            if event["kind"] == "changed"
        ]
        assert sorted(actual_changes) == sorted(expected_changes)
        removals.extend([seq] * len(expected_removed))
        observations += len(live)
        for key, item in live.items():
            text = labels[key]["text"]
            assert item["text"] == text, (seq, key, item["text"], text)
            if key not in previous:
                assert item["id"] not in seen_ids
                seen_ids.add(item["id"])
                assert item["revision"] == 1 and item["translation"] is None
            else:
                old = previous[key]
                continuations += 1
                assert old["id"] == item["id"], (seq, key, old["id"], item["id"])
                changed = old["text"] != text
                assert item["revision"] == old["revision"] + int(changed)
                if changed:
                    changes.append((seq, key))
                    if old["translation"] is not None:
                        cleared.append(seq)
                    else:
                        missed.append(old["text"])
                    assert item["translation"] is None
                else:
                    assert item["translation"] == old["translation"]
        for job in outcome["dispatches"]:
            dispatches.append(seq)
            output = tracker.step(
                {"op": "result", **job, "translation": "seen " + job["text"]}
            )
            assert output["status"] == "accepted"
            live = {slot(row["polygon"], labels): row for row in output["visible"]}
        for item in live.values():
            if item["translation"] is not None:
                assert item["translation"] == "seen " + item["text"]
        previous = live
    assert changes == [(3, "total"), (5, "order"), (13, "total"), (14, "total")]
    assert cleared == {1: [3, 5, 13, 14], 2: [3, 5]}[settle]
    assert missed == {1: [], 2: ["Total 2459", "Total 2458"]}[settle]
    assert removals == [7, 11, 11, 11, 11]
    assert (
        dispatches
        == {
            1: [1, 1, 1, 1, 3, 5, 9, 12, 12, 12, 12, 13, 14],
            2: [2, 2, 2, 2, 4, 6, 10, 13, 13, 13, 15],
        }[settle]
    )
    return dict(
        observations=observations,
        continuous_pairs=continuations,
        unique_ids=len(seen_ids),
        text_changes=len(changes),
        cleared_translations=len(cleared),
        superseded_before_dispatch=missed,
        removals=len(removals),
        dispatches=len(dispatches),
        dispatch_frames=dispatches,
    )


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the replay assertions are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, default=Path(__file__).parent / "fixtures"
    )
    directory = parser.parse_args().directory
    truth = json.loads((directory / "scene.json").read_text(encoding="utf-8"))["frames"]
    records = [
        json.loads(line)
        for line in (directory / "frames.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(truth) == 15
    for settle in (1, 2):
        result = check(records, truth, settle, False)
        assert check(records, truth, settle, True) == result
        print(json.dumps({"settle": settle, **result}))


if __name__ == "__main__":
    main()
