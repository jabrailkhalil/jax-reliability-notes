"""Replay completed OCR observations. Read one JSON record per line on stdin."""

import argparse
import json
import sys
from dataclasses import dataclass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    return type(x) in (float, int) and -sys.float_info.max <= x <= sys.float_info.max


def natural(n):
    return type(n) is int and n >= 0


def fields(record, names):
    require(set(record) == set(names.split()), f"expected fields: {names}")


def unique_fields(pairs):
    record = dict(pairs)
    require(len(record) == len(pairs), "duplicate JSON key")
    return record


@dataclass(frozen=True)
class Observation:
    polygon: tuple
    text: str
    confidence: float
    box: tuple

    @classmethod
    def parse(cls, row):
        require(
            isinstance(row, list) and len(row) == 3,
            "expected [polygon, text, confidence]",
        )
        polygon, text, score = row
        require(isinstance(text, str) and text, "missing source text")
        require(number(score) and 0 <= score <= 1, "invalid confidence")
        require(
            isinstance(polygon, list) and len(polygon) == 4, "expected four corners"
        )
        for point in polygon:
            require(
                isinstance(point, list) and len(point) == 2 and all(map(number, point)),
                "invalid point",
            )
        xs, ys = zip(*polygon)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        width, height = right - left, bottom - top
        require(number(width) and number(height), "invalid bounding box")
        area = width * height
        require(0 < area <= sys.float_info.max / 2, "invalid bounding box")
        # A crossed loop can have nonzero signed area. All four corners
        # of a convex box must turn in the same direction.
        turns = []
        for i, (x, y) in enumerate(polygon):
            px, py = polygon[i - 1]
            nx, ny = polygon[(i + 1) % 4]
            turns.append((x - px) * (ny - y) - (y - py) * (nx - x))
        require(min(turns) > 0 or max(turns) < 0, "expected a convex quadrilateral")
        return cls(
            tuple(map(tuple, polygon)), text, score, (left, top, right, bottom, area)
        )


def associate(previous, observations):
    """Keep only mutual best IoU matches with no competing split/merge evidence."""
    old_degree = [0] * len(previous)
    new_degree = [0] * len(observations)
    candidates = {}
    for i, track in enumerate(previous):
        x1, y1, x2, y2, a = track.item.box
        for j, item in enumerate(observations):
            u1, v1, u2, v2, b = item.box
            width = max(0, min(x2, u2) - max(x1, u1))
            height = max(0, min(y2, v2) - max(y1, v1))
            overlap = width * height
            # A small fragment of a split can have low IoU but be fully contained.
            if 2 * overlap >= min(a, b):
                old_degree[i] += 1
                new_degree[j] += 1
            if 2 * overlap >= a + b - overlap:  # IoU >= 0.5
                candidates[j] = i

    # Every IoU candidate also contributes to both degrees. Degree one rules
    # out both a better match and a tie, independently of traversal order.
    return {
        j: previous[i]
        for j, i in candidates.items()
        if old_degree[i] == new_degree[j] == 1
    }


@dataclass
class Track:
    id: int
    item: Observation
    revision: int = 1
    seen: int = 1
    translation: str | None = None

    def key(self):
        return {"id": self.id, "revision": self.revision}

    def visible(self):
        return {
            **self.key(),
            "polygon": [list(point) for point in self.item.polygon],
            "text": self.item.text,
            "confidence": self.item.confidence,
            "translation": self.translation,
        }


class Replay:
    def __init__(self, settle=2):
        require(natural(settle) and settle in (1, 2), "settle must be 1 or 2")
        self.settle = settle
        self.generation = None
        self.tracks = []

    def _output(self, status, events=(), dispatches=()):
        return {
            "generation": self.generation,
            "status": status,
            "visible": [track.visible() for track in self.tracks],
            "events": list(events),
            "dispatches": list(dispatches),
        }

    def step(self, record):
        require(isinstance(record, dict), "expected an object")
        op = record.get("op")
        if op == "snapshot":
            fields(record, "op items")
            self._items(record)
            return {"status": "snapshot", "items": record["items"]}

        generation = record.get("generation")
        require(natural(generation), "invalid generation")
        if op == "reset":
            fields(record, "op generation space")
            require(
                isinstance(record["space"], str) and record["space"].strip(),
                "missing coordinate space",
            )
            require(
                self.generation is None or generation > self.generation,
                "generation must advance",
            )
            self.generation = generation
            self.space = record["space"]
            self.seq = self.time_ms = -1
            self.next_id = 1
            self.tracks = []
            return self._output("reset")

        require(self.generation is not None, "start with a reset")
        if op == "result":
            return self._result(record)
        require(op == "frame", "unknown operation")
        status = record.get("status", "ok")
        require(status in ("ok", "failed", "cancelled"), "unknown frame status")
        keys = "op generation seq time_ms"
        if "status" in record:
            keys += " status"
        fields(record, keys + (" items" if status == "ok" else ""))
        seq, now = record["seq"], record["time_ms"]
        require(natural(seq) and number(now) and now >= 0, "invalid sequence or time")
        require(generation <= self.generation, "reset before changing generation")
        if generation < self.generation or seq <= self.seq or now < self.time_ms:
            return self._output("stale")

        if status == "ok":
            observations = self._items(record)
        self.seq, self.time_ms = seq, now
        if status != "ok":
            return self._output(status)
        return self._observe(observations)

    @staticmethod
    def _items(record):
        require(isinstance(record["items"], list), "expected a list of items")
        return [Observation.parse(row) for row in record["items"]]

    def _observe(self, observations):
        matches = associate(self.tracks, observations)
        kept = {track.id for track in matches.values()}
        events = [
            {"kind": "removed", **t.key()} for t in self.tracks if t.id not in kept
        ]
        current, dispatches = [], []
        for j, item in enumerate(observations):
            old = matches.get(j)
            if old is None:
                track = Track(self.next_id, item)
                self.next_id += 1
                events.append({"kind": "added", **track.key()})
            elif item.text != old.item.text:
                track = Track(old.id, item, old.revision + 1)
                events.append({"kind": "changed", **track.key()})
            else:
                track = Track(old.id, item, old.revision, old.seen + 1, old.translation)
                if item.polygon != old.item.polygon:
                    events.append({"kind": "moved", **track.key()})
            current.append(track)
            if track.seen == self.settle:
                dispatches.append(
                    {"generation": self.generation, **track.key(), "text": item.text}
                )
        self.tracks = current
        return self._output("ok", events, dispatches)

    def _result(self, record):
        fields(record, "op generation id revision text translation")
        for key in ("id", "revision"):
            require(natural(record[key]) and record[key] > 0, f"invalid {key}")
        for key in ("text", "translation"):
            require(isinstance(record[key], str) and record[key], f"invalid {key}")
        for track in self.tracks:
            if (
                record["generation"] == self.generation
                and record["id"] == track.id
                and record["revision"] == track.revision
                and record["text"] == track.item.text
                and track.seen >= self.settle
                and track.translation is None
            ):
                track.translation = record["translation"]
                return self._output("accepted")
        return self._output("discarded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settle", type=int, choices=(1, 2), default=2)
    replay = Replay(parser.parse_args().settle)
    for line_no, line in enumerate(sys.stdin.buffer, 1):
        try:
            record = json.loads(line.decode("utf-8"), object_pairs_hook=unique_fields)
            output = replay.step(record)
        except ValueError as exc:
            parser.error(f"line {line_no}: {exc}")
        print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
