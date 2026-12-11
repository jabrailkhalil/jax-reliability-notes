import json
import subprocess
import sys
import unittest
from itertools import combinations
from pathlib import Path

from replay import Replay


def item(text="OPEN", left=0, right=90, score=0.98):
    return [[[left, 0], [right, 0], [right, 20], [left, 20]], text, score]


def reset(generation=1):
    return {"op": "reset", "generation": generation, "space": "canvas-640x120"}


def frame(seq, *items, generation=1):
    return {
        "op": "frame",
        "generation": generation,
        "seq": seq,
        "time_ms": 80 * seq,
        "items": list(items),
    }


def failure(seq, status="failed"):
    return {
        "op": "frame",
        "generation": 1,
        "seq": seq,
        "time_ms": 80 * seq,
        "status": status,
    }


def result(dispatch, translation="OUVERT"):
    return {"op": "result", **dispatch, "translation": translation}


def kinds(output):
    return [event["kind"] for event in output["events"]]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.lab = Replay()
        self.step = self.lab.step
        self.step(reset())

    def test_jitter_retains_identity_and_late_result_uses_current_coordinates(self):
        first = self.step(frame(1, item()))
        self.assertEqual(first["events"], [{"kind": "added", "id": 1, "revision": 1}])
        self.assertEqual(first["dispatches"], [])
        second = self.step(frame(2, item(left=1, right=91)))
        self.assertEqual(kinds(second), ["moved"])
        (request,) = second["dispatches"]
        newest = item(left=4, right=94)
        third = self.step(frame(3, newest))
        self.assertEqual(third["dispatches"], [])
        painted = self.step(result(request))
        self.assertEqual(painted["status"], "accepted")
        self.assertEqual(painted["visible"][0]["polygon"], newest[0])
        self.assertEqual(self.step(result(request, "duplicate"))["status"], "discarded")
        fourth = self.step(frame(4, item(left=4, right=94, score=0.74)))
        self.assertEqual(fourth["visible"][0]["confidence"], 0.74)
        self.assertEqual(fourth["visible"][0]["translation"], "OUVERT")
        self.assertEqual(fourth["events"], [])
        self.assertEqual(fourth["dispatches"], [])

    def test_duplicate_labels_follow_positions_when_order_reverses(self):
        left, right = item(), item(left=300, right=390)
        self.step(frame(1, left, right))
        output = self.step(frame(2, right, left))
        self.assertEqual([x["id"] for x in output["visible"]], [2, 1])
        self.assertEqual(output["events"], [])
        self.assertEqual(len(output["dispatches"]), 2)
        painted = self.step(result(output["dispatches"][0]))
        self.assertEqual(
            [x["translation"] for x in painted["visible"]], ["OUVERT", None]
        )

    def test_motion_at_and_beyond_half_iou(self):
        self.step(frame(1, item()))
        # 60/120 overlap ratio, then 59/121.
        same = self.step(frame(2, item(left=30, right=120)))
        self.assertEqual(same["visible"][0]["id"], 1)
        moved = self.step(frame(3, item(left=61, right=151)))
        self.assertEqual(kinds(moved), ["removed", "added"])
        self.assertEqual(moved["visible"][0]["id"], 2)
        self.assertEqual(moved["dispatches"], [])

    def test_overlap_against_a_discrete_pixel_oracle(self):
        intervals = list(combinations(range(-1, 7), 2))
        for a, b in intervals:
            for c, d in intervals:
                before, after = set(range(a, b)), set(range(c, d))
                keep = 2 * len(before & after) >= len(before | after)
                lab = Replay()
                lab.step(reset())
                lab.step(frame(1, item("old", a, b)))
                row = lab.step(frame(2, item("new", c, d)))["visible"][0]
                self.assertEqual(
                    (row["id"], row["revision"]),
                    (1, 2) if keep else (2, 1),
                    (a, b, c, d),
                )

    def test_unequal_split_and_merge_retire_even_the_dominant_fragment(self):
        whole = item("ONE TWO")
        pieces = [item("ONE", 0, 75), item("TWO", 75, 90)]
        self.step(frame(1, whole))
        split = self.step(frame(2, *pieces))
        self.assertEqual(kinds(split), ["removed", "added", "added"])
        self.assertEqual([x["id"] for x in split["visible"]], [2, 3])
        merged = self.step(frame(3, whole))
        self.assertEqual(kinds(merged), ["removed", "removed", "added"])
        self.assertEqual(merged["visible"][0]["id"], 4)

    def test_ambiguous_ties_do_not_affect_a_separate_region(self):
        separate = item("B", 200, 290)
        self.step(frame(1, item(), item(), separate))
        output = self.step(frame(2, item(), separate))
        self.assertEqual([row["id"] for row in output["visible"]], [4, 3])
        self.assertEqual([x["id"] for x in output["dispatches"]], [3])
        self.assertEqual(kinds(output), ["removed", "removed", "added"])

    def test_digit_negation_punctuation_and_raw_whitespace_invalidate_immediately(self):
        texts = [
            "Pay $10",
            "Pay $18",
            "Do not pay $18",
            "Do not pay $18!",
            "Do not pay $18! ",
        ]
        for revision, text in enumerate(texts, 1):
            output = self.step(frame(2 * revision, item(text)))
            self.assertEqual(kinds(output), ["added" if revision == 1 else "changed"])
            visible = output["visible"][0]
            self.assertEqual((visible["id"], visible["revision"]), (1, revision))
            self.assertEqual(visible["text"], text)
            self.assertIsNone(visible["translation"])
            self.assertEqual(output["dispatches"], [])
            confirmed = self.step(frame(2 * revision + 1, item(text)))
            (request,) = confirmed["dispatches"]
            self.assertEqual(self.step(result(request))["status"], "accepted")

    def test_reverting_to_old_text_cannot_resurrect_a_delayed_result(self):
        self.step(frame(1, item()))
        (old,) = self.step(frame(2, item()))["dispatches"]
        self.step(frame(3, item("NOT OPEN")))
        self.step(frame(4, item()))
        (fresh,) = self.step(frame(5, item()))["dispatches"]
        self.assertEqual(fresh["revision"], 3)
        self.assertEqual(self.step(result(old))["status"], "discarded")
        self.assertEqual(
            self.step(result({**fresh, "text": "open"}))["status"], "discarded"
        )
        self.assertEqual(self.step(result(fresh))["status"], "accepted")

    def test_failure_is_neither_a_blank_nor_a_confirmation(self):
        first = self.step(frame(1, item()))
        for seq, status in [(2, "failed"), (3, "cancelled")]:
            output = self.step(failure(seq, status))
            self.assertEqual(output["status"], status)
            self.assertEqual(output["visible"], first["visible"])
            self.assertEqual(output["events"], [])
            self.assertEqual(output["dispatches"], [])
        self.assertEqual(self.step(frame(2))["status"], "stale")
        (request,) = self.step(frame(4, item()))["dispatches"]
        blank = self.step(frame(5))
        self.assertEqual(blank["visible"], [])
        self.assertEqual(kinds(blank), ["removed"])
        self.assertEqual(self.step(frame(6))["events"], [])
        self.assertEqual(self.step(result(request))["status"], "discarded")
        returned = self.step(frame(7, item()))
        self.assertEqual(returned["visible"][0]["id"], 2)
        self.assertEqual(returned["dispatches"], [])
        (fresh,) = self.step(frame(8, item()))["dispatches"]
        self.assertEqual(self.step(result(request))["status"], "discarded")
        self.assertEqual(self.step(result(fresh))["status"], "accepted")

    def test_duplicate_reordered_and_backdated_observations_do_not_advance(self):
        live = self.step(frame(4, item()))
        for stale in (frame(4, item()), frame(3), {**frame(5), "time_ms": 5}):
            output = self.step(stale)
            self.assertEqual(output, {**live, "status": "stale", "events": []})
        self.assertEqual(len(self.step(frame(5, item()))["dispatches"]), 1)

    def test_reset_isolates_identical_ids_and_late_ocr(self):
        self.step(frame(1, item()))
        (old,) = self.step(frame(2, item()))["dispatches"]
        self.assertEqual(self.step(reset(2))["visible"], [])
        self.step(frame(1, item(), generation=2))
        self.assertEqual(self.step(frame(99))["status"], "stale")
        (fresh,) = self.step(frame(2, item(), generation=2))["dispatches"]
        self.assertEqual(fresh, {**old, "generation": 2})
        self.assertEqual(self.step(result(old))["status"], "discarded")
        self.assertEqual(self.step(result(fresh))["status"], "accepted")
        with self.assertRaises(ValueError):
            self.step(reset(2))

    def test_snapshot_is_independent_of_live_state(self):
        self.step(frame(1, item()))
        snapshot = self.step({"op": "snapshot", "items": [item("別の画面")]})
        self.assertEqual(snapshot, {"status": "snapshot", "items": [item("別の画面")]})
        self.assertEqual(len(self.step(frame(2, item()))["dispatches"]), 1)

    def test_settling_filters_a_transient_read_without_hiding_its_change(self):
        readings = ["10", "10", "18", "10", "10"]
        for settle, expected in [(1, [1, 3, 4]), (2, [2, 5])]:
            lab = Replay(settle)
            lab.step(reset())
            sent, changed = [], []
            for seq, text in enumerate(readings, 1):
                row = lab.step(frame(seq, item(text)))
                if kinds(row) == ["changed"]:
                    changed.append(seq)
                    self.assertIsNone(row["visible"][0]["translation"])
                if row["dispatches"]:
                    sent.append(seq)
                    response = lab.step(result(row["dispatches"][0], f"reply-{seq}"))
                    self.assertEqual(response["status"], "accepted")
            self.assertEqual(sent, expected)
            self.assertEqual(changed, [3, 4])

    def test_result_before_dispatch_is_ineligible(self):
        self.step(frame(1, item()))
        guessed = {"generation": 1, "id": 1, "revision": 1, "text": "OPEN"}
        self.assertEqual(self.step(result(guessed))["status"], "discarded")
        self.assertEqual(self.step(frame(2, item()))["dispatches"], [guessed])

    def test_rotated_box_accepts_either_winding(self):
        corners = [[0, 3], [6, 0], [8, 4], [2, 7]]
        for seq, polygon in enumerate((corners, corners[::-1]), 1):
            output = self.step(frame(seq, [polygon, "OPEN", 0.9]))
            self.assertEqual(output["visible"][0]["id"], 1)
            self.assertEqual(output["visible"][0]["polygon"], polygon)

    def test_invalid_corners_with_nonempty_bounds_are_rejected(self):
        edge = 10**308
        cases = {
            # Crossed corners can enclose nonzero signed area.
            "crossed": [[0, 0], [4, 4], [0, 3], [6, 0]],
            "flat": [[0, 0], [3, 0], [6, 0], [5, 4]],
            "concave": [[0, 0], [5, 0], [1, 1], [0, 5]],
            "overflow": [[-edge, 0], [edge, 0], [edge, 1.0], [-edge, 1.0]],
        }
        for case, polygon in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.step({"op": "snapshot", "items": [[polygon, "A", 0.9]]})

    def test_invalid_frame_is_rejected_atomically(self):
        original = self.step(frame(1, item()))
        original["visible"][0]["polygon"][0][0] = 777
        for invalid in (
            frame(2, item(), item(score=float("nan"))),
            frame(2, item(score=True)),
            frame(2, item(left=90)),
            frame(2, item(text=None)),
            frame(2, [[[0, 0]], "A", 0.91]),
            frame(2, [[[0, 0], [1, 1], [2, 2], [3, 3]], "A", 0.91]),
            frame(2, item(left=float("inf"))),
            {**frame(2), "items": None},
            {**frame(2), "status": "failed"},
            {**frame(2), "generation": True},
            frame(2, generation=3),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.step(invalid)
        output = self.step(frame(2, item()))
        self.assertEqual(output["events"], [])
        self.assertEqual(len(output["dispatches"]), 1)

    def test_duplicate_json_field_stops_cli_at_bad_record(self):
        folder = Path(__file__).parent
        process = subprocess.run(
            [sys.executable, "-B", str(folder / "replay.py")],
            input=(
                json.dumps(reset()) + '\n{"op":"snapshot","items":[],"items":[]}\n'
            ).encode(),
            capture_output=True,
        )
        self.assertEqual(process.returncode, 2)
        self.assertIn(b"line 2: duplicate JSON key", process.stderr)
        self.assertEqual(len(process.stdout.splitlines()), 1)

    def test_cli_settling_comparison(self):
        folder = Path(__file__).parent
        records = (folder / "example.jsonl").read_bytes()
        traces = []
        for settle, expected in [(1, [1, 4]), (2, [2, 6])]:
            process = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(folder / "replay.py"),
                    "--settle",
                    str(settle),
                ],
                input=records,
                capture_output=True,
                check=True,
            )
            trace = [json.loads(line) for line in process.stdout.splitlines()]
            self.assertEqual(len(trace), 9)
            self.assertEqual(
                [i for i, row in enumerate(trace) if row["dispatches"]], expected
            )
            self.assertEqual(trace[3]["visible"][0]["translation"], "Payer 10 $")
            self.assertIsNone(trace[4]["visible"][0]["translation"])
            self.assertEqual(trace[-1]["status"], "discarded")
            self.assertEqual(trace[-1]["visible"], [])
            traces.append(
                [{k: v for k, v in row.items() if k != "dispatches"} for row in trace]
            )
        self.assertEqual(*traces)


if __name__ == "__main__":
    unittest.main()
