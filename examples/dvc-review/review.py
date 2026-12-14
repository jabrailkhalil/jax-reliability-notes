"""Pack one explicit CSV for offline review, or check returned notes against it."""

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re

FORMAT = "dvc-review/1"
CSV_LIMIT = 64 * 1024
JSON_LIMIT = 1024 * 1024
ROW_LIMIT = 32
NOTE_LIMIT = 2000
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
DECIMAL = re.compile(r"-?[0-9]{1,7}(?:\.[0-9]{1,6})?")
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
BAD_NOTE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")


def read_limited(path, limit):
    if not path.is_file():
        raise ValueError("Expected an existing regular file.")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"File exceeds {limit} bytes.")
    return raw


def load_source(path, revision, metric):
    if not REVISION.fullmatch(revision):
        raise ValueError(
            "Invalid revision. Use the full commit hash or a short version ID."
        )
    raw = read_limited(path, CSV_LIMIT)
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = next(reader, [])
    if not 2 <= len(columns) <= 6 or columns[0] != "id":
        raise ValueError("Expected 2–6 columns with id first.")
    if any(
        not c or len(c) > 40 or c.strip() != c or CONTROL.search(c) for c in columns
    ):
        raise ValueError("Use nonempty, unpadded column names up to 40 characters.")
    if len({c.casefold() for c in columns}) != len(columns):
        raise ValueError("Duplicate column name.")
    if metric not in columns[1:]:
        raise ValueError("Choose a metric column other than id.")
    index = columns.index(metric)
    rows, seen = [], set()
    for number, row in enumerate(reader, 1):
        if number > ROW_LIMIT:
            raise ValueError(f"More than {ROW_LIMIT} rows. Prepare a smaller CSV.")
        if len(row) != len(columns):
            raise ValueError(f"Row {number} has the wrong number of fields.")
        if not ID.fullmatch(row[0]) or row[0] in seen:
            raise ValueError(f"Row {number} needs a unique, valid id.")
        if not DECIMAL.fullmatch(row[index]):
            raise ValueError(
                f"Row {number} needs a decimal with up to 7 whole and 6 fractional digits."
            )
        if any(len(x) > 128 or CONTROL.search(x) for x in row):
            raise ValueError(
                f"Row {number} contains a control character or a field over 128 characters."
            )
        seen.add(row[0])
        rows.append(row)
    if not rows:
        raise ValueError("The CSV needs at least one data row.")
    source = {
        "format": FORMAT,
        "revision": revision,
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "metric": metric,
    }
    return {"source": source, "columns": columns, "rows": rows, "noteLimit": NOTE_LIMIT}


def render(report, template_name="template.html"):
    template = Path(__file__).with_name(template_name).read_text(encoding="utf-8")
    script = template.split('<script id="app">', 1)[1].split("</script>", 1)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    # JSON string quoting alone does not stop the HTML parser at a closing script tag.
    data = json.dumps(report, ensure_ascii=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace("__SCRIPT_HASH__", digest).replace("__REPORT_JSON__", data)


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key.")
    return obj


def verify(report, path):
    return verify_notes(report["source"], {row[0] for row in report["rows"]}, path)


def verify_notes(source, ids, path):
    payload = json.loads(
        read_limited(path, JSON_LIMIT).decode("utf-8"), object_pairs_hook=unique_object
    )
    if not isinstance(payload, dict) or set(payload) != set(source) | {"notes"}:
        raise ValueError("Unexpected notes document.")
    for key, value in source.items():
        if payload[key] != value:
            raise ValueError(f"Notes do not match {key}.")
    notes = payload["notes"]
    ids = set(ids)
    if not isinstance(notes, list) or not 1 <= len(notes) <= len(ids):
        raise ValueError("Expected one or more notes, at most one per id.")
    for item in notes:
        if not isinstance(item, dict) or set(item) != {"id", "note"}:
            raise ValueError("Each note must have exactly an id and note.")
        identifier, note = item["id"], item["note"]
        if not isinstance(identifier, str) or identifier not in ids:
            raise ValueError("Unknown or duplicate id.")
        ids.remove(identifier)
        if (
            not isinstance(note, str)
            or not 1 <= len(note) <= NOTE_LIMIT
            or BAD_NOTE.search(note)
            or not re.search(r"[^\s\ufeff]", note)
        ):
            raise ValueError("Invalid note text.")
    return len(notes)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("build", "verify"):
        command = commands.add_parser(name)
        command.add_argument("csv", type=Path)
        command.add_argument("--revision", required=True)
        command.add_argument("--metric", required=True)
        command.add_argument(
            "--output" if name == "build" else "--notes", required=True, type=Path
        )
    args = cli.parse_args(argv)
    try:
        report = load_source(args.csv, args.revision, args.metric)
        if args.command == "build":
            if args.output.suffix.lower() != ".html":
                raise ValueError("Choose a new .html file.")
            html = render(report)
            with args.output.open("x", encoding="utf-8", newline="\n") as out:
                out.write(html)
            print(f"Built a report with {len(report['rows'])} rows.")
        else:
            count = verify(report, args.notes)
            print(f"Verified {count} row note(s) against the CSV and revision.")
    except (ValueError, OSError, csv.Error, RecursionError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
