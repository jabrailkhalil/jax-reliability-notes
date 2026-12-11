# Review a DVC output by email

I built this small example for [DVC discussion #11128](https://github.com/treeverse/dvc/discussions/11128).
A colleague opens one HTML file, picks points on a chart and sends back row notes as JSON.
The sender needs Python 3.10+ with its standard library. The reviewer just needs a browser.

## Try the sample

[Download the standalone HTML file](https://github.com/jabrailkhalil/jax-reliability-notes/raw/refs/heads/lab/dvc-offline-review/examples/dvc-review/review.html) and open it locally.
It includes 12 synthetic rows. You can try it offline.

![The chart, CSV and one note for epoch 6](preview.png)

Open `review.html` in a browser with JavaScript enabled. Try selecting `epoch-06` in
the synthetic training log. Training loss falls while validation loss rises. Add a
note, move to `epoch-11`, then choose **Export notes**. You can also focus a point
and press ←, →, Home or End. The notes stay in this tab, so download
the JSON file before closing it. Email that file back.

## Check the returned notes

I used [this version of the CSV](https://github.com/jabrailkhalil/jax-reliability-notes/blob/332a53a0aac6258067e3efe01af1d6c2ac33cf73/examples/dvc-review/example.csv) for the sample.
In this directory, replace `notes.json` with the downloaded filename.
The second command regenerates the same report under a fresh filename.

```sh
python review.py verify example.csv --revision 332a53a0aac6258067e3efe01af1d6c2ac33cf73 --metric "Validation F1" --notes notes.json
python review.py build example.csv --revision 332a53a0aac6258067e3efe01af1d6c2ac33cf73 --metric "Validation F1" --output copy.html
python -m unittest -v
```

## Use your own output

First retrieve one approved CSV from a pinned DVC revision.
For example, set `REPO` to your project path and `REV` to the full commit hash in your shell.

```sh
dvc get "$REPO" output/metrics.csv --rev "$REV" -o sample.csv
python review.py build sample.csv --revision "$REV" --metric "Validation F1" --output run.html
python review.py verify sample.csv --revision "$REV" --metric "Validation F1" --notes notes.json
```

Use a metric name from your CSV header. Supply the same CSV path,
full Git commit ID and metric name to both commands. The script reads only the
specified inputs and its local template. It never runs Git or DVC. The HTML
contains **every field** in the CSV, so prepare a shareable subset first.
The browser makes no network requests.

- Use UTF-8 comma-separated CSV up to 64 KiB with 1–32 data rows and 2–6 columns.
  The first header must be `id`. Use unique, unpadded headers up to 40 characters.
  Fields are single-line text up to 128 characters.
- Give each row a unique, case-sensitive ID up to 32 characters. IDs and revisions
  start with an ASCII letter or digit and may also contain dots, underscores or
  hyphens. Revisions can be up to 64 characters.
- Pick a numeric column with up to 7 whole and 6 decimal digits, optionally
  negative. The plot follows CSV order. Each note can hold 2,000 characters.

Verification checks the format, supplied revision, metric, SHA-256 of the original
CSV bytes and each row ID. It rejects duplicate or unknown IDs and never writes
to the source. It cannot authenticate the reviewer or prove that the supplied
revision produced those bytes.


## Checks

I ran 12 unit tests and tried the offline report in Chromium and Firefox, including a narrow Chromium viewport.
I also ran a local pipeline with DVC 3.67.1 and changed a score from 0.765 to 0.761.
Fetching the pinned revision returned 0.765. The exported notes verified against that version.
Changing the CSV bytes, revision or metric made verification fail in each case.
