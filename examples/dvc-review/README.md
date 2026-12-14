# Review a DVC output by email

I built two offline examples for [DVC discussion #11128](https://github.com/treeverse/dvc/discussions/11128).
Download an HTML file and open it locally in a browser with JavaScript enabled.
You can disconnect from the network. The reviewer needs no Git, DVC or Python.

## Comment on an entire plot

**[Download the plot demo](https://github.com/jabrailkhalil/jax-reliability-notes/raw/refs/heads/lab/dvc-offline-review/examples/dvc-review/plots.html)** · [Source plots](https://github.com/jabrailkhalil/jax-reliability-notes/tree/0339d6c309ffcc40c02b1a79460996a2e20e391e/examples/dvc-review/plots)

Select the PNG, SVG or PDF and type a comment. Try turning the page in
`changes.pdf`. The comment stays with the whole file. Switch plots to add or edit
other notes, then **Export notes** and email the JSON back. Drafts stay in this
tab until you close it.

![A comment covering both pages of a PDF, with a second note on a PNG](plot-preview.png)

### Send your own plots

Run these commands in `examples/dvc-review` with Python 3.10+ in a virtual
environment. Set `REPO` to your DVC repository and `REV` to the full Git commit.
Replace the example paths with your outputs. You can also use a single file.

```sh
python -m pip install -r requirements-plots.txt
dvc get "$REPO" output --rev "$REV" -o recovered
python plots.py build recovered/loss.png recovered/validation.svg recovered/changes.pdf --revision "$REV" --output report.html
```

Check the previews before sharing `report.html`. The sender renders the plots
to static PNG previews, including every PDF page. The report contains the
filenames, previews, revision and SHA-256 digests of the original files.
It omits local directory paths. Use trusted plots cleared for sharing.

When the JSON comes back, use the same files and revision. Replace `notes.json`
with the downloaded filename. To verify the demo instead, use the files in
`plots/` and set `REV` to `0339d6c309ffcc40c02b1a79460996a2e20e391e`.

```sh
python plots.py verify recovered/loss.png recovered/validation.svg recovered/changes.pdf --revision "$REV" --notes notes.json
```

Verification checks every filename and original file hash, the supplied
revision, and at most one comment per file. It cannot authenticate the reviewer.
The JSON contains no previews. Each note uses the filename as its `id`.

- Choose 1–8 files with distinct basenames, up to 8 MiB each and 16 pages total.
  The combined PNG previews can be up to 8 MiB before base64 encoding.
- Use static PNGs up to 32 megapixels, self-contained UTF-8 SVGs or unencrypted
  PDFs. Each preview fits within 1,800 × 1,800 pixels. Fonts can vary by machine.
- Each comment holds up to 2,000 characters. Clear the text to remove a comment.

## Review individual CSV rows

[Download the CSV demo](https://github.com/jabrailkhalil/jax-reliability-notes/raw/refs/heads/lab/dvc-offline-review/examples/dvc-review/review.html).
It includes 12 synthetic rows. The sender only needs Python 3.10+ with its standard library.

![The chart, CSV and one note for epoch 6](preview.png)

Open `review.html` in a browser with JavaScript enabled. Try selecting `epoch-06` in
the synthetic training log. Training loss falls while validation loss rises. Add a
note, move to `epoch-11`, then choose **Export notes**. You can also focus a point
and press ←, →, Home or End. The notes stay in this tab, so download
the JSON file before closing it. Email that file back.

### Check the returned row notes

I used [this version of the CSV](https://github.com/jabrailkhalil/jax-reliability-notes/blob/332a53a0aac6258067e3efe01af1d6c2ac33cf73/examples/dvc-review/example.csv) for the sample.
In this directory, replace `notes.json` with the downloaded filename.
The second command regenerates the same report under a fresh filename.

```sh
python review.py verify example.csv --revision 332a53a0aac6258067e3efe01af1d6c2ac33cf73 --metric "Validation F1" --notes notes.json
python review.py build example.csv --revision 332a53a0aac6258067e3efe01af1d6c2ac33cf73 --metric "Validation F1" --output copy.html
python -m unittest -v test_review
```

### Use your own CSV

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

Run `python -m unittest -v` after installing the plot dependencies for both suites.
The [workflow](../../.github/workflows/dvc-review.yml) also runs a DVC pipeline
twice, retrieves the older revision with all three plots and checks the downloaded
notes in offline Chromium and Firefox.

I ran 12 CSV unit tests and tried the CSV report in Chromium and Firefox, including a narrow Chromium viewport.
I also ran a local pipeline with DVC 3.67.1 and changed a score from 0.765 to 0.761.
Fetching the pinned revision returned 0.765. The exported notes verified against that version.
Changing the CSV bytes, revision or metric made verification fail in each case.
