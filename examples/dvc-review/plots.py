"""Pack whole plots into an offline HTML report or check returned file notes."""

import argparse
import base64
import hashlib
import io
from pathlib import Path
import xml.etree.ElementTree as ET

from review import CONTROL, NOTE_LIMIT, REVISION, read_limited, render, verify_notes

FILE_LIMIT = 8 * 1024 * 1024
PREVIEW_LIMIT = 8 * 1024 * 1024
PAGE_LIMIT = 16
EDGE = 1800


def read_plots(paths, revision):
    if not REVISION.fullmatch(revision):
        raise ValueError("Supply the full commit hash or a short version ID.")
    if not 1 <= len(paths) <= 8:
        raise ValueError("Choose 1–8 plots.")
    seen = set()
    for path in paths:
        name = path.name
        if path.suffix.lower() not in (".png", ".svg", ".pdf"):
            raise ValueError("Choose PNG, SVG or PDF files.")
        if (
            len(name) > 160
            or name.strip() != name
            or CONTROL.search(name)
            or "\\" in name
            or name.casefold() in seen
        ):
            raise ValueError("Use distinct, printable filenames up to 160 characters.")
        seen.add(name.casefold())
        yield name, read_limited(path, FILE_LIMIT)


def manifest(revision, digests):
    return {"format": "dvc-plots/1", "revision": revision, "plots": digests}


def check_notes(paths, revision, notes):
    # Verification only needs the original files, never a renderer or a preview.
    hashes = {
        name: hashlib.sha256(raw).hexdigest()
        for name, raw in read_plots(paths, revision)
    }
    return verify_notes(manifest(revision, hashes), hashes, notes)


def render_svg(raw):
    import resvg_py

    text = raw.decode("utf-8-sig")
    if "<!ENTITY" in text:
        raise ValueError("Use a self-contained SVG without entity declarations.")
    svg = ET.fromstring(text)
    if svg.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("Expected an SVG document.")
    for node in svg.iter():
        for key, value in node.attrib.items():
            if key.rsplit("}", 1)[-1] == "href" and not value.startswith(
                ("#", "data:image/png;base64,", "data:image/jpeg;base64,")
            ):
                raise ValueError(
                    "Use a self-contained SVG without external references."
                )
    # Matplotlib commonly writes sizes in pt. Specify a DPI for physical units.
    return resvg_py.svg_to_bytes(svg_string=text, width=EDGE, height=EDGE, dpi=96.0)


def pages(name, raw, remaining):
    from PIL import Image

    suffix = Path(name).suffix.lower()
    if remaining < 1:
        raise ValueError(f"Limit the report to {PAGE_LIMIT} pages in total.")
    if suffix == ".pdf":
        import pypdfium2 as pdf

        try:
            with pdf.PdfDocument(raw) as document:
                if not 1 <= len(document) <= remaining:
                    raise ValueError(
                        f"Choose a nonempty PDF within the {PAGE_LIMIT}-page report limit."
                    )
                for page in document:
                    try:
                        edge = max(page.get_size())
                        if edge <= 0:
                            raise ValueError("Empty PDF page.")
                        bitmap = page.render(scale=EDGE / edge)
                        try:
                            yield bitmap.to_pil().convert("RGB")
                        finally:
                            bitmap.close()
                    finally:
                        page.close()
        except pdf.PdfiumError as exc:
            raise ValueError("Cannot render PDF. Use an unencrypted PDF.") from exc
    else:
        if suffix == ".svg":
            raw = render_svg(raw)
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            if image.width * image.height > 32_000_000 or image.is_animated:
                raise ValueError("Use a static PNG up to 32 megapixels.")
            image.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS)
            clean = image.convert("RGBA")
            clean.info.clear()
            yield clean


def build(paths, revision):
    from PIL import Image

    digests, previews = {}, []
    remaining, budget = PAGE_LIMIT, PREVIEW_LIMIT
    for name, raw in read_plots(paths, revision):
        digests[name] = hashlib.sha256(raw).hexdigest()
        images = []
        try:
            for image in pages(name, raw, remaining):
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                budget -= buf.tell()
                if budget < 0:
                    raise ValueError("Previews exceed 8 MiB. Send fewer plots.")
                images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
                remaining -= 1
        except (
            ET.ParseError,
            OSError,
            Image.DecompressionBombError,
            ValueError,
        ) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        previews.append(images)
    return {
        "source": manifest(revision, digests),
        "pages": previews,
        "noteLimit": NOTE_LIMIT,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("build", "verify"):
        command = commands.add_parser(name)
        command.add_argument("files", nargs="+", type=Path)
        command.add_argument("--revision", required=True)
        command.add_argument(
            "--output" if name == "build" else "--notes", required=True, type=Path
        )
    args = cli.parse_args(argv)
    try:
        if args.command == "build":
            if args.output.suffix.lower() != ".html":
                raise ValueError("Choose a new .html file.")
            html = render(build(args.files, args.revision), "plots-template.html")
            with args.output.open("x", encoding="utf-8", newline="\n") as out:
                out.write(html)
            print(f"Built a report with {len(args.files)} plot(s).")
        else:
            count = check_notes(args.files, args.revision, args.notes)
            print(
                f"Verified {count} plot note(s) against the original files and revision."
            )
    except ImportError:
        cli.error(
            "Install the sender dependencies with pip install -r requirements-plots.txt"
        )
    except (OSError, ValueError, RecursionError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
