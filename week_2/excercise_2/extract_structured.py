#!/usr/bin/env python3
"""
extract_structured.py

Extract structured (JSON) data from an unstructured document using the
Claude API.

The input document can be HTML, Markdown, or plain text -- its type is
detected from the file extension. HTML input is first converted to Markdown
(preserving headings, lists, tables, links, and emphasis as faithfully as
possible) before being sent to Claude, since Markdown is a much more
token-efficient and model-friendly representation than raw HTML.

The desired output shape is supplied as a JSON Schema file. Claude's
"structured outputs" feature (output_config.format / json_schema) is used so
the response is *guaranteed* to validate against that schema -- no fragile
prompt-and-pray JSON parsing.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python extract_structured.py document.html schema.json -o result.json

    # Plain text or Markdown input works the same way:
    python extract_structured.py notes.md schema.json
    python extract_structured.py report.txt schema.json --instructions "Dates should be ISO 8601."

Requirements:
    pip install anthropic beautifulsoup4 markdownify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bs4 import BeautifulSoup, Comment
from markdownify import markdownify as md_convert

try:
    import anthropic
except ImportError:  # pragma: no cover - exercised only when dependency missing
    anthropic = None


# --------------------------------------------------------------------------
# File-type detection
# --------------------------------------------------------------------------

HTML_EXTENSIONS = {".html", ".htm", ".xhtml"}
MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdown", ".mkd"}
# Anything else (.txt, no extension, etc.) is treated as plain text and
# passed through unchanged.

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_TOKENS = 4096
# Soft ceiling before we warn the user about possible truncation / cost.
LARGE_DOCUMENT_CHAR_WARNING = 400_000


def detect_doc_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in HTML_EXTENSIONS:
        return "html"
    if suffix in MARKDOWN_EXTENSIONS:
        return "markdown"
    return "text"


# --------------------------------------------------------------------------
# HTML -> Markdown conversion
# --------------------------------------------------------------------------

def html_to_markdown(html_text: str) -> str:
    """
    Convert HTML to Markdown while retaining as much information as
    possible: headings, paragraphs, lists, tables, links, images (as
    alt-text + URL), emphasis, code blocks, and blockquotes.

    Script/style/template tags and HTML comments are stripped first since
    they carry no useful document content and would otherwise waste tokens
    or confuse the model.
    """
    soup = BeautifulSoup(html_text, "html.parser")

    # Drop non-content elements. <head> (title, meta, link, script, style)
    # holds page metadata rather than document content, so it's excluded
    # too -- this also covers <script>/<style> tags that live outside
    # <head> in malformed HTML.
    for tag in soup(["script", "style", "noscript", "template", "head"]):
        tag.decompose()

    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    # Let markdownify handle the heavy lifting with its default (broad) tag
    # support -- restricting `convert=` would silently drop data we want to
    # keep (e.g. tables, blockquotes), so we deliberately leave it open.
    markdown_text = md_convert(
        str(soup),
        heading_style="ATX",
        bullets="-",
    )

    # Collapse runs of more than two blank lines, which markdownify tends to
    # leave behind for deeply nested markup.
    collapsed_lines = []
    blank_run = 0
    for line in markdown_text.splitlines():
        line = line.rstrip()
        if line == "":
            blank_run += 1
            if blank_run > 2:
                continue
        else:
            blank_run = 0
        collapsed_lines.append(line)

    return "\n".join(collapsed_lines).strip()


# --------------------------------------------------------------------------
# Document loading
# --------------------------------------------------------------------------

def load_document(path: Path) -> tuple[str, str]:
    """Returns (normalized_text, detected_type)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    doc_type = detect_doc_type(path)

    if doc_type == "html":
        return html_to_markdown(raw), doc_type

    # Markdown and plain text both pass through unchanged.
    return raw, doc_type


def load_schema(path: Path) -> dict:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Schema file is not valid JSON: {exc}")

    if not isinstance(schema, dict):
        raise SystemExit("Schema file must contain a JSON object (a JSON Schema).")

    if schema.get("type") != "object":
        print(
            "Warning: top-level schema 'type' is not 'object'. Claude's "
            "structured outputs feature expects an object schema as the "
            "response root.",
            file=sys.stderr,
        )

    return schema


# --------------------------------------------------------------------------
# Claude extraction
# --------------------------------------------------------------------------

EXTRACTION_INSTRUCTIONS = (
    "You are a precise data-extraction engine. Read the document delimited "
    "by ---DOCUMENT START--- and ---DOCUMENT END--- below, then extract the "
    "fields described by the JSON schema you have been given.\n\n"
    "Rules:\n"
    "- Only use information present in the document. Never invent or "
    "guess values.\n"
    "- If an optional field's value cannot be found, omit it (or use null "
    "if the schema requires the key to be present).\n"
    "- If a required field's value cannot be found, use an empty value "
    "appropriate to its type (e.g. \"\", [], or 0) rather than guessing.\n"
    "- Preserve the original wording for extracted text fields rather than "
    "paraphrasing, unless the schema field description says otherwise.\n"
    "- Numbers, dates, and similar values should be extracted in the most "
    "natural form for their schema type."
)


def build_client():
    if anthropic is None:
        raise SystemExit(
            "The 'anthropic' package is not installed. Run: "
            "pip install anthropic"
        )
    # anthropic.Anthropic() automatically reads ANTHROPIC_API_KEY from the
    # environment, so no key handling is required here.
    return anthropic.Anthropic()


def extract_structured_data(
    client,
    document_text: str,
    schema: dict,
    model: str,
    max_tokens: int,
    extra_instructions: str | None = None,
) -> dict:
    instructions = EXTRACTION_INSTRUCTIONS
    if extra_instructions:
        instructions += "\n\nAdditional instructions:\n" + extra_instructions

    user_content = (
        f"{instructions}\n\n"
        f"---DOCUMENT START---\n{document_text}\n---DOCUMENT END---"
    )

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": user_content}],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": schema,
            }
        },
    )

    if response.stop_reason == "refusal":
        raise RuntimeError(
            "Claude declined to process this document for safety reasons."
        )
    if response.stop_reason == "max_tokens":
        raise RuntimeError(
            "Response was cut off after reaching the max_tokens limit. "
            "Rerun with a higher --max-tokens value."
        )

    raw_text = response.content[0].text
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Claude's response was not valid JSON despite structured "
            f"outputs being requested ({exc}). Raw response:\n{raw_text}"
        )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract structured JSON data from an HTML, Markdown, or plain "
            "text document using the Claude API's structured outputs "
            "feature."
        )
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to the source document (.html/.htm, .md, .txt, or any text file).",
    )
    parser.add_argument(
        "schema_file",
        type=Path,
        help="Path to a JSON Schema file describing the desired output structure.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Path to write the extracted JSON to. Defaults to stdout.",
    )
    parser.add_argument(
        "-m", "--model",
        default=DEFAULT_MODEL,
        help=f"Claude model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum tokens for the response (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--instructions",
        default=None,
        help="Extra natural-language extraction guidance appended to the prompt.",
    )
    parser.add_argument(
        "--save-markdown",
        type=Path,
        default=None,
        help=(
            "Optional path to also save the normalized Markdown/text that "
            "is sent to Claude (handy for inspecting the HTML->Markdown "
            "conversion)."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if not args.input_file.exists():
        print(f"Input file not found: {args.input_file}", file=sys.stderr)
        return 1
    if not args.schema_file.exists():
        print(f"Schema file not found: {args.schema_file}", file=sys.stderr)
        return 1

    document_text, doc_type = load_document(args.input_file)

    if not document_text.strip():
        print("Input document is empty after loading/conversion.", file=sys.stderr)
        return 1

    if len(document_text) > LARGE_DOCUMENT_CHAR_WARNING:
        print(
            f"Warning: document is {len(document_text):,} characters after "
            f"conversion. This may exceed the model's context window or "
            f"significantly raise token costs.",
            file=sys.stderr,
        )

    if args.save_markdown:
        args.save_markdown.write_text(document_text, encoding="utf-8")
        print(f"Saved normalized {doc_type} text to {args.save_markdown}", file=sys.stderr)

    schema = load_schema(args.schema_file)

    client = build_client()

    try:
        result = extract_structured_data(
            client,
            document_text,
            schema,
            model=args.model,
            max_tokens=args.max_tokens,
            extra_instructions=args.instructions,
        )
    except RuntimeError as exc:
        print(f"Extraction failed: {exc}", file=sys.stderr)
        return 1
    except anthropic.APIError as exc:  # type: ignore[union-attr]
        print(f"Claude API error: {exc}", file=sys.stderr)
        return 1

    output_json = json.dumps(result, indent=2, ensure_ascii=False)

    if args.output:
        args.output.write_text(output_json, encoding="utf-8")
        print(f"Wrote extracted data to {args.output}")
    else:
        print(output_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
