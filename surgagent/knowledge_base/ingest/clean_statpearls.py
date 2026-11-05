"""Clean StatPearls HTML into section records."""

from __future__ import annotations

import copy
import json
import re
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from surgagent.knowledge_base.ingest._paths import KB_PIPELINE_ROOT, resolve_pipeline_path

SOURCE_ID = "statpearls"
MIN_TEXT_LENGTH = 80

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def select_html_source(nbk_id: str, sources_dir: str = "sources") -> tuple[str, str]:
    """
    Choose which HTML file to parse for this article.
    Check sources/statpearls/{nbk_id}/article_record.json for printable_available field.
    If printable_available is True AND printable.html exists and size > 5000 bytes:
        return (path_to_printable.html, "printable")
    Else:
        return (path_to_raw.html, "raw")
    """

    article_dir = resolve_pipeline_path(f"{sources_dir}/{SOURCE_ID}/{nbk_id}")
    record_path = article_dir / "article_record.json"
    with record_path.open("r", encoding="utf-8") as handle:
        record = json.load(handle)

    printable_path = article_dir / "printable.html"
    raw_path = article_dir / "raw.html"
    if (
        record.get("printable_available") is True
        and printable_path.exists()
        and printable_path.stat().st_size > 5000
    ):
        return str(printable_path), "printable"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"StatPearls article {nbk_id}: neither a usable printable.html nor "
            f"raw.html exists under {article_dir}."
        )
    return str(raw_path), "raw"


def _section_fragment(h2_tag) -> BeautifulSoup:
    """Build a standalone soup fragment for one h2 section."""

    parent = h2_tag.parent
    direct_h2s = parent.find_all("h2", recursive=False) if parent is not None else []
    if (
        parent is not None
        and parent.name in {"div", "section"}
        and len(direct_h2s) == 1
        and direct_h2s[0] == h2_tag
    ):
        section_html = str(parent)
    else:
        nodes = [copy.deepcopy(h2_tag)]
        for sibling in h2_tag.next_siblings:
            if getattr(sibling, "name", None) == "h2":
                break
            nodes.append(copy.deepcopy(sibling))
        section_html = "".join(str(node) for node in nodes)
    return BeautifulSoup(section_html, "lxml")


def extract_sections(html_bytes: bytes) -> list[dict]:
    """
    Parse HTML with BeautifulSoup(html_bytes, "lxml").
    Find all top-level h2-level sections.
    Before extracting text from each section, remove these tags:
        <script>, <style>, <nav>, <div class="ref-list">, <div id="ref-list">,
        <div class="contrib-group">, <a class="bibr">, <figure>, <table>
    Return list of {"heading": str, "raw_text": str} dicts.
    """

    soup = BeautifulSoup(html_bytes, "lxml")
    sections: list[dict] = []

    for h2_tag in soup.find_all("h2"):
        heading = h2_tag.get_text(" ", strip=True)
        if not heading:
            continue

        section_soup = _section_fragment(h2_tag)
        for tag_name in ("script", "style", "nav", "figure", "table"):
            for tag in section_soup.find_all(tag_name):
                tag.decompose()
        for tag in section_soup.select("div.ref-list, div#ref-list, div.contrib-group, a.bibr"):
            tag.decompose()
        for tag in section_soup.find_all("h2"):
            tag.decompose()

        raw_text = section_soup.get_text("\n", strip=True)
        sections.append({"heading": heading, "raw_text": raw_text})

    return sections


def clean_text(raw_text: str) -> str:
    """
    Apply cleaning rules to raw_text. Strip these patterns:
    - Lines matching: r"^Figure\\s+\\d+" or r"^Fig\\."
    - Lines matching: r"^Table\\s+\\d+"
    - Lines matching: r"^\\[\\d+\\]" (reference list entries)
    - Lines containing: "Go to:" or "Jump to:" or "Skip to:" (nav artifacts)
    - Lines containing: "Copyright" or "©" or "All rights reserved"
    - Lines matching: r"doi\\s*:" or r"PMID\\s*:" or r"10\\.\\d{4}/"
    - Leading and trailing blank lines
    Return cleaned text. Return empty string if nothing remains.
    """

    cleaned_lines: list[str] = []
    for line in raw_text.splitlines():
        normalized = re.sub(r"\s+", " ", line).strip()
        if not normalized:
            continue
        if re.match(r"^Figure\s+\d+", normalized, flags=re.IGNORECASE):
            continue
        if re.match(r"^Fig\.", normalized, flags=re.IGNORECASE):
            continue
        if re.match(r"^Table\s+\d+", normalized, flags=re.IGNORECASE):
            continue
        if re.match(r"^\[\d+\]", normalized):
            continue
        if any(token in normalized for token in ("Go to:", "Jump to:", "Skip to:")):
            continue
        if any(token in normalized for token in ("Copyright", "©", "All rights reserved")):
            continue
        if re.search(r"doi\s*:", normalized, flags=re.IGNORECASE):
            continue
        if re.search(r"PMID\s*:", normalized, flags=re.IGNORECASE):
            continue
        if re.search(r"10\.\d{4}/", normalized):
            continue
        cleaned_lines.append(normalized)

    if not cleaned_lines:
        return ""
    return "\n".join(cleaned_lines).strip()


def process_article(nbk_id: str, sources_dir: str = "sources") -> list[dict]:
    """
    Full pipeline for one article:
    1. Call select_html_source() to get (html_path, source_type)
    2. Read HTML bytes from html_path
    3. extract_sections -> clean_text
    4. Filter: exclude only if clean text < 80 chars OR heading empty
    5. Return list of section dicts with keys:
         nbk_id, heading, clean_text, procedure (list),
         tier, license, source_id, html_source_type (value from select_html_source)
    Print per-article: "NBK448145 [printable]: 8 sections extracted (knowledge_type: pending LLM labeling)"
    """

    article_dir = resolve_pipeline_path(f"{sources_dir}/{SOURCE_ID}/{nbk_id}")
    with (article_dir / "article_record.json").open("r", encoding="utf-8") as handle:
        article_record = json.load(handle)

    html_path, source_type = select_html_source(nbk_id, sources_dir=sources_dir)
    html_bytes = Path(html_path).read_bytes()
    extracted_sections = extract_sections(html_bytes)

    cleaned_sections: list[dict] = []
    for section in extracted_sections:
        heading = section["heading"]
        cleaned = clean_text(section["raw_text"])
        if heading is None or str(heading).strip() == "":
            continue
        if len(cleaned) < MIN_TEXT_LENGTH:
            continue
        cleaned_section = {
            "nbk_id": nbk_id,
            "heading": heading,
            "clean_text": cleaned,
            "procedure": article_record["procedure"],
            "tier": article_record["tier"],
            "license": article_record["license"],
            "source_id": article_record["source_id"],
            "html_source_type": source_type,
        }
        cleaned_sections.append(cleaned_section)

    print(
        f"{nbk_id} [{source_type}]: {len(cleaned_sections)} sections extracted "
        "(knowledge_type: pending LLM labeling)"
    )
    return cleaned_sections


def run_cleaning(config_path: str = "config.yaml", sources_dir: str = "sources") -> dict[str, list[dict]]:
    """
    Process all 10 articles. Return {nbk_id: [section_dicts]}.
    After processing, print:
      "HTML source breakdown: 8 articles used printable.html, 2 used raw.html"
    """

    import yaml

    with (KB_PIPELINE_ROOT / config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    results: dict[str, list[dict]] = {}
    source_counts: dict[str, int] = {"printable": 0, "raw": 0}

    for article in config["sources"][SOURCE_ID]["articles"]:
        nbk_id = article["nbk_id"]
        record_path = resolve_pipeline_path(f"{sources_dir}/{SOURCE_ID}/{nbk_id}/article_record.json")
        if not record_path.exists():
            continue  # article was not fetched yet, skip silently
        _, source_type = select_html_source(nbk_id, sources_dir=sources_dir)
        source_counts[source_type] = source_counts.get(source_type, 0) + 1
        results[nbk_id] = process_article(nbk_id, sources_dir=sources_dir)

    print(
        "HTML source breakdown: "
        f"{source_counts['printable']} articles used printable.html, "
        f"{source_counts['raw']} used raw.html"
    )
    return results


if __name__ == "__main__":
    results = run_cleaning()
    total = sum(len(v) for v in results.values())
    print(f"Total sections extracted: {total}")
