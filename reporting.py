"""Deterministic citation rendering and atomic Markdown/PDF export."""
import html
import os
from pathlib import Path
import re
import tempfile
import time

from models import Report


def prose(text: str) -> str:
    """Escape model/source text so it cannot inject links, HTML, or headings."""
    text = " ".join(text.split())
    if re.search(r"https?://|\[[^\]]+\]", text, re.I):
        raise ValueError("Prose contains an unauthorized URL or citation marker.")
    return re.sub(r"([\\`*_{}\[\]<>#|])", r"\\\1", text)


def render_report(report: Report, state: dict) -> str:
    checks = {c.claim_id: c for c in state["fact_check_results"]}
    claims = {c.id: c for c in state["analysis"].claims}
    sources = state["sources"]
    if checks.keys() != claims.keys():
        raise ValueError("Report requires complete fact checks.")
    used = set()

    def citations(ids):
        used.update(ids)
        return " ".join(f"[{sid}]" for sid in sorted(set(ids)))

    lines = [f"# {prose(report.title)}", "", f"Research topic: {prose(state['topic'])}", ""]
    for section in report.sections:
        lines.extend([f"## {prose(section.heading)}", ""])
        for paragraph in section.paragraphs:
            if set(paragraph.claim_ids) - claims.keys():
                raise ValueError("Writer referenced an unknown claim ID.")
            ids = {sid for cid in paragraph.claim_ids for sid in checks[cid].source_ids}
            uncertain = [cid for cid in paragraph.claim_ids if checks[cid].verdict != "supported"]
            qualifier = " **Evidence caveat: " + "; ".join(
                f"{prose(cid)} is {checks[cid].verdict}" for cid in uncertain) + ".**" if uncertain else ""
            lines.extend([f"{prose(paragraph.text)} {citations(ids)}{qualifier}", ""])
    lines.extend(["## Evidence audit", "",
                  "Confidence scores are model-assessed evidence strength, not calibrated probabilities.", ""])
    for cid, claim in claims.items():
        check = checks[cid]
        lines.extend([f"### {prose(cid)}: {check.verdict} ({check.confidence:.0%})", "",
                      prose(claim.text), "", f"{prose(check.rationale)} {citations(check.source_ids)}", ""])
    lines.extend(["## Limitations", ""])
    limitations = report.limitations + state["warnings"] + [
        "Automated verification can miss errors; review cited sources before relying on conclusions.",
        "Retrieval is bounded and may omit relevant sources; scraped text is truncated to the configured limit.",
    ]
    for item in dict.fromkeys(limitations):
        lines.append(f"- {prose(item)}")
    lines.extend(["", "## Sources", ""])
    for sid in sorted(used):
        source = sources[sid]
        # Percent-encode Markdown delimiter characters in validated URLs.
        url = source.url.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
        title = re.sub(r"[\[\]<>\\]", "", " ".join(source.title.split()))
        lines.append(f"- [{sid}] {title} — retrieved {source.retrieved_at}")
        lines.append(f"[{sid}]: <{url}>")
    return "\n".join(lines) + "\n"


def _replace_with_retry(source, destination):
    """Windows readers/scanners can briefly deny replacement of a closed file."""
    for attempt in range(5):
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 4:
                raise
            time.sleep(0.05 * (2 ** attempt))


def _atomic_write(path: Path, writer, overwrite: bool):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    temp = Path(name)
    try:
        writer(temp)
        if overwrite:
            _replace_with_retry(temp, path)
        elif os.name == "nt":
            # Windows rename fails if the destination exists; no hard-link privilege needed.
            os.rename(temp, path)
        else:
            # Hard-link creation is atomic and cannot silently replace an existing report.
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_markdown(content: str, path: Path, *, overwrite=False):
    _atomic_write(path, lambda temp: temp.write_text(content, encoding="utf-8"), overwrite)


def save_pdf(content: str, path: Path, *, overwrite=False):
    """Readable text-first PDF, with no HTML execution or remote asset fetching."""
    from reportlab import __file__ as reportlab_file
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    font = Path(reportlab_file).parent / "fonts" / "Vera.ttf"
    pdfmetrics.registerFont(TTFont("ReportVera", str(font)))
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "ReportVera"
        style.wordWrap = "CJK"

    def render(temp):
        story = []
        for line in content.splitlines():
            if not line:
                story.append(Spacer(1, 7))
                continue
            level = len(line) - len(line.lstrip("#"))
            style = styles[f"Heading{min(level, 3)}"] if level else styles["BodyText"]
            text = line.lstrip("# ") if level else line
            text = re.sub(r"\\([\\`*_{}\[\]<>#|])", r"\1", text).replace("**", "")
            story.append(Paragraph(html.escape(text), style))
        SimpleDocTemplate(str(temp), title="Research Report", leftMargin=48, rightMargin=48).build(story)

    _atomic_write(path, render, overwrite)
