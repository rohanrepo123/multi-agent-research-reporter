import pytest

from main import main
from reporting import prose, save_markdown, save_pdf, source_metadata


def test_exports_and_no_overwrite(tmp_path):
    md, pdf = tmp_path / "report.md", tmp_path / "report.pdf"
    text = "# Research report\n\nA finding — with evidence.\n\n## Sources\n\n[S1]: <https://example.org>\n"
    save_markdown(text, md)
    save_pdf(text, pdf)
    assert md.read_text(encoding="utf-8") == text
    assert pdf.read_bytes().startswith(b"%PDF-")
    with pytest.raises(FileExistsError):
        save_markdown("replacement", md)
    assert md.read_text(encoding="utf-8") == text
    save_markdown("replacement", md, overwrite=True)
    assert md.read_text() == "replacement"


@pytest.mark.parametrize("text", ["Invented [S999]", "https://invented.test", "[Click](malicious)"])
def test_citation_injection_rejected(text):
    with pytest.raises(ValueError):
        prose(text)


def test_html_is_escaped():
    assert "<script>" not in prose("<script>alert(1)</script>")


def test_source_metadata_is_plain_text_without_embedded_urls():
    result = source_metadata("_Publisher_ [link](https://example.org)")
    assert "Publisher" in result
    assert "https://" not in result
    assert "[link]" not in result


def test_cli_rejects_duplicate_destinations(tmp_path):
    path = str(tmp_path / "report.md")
    assert main(["test", "-o", path, "--pdf", path]) == 2


def test_cli_rejects_existing_output_before_api_call(tmp_path):
    path = tmp_path / "report.md"
    path.write_text("keep")
    assert main(["test", "-o", str(path)]) == 2
    assert path.read_text() == "keep"
