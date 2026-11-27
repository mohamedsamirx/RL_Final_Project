"""Final report and presentation artifact checks."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "reports/final"


def test_final_files_exist_and_are_nonempty() -> None:
    for name in (
        "final_report.md",
        "final_report.pdf",
        "presentation.pptx",
        "presentation.pdf",
        "poster.pdf",
        "poster.html",
        "README.md",
    ):
        path = FINAL / name
        assert path.exists(), name
        assert path.stat().st_size > 50_000 if path.suffix in {".pdf", ".pptx"} else path.stat().st_size > 1_000
    for figure in (
        "fig1_economic.png",
        "fig2_allowance.png",
        "fig3_constant_challenge.png",
        "fig4_advantage.png",
        "fig5_representability.png",
    ):
        path = FINAL / "figures" / figure
        assert path.exists(), figure
        assert path.stat().st_size > 20_000


def test_report_contains_the_corrected_headline_claims() -> None:
    text = (FINAL / "final_report.md").read_text()
    assert "+147.218 AUD/event" in text
    assert "90.1%" in text
    assert "0.4392067575" in text
    assert "1,294" in text
    assert "−0.098" in text
    assert "49/63" in text
    assert "13/18" in text
    assert "5/18" in text
    assert "objective regret" in text
    assert "<3×10⁻⁸ AUD" in text
    assert "<10⁻⁸ AUD" not in text
    assert "/home/anovate/" not in text
    assert "18.1904761905" in text
    assert "24.7065155" in text
    assert "315.09" in text and "withdrawn" in text


def test_deck_has_all_slides_notes_and_key_claims() -> None:
    prs = Presentation(str(FINAL / "presentation.pptx"))
    assert len(prs.slides) == 15
    texts = []
    for slide in prs.slides:
        notes = slide.notes_slide.notes_text_frame.text
        assert len(notes) > 20
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
    joined = "\n".join(texts)
    for token in ("147.2", "15.80", "0.4392", "1,294", "−0.098", "13/18", "49/63", "24.7065"):
        assert token in joined, token


def test_poster_qr_points_to_public_site() -> None:
    url = (FINAL / "figures/poster_qr_url.txt").read_text().strip()
    assert url == "https://mohamedsamirx.github.io/rl-final-project-site/"
    assert "chatgpt.site" not in url


def test_deck_and_report_are_rendered() -> None:
    assert (FINAL / "presentation.pdf").stat().st_size > 200_000
    assert (FINAL / "final_report.pdf").stat().st_size > 200_000
    poster = (FINAL / "poster.pdf").read_bytes()
    assert poster.startswith(b"%PDF-")
    assert poster == (ROOT / "deliverables/poster/poster.pdf").read_bytes()
    assert poster == (ROOT / "website/downloads/solar-storage-poster.pdf").read_bytes()
    assert "Scan for the interactive lab" in (FINAL / "poster.html").read_text()
