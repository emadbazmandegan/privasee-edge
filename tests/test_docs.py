import re
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def test_document_links_and_embedded_diagrams():
    for page in [
        ROOT / "README.md",
        ROOT / "benchmarks/vizwiz/POLICIES.md",
        *(ROOT / "docs").glob("*.md"),
    ]:
        for target in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            path = (page.parent / target.split("#")[0]).resolve()
            assert path.is_relative_to(ROOT) and path.exists(), f"Broken link in {page.name}: {target}"
    for diagram in ("privasee.svg", "architecture.svg"):
        svg = ElementTree.parse(ROOT / "docs/assets" / diagram).getroot()
        assert svg.findtext("{http://www.w3.org/2000/svg}title")
        assert svg.findtext("{http://www.w3.org/2000/svg}desc")
