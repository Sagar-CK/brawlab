"""Export the compiled policy schematic for the README and report."""
from pathlib import Path
import shutil

import pymupdf

ROOT = Path(__file__).resolve().parent
with pymupdf.open(ROOT / "policy-overview.pdf") as document:
    page = document[0]
    page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(ROOT / "policy-overview.png")
    (ROOT / "policy-overview.svg").write_text(page.get_svg_image(text_as_path=True))
shutil.copyfile(ROOT / "policy-overview.pdf", ROOT.parent / "report/state-figures/policy-overview.pdf")
