#!/usr/bin/env python3
"""Create a PowerPoint copy of the rendered Beamer deck.

The slides are inserted as full-slide PNGs so the visual result matches the
TikZ/LaTeX source exactly.  The editable source remains the .tex file.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, default=Path("docs/beamer/huaicos_exposicion_tikz.pdf"))
    parser.add_argument("--output", type=Path, default=Path("docs/beamer/huaicos_exposicion_tikz.pptx"))
    args = parser.parse_args()

    pdf = args.pdf.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="huaicos-pptx-") as tmp:
        prefix = Path(tmp) / "slide"
        subprocess.run(
            ["pdftoppm", "-png", "-r", "150", str(pdf), str(prefix)],
            check=True,
        )
        images = sorted(Path(tmp).glob("slide-*.png"))
        if not images:
            raise RuntimeError("pdftoppm no generó imágenes para el PDF")

        presentation = Presentation()
        presentation.slide_width = Inches(13.333333)
        presentation.slide_height = Inches(7.5)
        blank = presentation.slide_layouts[6]
        for image in images:
            slide = presentation.slides.add_slide(blank)
            slide.shapes.add_picture(
                str(image), 0, 0, width=presentation.slide_width, height=presentation.slide_height
            )

        presentation.save(output)
    print(f"Creado {output} ({len(images)} diapositivas)")


if __name__ == "__main__":
    main()
