"""Regenerate paper/main.tex from paper/main.md (pandoc + citation mapping).

Usage: python tools/md_to_tex.py   (requires pandoc on PATH)
The LaTeX preamble is kept from the existing main.tex; the title is taken
from the first line of main.md.
"""

import re
import subprocess
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"

KEYS = {
    "Kessler1978": "kessler1978collision",
    "Uriot2020": "uriot2020spacecraft",
    "Pinto2020": "pinto2020towards",
    "Acciarini2021": "acciarini2021kessler",
    "Kaufman2012": "kaufman2012leakage",
    "NadeauBengio2003": "nadeau2003inference",
    "BouckaertFrank2004": "bouckaert2004evaluating",
    "Holm1979": "holm1979simple",
    "Brier1950": "brier1950verification",
    "Platt1999": "platt1999probabilistic",
    "NiculescuMizil2005": "niculescu2005predicting",
    "Guo2017": "guo2017calibration",
    "Gal2016": "gal2016dropout",
    "Kendall2017": "kendall2017uncertainties",
    "Lakshminarayanan2017": "lakshminarayanan2017simple",
    "Saito2015": "saito2015precision",
}
UNICODE = [
    ("≥", "$\\geq$"), ("≤", "$\\leq$"), ("≠", "$\\neq$"), ("−", "$-$"), ("×", "$\\times$"),
    ("ρ", "$\\rho$"), ("Δ", "$\\Delta$"), ("≈", "$\\approx$"), ("∈", "$\\in$"),
]


def cites(text: str) -> str:
    def rep(match):
        parts = [p.strip() for p in match.group(1).split(";")]
        if all(p in KEYS for p in parts):
            return "CITEX" + ",".join(KEYS[p] for p in parts) + "XCITE"
        return match.group(0)

    return re.sub(r"\[([A-Za-z0-9; ]+)\]", rep, text)


def convert(text: str) -> str:
    out = subprocess.run(
        ["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none"],
        input=cites(text), capture_output=True, text=True, check=True,
    ).stdout
    out = re.sub(r"CITEX([a-z0-9,]+)XCITE", r"\\citep{\1}", out)
    out = out.replace("../figures/", "").replace("\\includegraphics{", "\\includegraphics[width=\\paperfigwidth]{")
    for a, b in UNICODE:
        out = out.replace(a, b)
    return out


def main() -> None:
    md = (PAPER / "main.md").read_text(encoding="utf-8")
    title = md.splitlines()[0].lstrip("# ").strip()
    body = md.split("\n## Abstract\n", 1)[1]
    abstract, rest = body.split("\n## 1. Introduction\n", 1)
    rest = "## 1. Introduction\n" + rest.split("\n## References\n")[0]
    rest = re.sub(r"^(#+) \d+(\.\d+)*\.? ", r"\1 ", rest, flags=re.M)
    rest = rest.replace("## Artifact Availability", "## Artifact Availability {.unnumbered}")

    body_tex = convert(rest)
    body_tex = body_tex.replace("\\subsubsection", "\\SUBSUB").replace("\\subsection", "\\section").replace("\\SUBSUB", "\\subsection")

    old = (PAPER / "main.tex").read_text(encoding="utf-8")
    pre = old[: old.index("\\begin{abstract}")]
    pre = re.sub(r"\\title\{.*?\}\n", lambda _: "\\title{" + convert(title).strip() + "}\n", pre, count=1, flags=re.S)
    doc = (
        pre + "\\begin{abstract}\n" + convert(abstract) + "\\end{abstract}\n\n" + body_tex
        + "\n\\bibliographystyle{plainnat}\n\\bibliography{references}\n\n\\end{document}\n"
    )
    leftover = set(re.findall(r"[^\x00-\x7f]", doc))
    if leftover:
        raise SystemExit(f"Unmapped non-ASCII characters: {leftover}")
    (PAPER / "main.tex").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    main()
