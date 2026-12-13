"""Regenerate the two embedded TikZ plots from the per-model CSV summaries.

Use python rapport/actualiser.py from the repository root, then compile the
standalone .latex file with pdfLaTeX. The interpretation stays under manual review.
"""

import csv
from math import log
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "reference"
START = "% BEGIN DATA"
END = "% END DATA"


def read(path):
    with (REF / path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_data():
    rows = read("scaling.csv")
    profiles = read("extension/profiles.csv")
    models = list(dict.fromkeys(r["model"] for r in rows))
    summary = {(r["model"], r["probe"]): r for r in rows}
    lines = [START, "% Values in percentage points. The profiles use relative depth."]

    def pct(row, key):
        return f"{100 * float(row[key]):.5f}"

    random = pct(summary[models[0], "random"], "mean")
    lines.append(r"\def\randomScore{" + random + "}")
    lines.append(r"\newcommand{\scaleData}{%")
    for probe, color, offset, shape in [
        ("all", "mainblue", -0.095, "circle"),
        ("selected", "rust", 0.095, "rectangle"),
    ]:
        pts = []
        errors = []
        for model in models:
            r = summary[model, probe]
            x = 1.2 + 11.6 * log(int(r["millions"]) / 8) / log(650 / 8) + offset
            y = pct(r, "mean")
            pts.append(f"({x:.4f},{y})")
            errors.append(
                r"\errorbar"
                + f"{{{color}}}{{{shape}}}{{{x:.4f}}}{{{y}}}"
                + "{"
                + pct(r, "lo")
                + "}{"
                + pct(r, "hi")
                + "}"
            )
        lines.append(r"\draw[" + color + ",line width=1.15pt] " + "--".join(pts) + ";")
        lines.extend(errors)
    for model in models:
        x = 1.2 + 11.6 * log(int(model[:-1]) / 8) / log(650 / 8)
        lines.append(r"\node[below=2pt] at " + f"({x:.4f},0) " + "{" + model[:-1] + "M};")
    lines.append("}")
    for letter, model in zip("ABCD", models, strict=True):
        original, extra = [
            [r for r in profiles if r["model"] == model and r["subset"] == s]
            for s in ("original", "extra")
        ]
        depth = len(original)
        assert [int(r["layer"]) for r in original] == list(range(1, depth + 1))
        assert len(extra) == depth
        selected = summary[model, "selected"]
        ix = int(selected["layer"])
        assert abs(float(selected["mean"]) - float(original[ix - 1]["mean"])) < 1e-8
        lines.append(r"\newcommand{\profile" + letter + "}{%")
        lines.append(
            r"\profileAxes{"
            + model[:-1]
            + "M}{"
            + str(depth)
            + "}{"
            + pct(summary[model, "all"], "mean")
            + "}"
        )

        def coords(seq, key="mean"):
            return [f"({int(r['layer']) / depth:.6f},{pct(r, key)})" for r in seq]

        band = coords(original, "hi") + coords(original, "lo")[::-1]
        lines.append(r"\fill[mainblue!17] " + "--".join(band) + "--cycle;")
        lines.append(
            r"\chanceLine"
            + r"\draw[mainblue,line width=1.05pt] "
            + "--".join(coords(original))
            + ";"
        )
        lines.append(
            r"\draw[rust,line width=0.85pt,dash pattern=on 2.6pt off 1.7pt] "
            + "--".join(coords(extra))
            + ";"
        )
        lines.append(
            r"\foreach \p in {"
            + ",".join(coords(original))
            + r"} \fill[mainblue] \p circle[radius=0.88pt];"
        )
        lines.append(
            r"\node[fill=mainblue,draw=white,inner sep=0pt,minimum size=4.8pt] at "
            + coords(original)[ix - 1]
            + " {};"
        )
        lines.append("}")
    return "\n".join(lines + [END])


if __name__ == "__main__":
    path = HERE / "rapport.latex"
    source = path.read_text(encoding="utf-8")
    a = source.index(START)
    b = source.index(END, a) + len(END)
    path.write_text(source[:a] + plot_data() + source[b:], encoding="utf-8")
