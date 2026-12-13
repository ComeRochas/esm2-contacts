"""Regenerate the report figures from the CATH results and published trRosetta scores.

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

# Long-range P@L (%), 270,000 updates. Lin (2024), Table A.11, reproduced in
# Table 1 of the report. These are point estimates on the trRosetta test set.
TRROSETTA = {"8M": 16, "35M": 29, "150M": 42, "650M": 50}


def read(path):
    with (REF / path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_data():
    rows = read("scaling.csv")
    profiles = read("layers.csv")
    models = list(dict.fromkeys(r["model"] for r in rows))
    summary = {(r["model"], r["probe"]): r for r in rows}
    lines = [START, "% Values in percentage points. The profiles use relative depth."]

    def pct(row, key):
        return f"{100 * float(row[key]):.5f}"

    random = pct(summary[models[0], "random"], "mean")
    lines.append(r"\def\randomScore{" + random + "}")
    lines.append(r"\newcommand{\scaleData}{%")
    for model in models:
        x = 1.2 + 11.6 * log(int(summary[model, "all"]["millions"]) / 8) / log(650 / 8)
        # Dodge markers in log space so that the two CATH intervals stay distinct.
        for probe, color, shape, offset in [
            ("all", "mainblue", "circle", -0.31),
            ("best_val", "rust", "rectangle", 0.0),
        ]:
            row = summary[model, probe]
            lines.append(
                r"\errorbar"
                + f"{{{color}}}{{{shape}}}{{{x + offset:.4f}}}"
                + "".join("{" + pct(row, key) + "}" for key in ("mean", "lo", "hi"))
            )
        lines.append(r"\publishedpoint" + f"{{{x + 0.31:.4f}}}{{{TRROSETTA[model]}}}")
        lines.append(r"\node[below=2pt] at " + f"({x:.4f},0) " + "{" + model + "};")
    lines.append("}")
    for letter, model in zip("ABCD", models, strict=True):
        layers = [row for row in profiles if row["model"] == model]
        depth = int(layers[0]["depth"])
        assert [int(r["layer"]) for r in layers] == list(range(1, depth + 1))
        selected = summary[model, "best_val"]
        ix = int(selected["layer"])
        assert ix == int(max(layers, key=lambda row: float(row["val_mean"]))["layer"])
        assert abs(float(selected["mean"]) - float(layers[ix - 1]["mean"])) < 1e-8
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

        band = coords(layers, "hi") + coords(layers, "lo")[::-1]
        lines.append(r"\fill[mainblue!17] " + "--".join(band) + "--cycle;")
        lines.append(
            r"\chanceLine" + r"\draw[mainblue,line width=1.05pt] " + "--".join(coords(layers)) + ";"
        )
        lines.append(
            r"\foreach \p in {"
            + ",".join(coords(layers))
            + r"} \fill[mainblue] \p circle[radius=0.88pt];"
        )
        lines.append(
            r"\node[fill=mainblue,draw=white,inner sep=0pt,minimum size=4.8pt] at "
            + coords(layers)[ix - 1]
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
