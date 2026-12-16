"""Convert the percent-format sources in notebooks_src/ into .ipynb files.

Usage: python tools/build_notebooks.py   (then execute with nbconvert)
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks_src"
DST = ROOT / "notebooks"
DST.mkdir(exist_ok=True)

for py in sorted(SRC.glob("*.py")):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbf.v4.new_markdown_cell(text))
        elif text:
            cells.append(nbf.v4.new_code_cell(text))

    for line in py.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %% [markdown]"):
            flush(); kind, buf = "md", []
        elif line.startswith("# %%"):
            flush(); kind, buf = "code", []
        else:
            buf.append(line)
    flush()
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = DST / (py.stem + ".ipynb")
    nbf.write(nb, out)
    print("wrote", out)
