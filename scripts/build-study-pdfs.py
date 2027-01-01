"""Build the three bilingual study notes from their checked-in Markdown and TikZ."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "output" / "pdf"
NOTES = (
    "full-fine-tuning",
    "lora",
    "shopping-rl",
    "post-training",
    "langchain-langgraph",
    "machine-learning",
)


def run(*args):
    result = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = result.stdout.decode("utf-8", errors="replace")
    if result.returncode or "Missing character:" in log:
        raise RuntimeError(f"{args[0]} failed\n{log[-3000:]}")
    return log


def compile_tex(tex, out, *, svg=False):
    # The TikZ SVG driver and the PDF backend require separate XeLaTeX passes.
    name = tex.stem + ("-svg" if svg else "")
    source = tex.relative_to(ROOT).as_posix()
    flags = []
    if svg:
        source = (r"\def\pgfsysdriver{pgfsys-dvisvgm.def}"
                  r"\PassOptionsToPackage{dvisvgm}{xcolor}\input{" + source + "}")
        flags.append("-no-pdf")
    run("xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
        "-output-directory=" + out.relative_to(ROOT).as_posix(), "-jobname=" + name, *flags, source)
    log = (out / (name + ".log")).read_text(encoding="utf-8", errors="replace")
    warnings = [s for s in log.splitlines() if "Overfull " in s or "Missing character:" in s]
    if warnings:
        print(name, *warnings, sep="\n")


def make_svg(tex, out):
    compile_tex(tex, out, svg=True)
    target = out / (tex.stem + ".svg")
    run("dvisvgm", "--no-fonts", "--exact-bbox", "--precision=1", "--optimize=all",
        "-o", target, out / (tex.stem + "-svg.xdv"))
    # dvisvgm's ink bounds sometimes omit half of the paper border. Use the
    # background rectangle itself as the viewport with the same inset on each edge.
    svg = target.read_text(encoding="utf-8")
    origin = re.search(r"transform='matrix\(1 0 0 -1 (-?[\d.]+) (-?[\d.]+)\)'", svg)
    plate = re.search(r"<g fill='#f7f5f0' stroke='#cfc7ba'[^>]*>\s*"
                      r"<path d='[^']*ZM([\d.]+) ([\d.]+)'/>", svg)
    if not origin or not plate:
        raise ValueError(f"Missing paper bounds in {tex}")
    x, y = map(float, origin.groups())
    w, h = map(float, plate.groups())
    box = f"{x-.8:.2f} {y-h-.8:.2f} {w+1.6:.2f} {h+1.6:.2f}"
    svg, n = re.subn(r"width='[\d.]+pt' height='[\d.]+pt' viewBox='[^']+'",
                     f"width='{w+1.6:.2f}pt' height='{h+1.6:.2f}pt' viewBox='{box}'", svg)
    if n != 1:
        raise ValueError(f"Unexpected SVG dimensions for {tex}")
    public = ROOT / "public/images/notes" / tex.relative_to(ROOT / "latex/figures").with_suffix(".svg")
    public.parent.mkdir(exist_ok=True, parents=True)
    public.write_text(svg, encoding="utf-8", newline="\n")


def figure(tex, rebuild_svg):
    out = BUILD / "figures" / tex.parent.relative_to(ROOT / "latex/figures")
    out.mkdir(exist_ok=True, parents=True)
    pdf = out / tex.with_suffix(".pdf").name
    # The bilingual study diagrams use one layout and a tiny language wrapper.
    drawing = tex.parent.parent / tex.name if tex.parent.name == "en" else tex
    deps = [tex]
    if drawing.exists() and "latex/study-diagrams.tex" in drawing.read_text(encoding="utf-8"):
        deps.extend([drawing, ROOT / "latex/study-diagrams.tex"])
    if not pdf.exists() or any(pdf.stat().st_mtime < f.stat().st_mtime for f in deps):
        compile_tex(tex, out)
    if rebuild_svg:
        make_svg(tex, out)


def article(note, lang):
    out = BUILD / lang
    out.mkdir(exist_ok=True, parents=True)
    tex = out / (note + ".tex")
    args = ("-V", "english=true", "-M", "author=Haoyu Liu") if lang == "en" else ("-M", "author=刘浩宇")
    run("pandoc", f"src/content/notes/{lang}/{note}.md", "-f", "markdown-implicit_figures",
        "--no-highlight", "--lua-filter=latex/study-figures.lua", "--template=latex/article.tex",
        *args, "-o", tex)
    for _ in range(2):
        compile_tex(tex, out)
    dest = ROOT / f"public/pdf/notes/{lang}/{note}.pdf"
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(tex.with_suffix(".pdf"), dest)
    print("Built", dest.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes", nargs="*", help=", ".join(NOTES))
    parser.add_argument("--svg", action="store_true", help="Also refresh web figures with dvisvgm")
    args = parser.parse_args()
    notes = args.notes or NOTES
    if not set(notes) <= set(NOTES):
        parser.error("Unknown study note")
    jobs = []
    for note in notes:
        folder = ROOT / "latex/figures" / note
        jobs.extend(sorted(folder.rglob("*.tex")))
        for webp in (ROOT / "public/images/notes" / note).glob("*.webp"):
            out = BUILD / "figures" / note
            out.mkdir(exist_ok=True, parents=True)
            with Image.open(webp) as img:
                img.save(out / webp.with_suffix(".png").name)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda tex: figure(tex, args.svg), jobs))
        list(pool.map(lambda job: article(*job), [(n, lang) for n in notes for lang in ("zh", "en")]))


if __name__ == "__main__":
    main()
