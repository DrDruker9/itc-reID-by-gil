# Gils Learning — CLIP-SENet Theory (LaTeX)

This folder contains a **LaTeX document** with the full theoretical treatment of CLIP-SENet: task definition, architecture, all equations with deep explanations, figures, intuition boxes, examples, algorithms, and training/evaluation settings.

## File

- **`clip_senet_theory.tex`** — Main document (theory, math, algorithms, settings, figures, examples).

---

## Steps to make the LaTeX a PDF

### 1. Install a LaTeX distribution (if needed)

- **macOS:** [MacTeX](https://www.tug.org/mactex/) or `brew install --cask mactex-no-gui`
- **Windows:** [MiKTeX](https://miktex.org/) or [TeX Live](https://www.tug.org/texlive/)
- **Linux:** e.g. `sudo apt install texlive-full` (Ubuntu/Debian)

Check that `pdflatex` is available:

```bash
pdflatex --version
```

### 2. Go to this folder

```bash
cd "/Users/gildruker/itc mtmc paper implimetation/gils learning"
```

(Or `cd` to the `gils learning` folder from your project root.)

### 3. Compile the document

Run **twice** (so table of contents and cross-references are correct):

```bash
pdflatex clip_senet_theory.tex
pdflatex clip_senet_theory.tex
```

### 4. Open the PDF

The PDF is created in the same folder:

- **`clip_senet_theory.pdf`**

Open it with any PDF viewer (e.g. double-click in Finder, or `open clip_senet_theory.pdf` on macOS).

---

**Quick summary:** Install LaTeX → `cd` to `gils learning` → run `pdflatex clip_senet_theory.tex` twice → open `clip_senet_theory.pdf`.

You need a standard LaTeX distribution with packages: `amsmath`, `amssymb`, `algorithm`, `algpseudocode`, `hyperref`, `geometry`, `booktabs`, `tcolorbox`, `tikz`. Alternatively, use your editor’s LaTeX build (e.g. LaTeX Workshop in VS Code, or `latexmk -pdf clip_senet_theory.tex`).

---

### Option B: Compile without installing LaTeX (online)

Use the [LaTeX.Online](https://latexonline.cc) service from the command line:

```bash
curl -sL "https://raw.githubusercontent.com/aslushnikov/latex-online/master/util/latexonline" -o /tmp/laton && chmod +x /tmp/laton
cd "/Users/gildruker/itc mtmc paper implimetation/gils learning"
/tmp/laton -d "https://latexonline.cc" -o clip_senet_theory.pdf clip_senet_theory.tex
```

This compiles your `.tex` in the cloud and saves `clip_senet_theory.pdf` in the same folder. No local LaTeX installation required.
