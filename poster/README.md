# Adaptive TTGS — Conference Poster

A1 portrait poster (gemini beamerposter theme) for the RL final project
*"Reducing Effective Horizon with Adaptive Test-Time Graph Search in Offline Goal-Conditioned RL."*

## Files
```
poster.tex                     main document (A1, portrait, 2 columns)
beamerthemegemini.sty          gemini poster theme (from anishathalye/gemini)
beamercolorthemenott.sty       "nott" color theme, tuned to NYCU blue
poster.bib                     references (TTGS, HIQL, OGBench, Horizon Reduction)
images/figure1.tex             methodology flow (TikZ)
images/figure2.tex             success-rate bar chart (pgfplots)
tables/table1.tex              test-time efficiency table (random_size=2000 grid)
logos/                         <-- put NYCU_Logo_C.png here (see below)
```

## Compile — IMPORTANT: use LuaLaTeX (not pdflatex)
The gemini theme requires `fontspec`, so it only builds with **LuaLaTeX** or **XeLaTeX**.

Local (with a TeX Live install):
```bash
lualatex poster.tex
bibtex   poster
lualatex poster.tex
lualatex poster.tex
```

On **Overleaf**: upload this folder, then Menu → **Compiler: LuaLaTeX** → Recompile.

## Two TODOs before printing
1. **NYCU logo.** Drop `NYCU_Logo_C.png` into `logos/`, then uncomment the `\logoleft{...}`
   line near the top of `poster.tex`.
2. **Webpage URL** in the footer (`fani8j.github.io/TTGS`) — update once the GitHub Pages
   site is live, or point it wherever you deploy `TTGS/docs/`.

All numbers/figures come from the midterm report (`RL_Midterm Report_ToyTask.pdf`).
The poster is set to **A1** per the submission guidelines.
