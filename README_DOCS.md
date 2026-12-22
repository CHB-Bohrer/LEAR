# Living design document: how it works

Copy everything in this folder into the root of a project repo (merge `CLAUDE.md` into
an existing one). `src/polymer/chain.py` is a placeholder so the example runs.

| Piece | What it does |
|---|---|
| `docs/sections/*.tex` | One file per code module. The paper is these files stitched by `docs/main.tex`. |
| `docmap.yaml` | Which code paths belong to which section and which validation checks. |
| `tools/docs_impacted.py` | Reads the git diff since the last documented commit and names only the stale sections and checks. |
| `validation/checks/*.py` | Each check makes a figure and writes its numbers as LaTeX macros. |
| `docs/sections/A_decisions.tex` | Append-only record of what was decided, why, and what was rejected. |
| `.github/workflows/docs.yml` | GitHub builds the PDF and re-runs cheap checks on every push. |
| `docs/sections/04_questions.tex` | Research variant: one entry per question with status, evidence, and next step. |
| `tools/next_steps.py` | Lists recorded next steps; `--auto` shows those Claude may just do. |
| `tutorials/*.yaml` + `tools/make_tutorial.py` | Narrated tutorial movies from a text scene file; cached per scene. |
| `CLAUDE.md` | The update procedure Claude follows in this repo. |

## Day to day
After a coding session, tell Claude: **"update the docs"**. It runs
`docs_impacted.py`, edits only the listed sections, re-runs only the listed checks,
logs any decision, and commits. Push, and GitHub publishes the new PDF under
Releases -> "Design document (latest)".

## Local build (optional)
`tools/build_docs.sh --checks` (needs Python with numpy/matplotlib/pyyaml, and LaTeX).

## GPU checks
Mark them `ci: false` in `docmap.yaml`, run them on the GPU machine with
`python validation/run.py <name>`, and commit `docs/generated/` and `docs/figures/`.

## Tutorial movies
`pip install kokoro-onnx soundfile` once, and have ffmpeg installed. The voice is Kokoro `af_heart`
(free, runs on this machine, the same voice as the other tutorials); the first run needs its two
model files (`--download-voice` fetches them, 350 MB; the places searched are listed at the top
of `tools/make_tutorial.py`). Then `python tools/make_tutorial.py tutorials/01_lear_quickstart.yaml`
writes `tutorials/out/01_lear_quickstart.mp4` plus captions. Without Kokoro it falls back to
edge-tts (Microsoft online voices, `pip install edge-tts`), and without any voice it still builds,
silently. Change the voice with `voice:` in the YAML (`am_michael`, `bf_emma`, ... for Kokoro).
GitHub also builds the movies on push: Releases -> "Tutorials (latest)".

## Fewer permission prompts
`CLAUDE.md` tells Claude to commit and push without asking. Claude Code's own permission
prompt is separate and only you can relax it: when it asks about a git command, pick the
"don't ask again" option for that command in this project.
