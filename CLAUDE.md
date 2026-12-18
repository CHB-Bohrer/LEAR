# LEAR

**Goal:** a fast, documented, GPU-capable Python package for LEAR (localization error reduction for chromatin tracing), with per-localization uncertainty, a design document and a tutorial on the lab website.
Code: `src/lear/` (package), `validation/checks/` (ground-truth checks), `docs/` (design document), `legacy/` (original 2023 script, keep unchanged).
Example data ship in `src/lear/examples/` (0.8 MB). Larger data: `<Dropbox>/Projects/LEAR/` via `local_paths.yaml` and `tools/paths.py`.
Tests: `python -m pytest -q`. Checks: `python validation/run.py --ci` (about 4 min on CPU); `gpu_scaling` runs on the GPU machine.
Tutorial: the interactive tour lives in the website repo (CHB-Bohrer/CHB-Bohrer.github.io, `tutorials/lear/`); the movie script is `tutorials/01_lear_quickstart.yaml`.

## Paths
Paths come from `local_paths.yaml` (repo root, gitignored; template `local_paths.example.yaml`),
read only through `tools/paths.py`. Keys: `dropbox_root`, `project_dropbox`, `data_dir`,
`results_dir`, `documents_dir`, `code_copy_dir`, `lab_notebook_dir`; the folder keys default to
subfolders of `project_dropbox`. To relocate Dropbox folders, edit that file (usually only
`project_dropbox`) and run `python tools/paths.py --check`. Never hard-code a path outside the repo.

<!-- project-kit:core -->
# Working rules for this repo

## Start here: STATUS.md
Read `STATUS.md` first, every session, and nothing else until the task needs it. It says
where the project stands, what happened last session, and what is next. At the end of a
session (or when the owner says "wrap up"), rewrite it: keep it under 40 lines, replace
rather than append, and move anything historical to the changelog or decision log.
`python tools/next_steps.py` lists recorded next steps; `--auto` lists those you may just do.

## Decisions
Every project keeps a decision log (what was decided, why, what was rejected), append-only.
It lives in `docs/sections/A_decisions.tex` when the project has a design document,
otherwise in `DECISIONS.md`. If the reason for a choice is not evident, ask; never invent one.

## Parked thoughts
When the owner mentions an idea that is not for now ("park this", "note for later", "we
should maybe...", or any aside outside the current task), add it to `THOUGHTS.md` in their
words with a concrete **Revisit when** condition, and say in one line what condition you
recorded. Infer the condition; ask only if you cannot. Do not act on the thought.
Run `python tools/thoughts.py` (one line per entry) at the start of a session and at wrap-up.
When the current work meets an entry's condition, raise it in one or two sentences and let
the owner decide; then record the outcome as adopted or dropped. Never delete an entry.

## Data lives in Dropbox, not in git
Large files (raw data, trajectories, movies, arrays) go in this project's Dropbox folder,
which has `data/` (inputs) and `results_raw/` (large outputs). Its location is in
`local_paths.yaml` (per computer, not committed); code gets it from `tools/paths.py`,
never from a hard-coded path. The repo itself stays OUTSIDE Dropbox: syncing a `.git`
folder corrupts it, and GitHub is the repo's backup. Git holds code, documents, small
figures and the generated numbers only. At setup on a new computer, find the Dropbox
folder, create `<Dropbox>/Projects/<project name>/`, and write `local_paths.yaml`; ask
only if Dropbox cannot be found. Never delete or overwrite anything in `data/`.
The owner also wants a copy of the code in Dropbox: after each push, and after building a
PDF, movie or book, run `python tools/sync_to_dropbox.py` (skip silently if
`local_paths.yaml` is absent). It writes a clean code copy (`code_copy_dir`), built documents
(`documents_dir`) and `history.bundle` (in `project_dropbox`). That copy is one-way; never edit it or work from it.

## Git: commit and push without asking
The owner has asked that git updates just happen. After each completed unit of work
(tests/checks pass), `git add` the relevant files, commit with a clear message, and
`git push` to the current branch. Do not ask for confirmation and do not narrate it
beyond one line. This stays in force until the owner says otherwise.
Still never: force-push, rewrite history, delete branches, commit secrets or large
data files (>50 MB), or push when a validation check that previously passed now fails
(fix it or report it instead).

## Autonomy: do the obvious next thing
When the next step is clear, do it rather than asking. "Clear" means all of:
it follows directly from the current task or is listed by `python tools/next_steps.py --auto`;
it is reversible through git; it needs no GPU hours, money, or new dependencies beyond pip;
and it does not change the scientific direction or the meaning of a result.
Examples to just do: fix a failing check, add the validation a new function obviously
needs, map an UNMAPPED file, update a stale section or tutorial scene, clean up after a refactor.
Stop and ask (one short question) for anything tagged `\nextstep[ask]`, any choice between
scientific alternatives, long GPU runs, deleting data or results, or changing a tolerance
or expected value so that a check passes.
Cap: after finishing the task the owner asked for, do at most TWO self-started follow-ups
per session. Write every other obvious follow-up into STATUS.md under Next as `- [auto] ...`
so nothing is lost; they are picked up next session, or all at once when the owner says
"go ahead with the next steps".
Record what was done on your own initiative under "Last session" in STATUS.md with the
tag `(auto)`, and when a next step is completed, replace it with the result and the next one.

<!-- project-kit:paper -->
# Documentation rules

This repo keeps a design document at `docs/main.pdf` (source: `docs/`). It explains how
the code works, why it is built this way, and shows validation that each part works.

## Updating the docs after code changes (keep it cheap)

1. Run `python tools/docs_impacted.py`. It lists ONLY the stale sections and checks.
   Do not read sections or code that it does not list.
2. For each listed module: read the changed code (`git diff <documented_commit>..HEAD -- <files>`,
   not whole files) and the one section file. Edit that section in place; keep the
   section's existing structure. Do not rewrite untouched paragraphs.
3. Re-run only the listed checks: `python validation/run.py <check> ...`.
   Never type a result number into a .tex file; use the macros in `docs/generated/`.
   GPU checks (`ci: false` in docmap.yaml) run on the home PC; commit their outputs.
4. If the change embodied a design choice, append a `\decision{...}` to
   `docs/sections/A_decisions.tex` (what, why, what was rejected). Ask the user for the
   reason if it is not evident; do not invent one.
5. Add one line to `docs/sections/B_changelog.tex`.
6. If the report lists UNMAPPED files that matter, add them to `docmap.yaml`
   (new module = new section file + entry in `docs/main.tex`).
7. Build with `tools/build_docs.sh` only if LaTeX is installed; otherwise skip — the
   GitHub Action builds the PDF on push.
8. If the report lists tutorials to review, edit only the scenes whose narration or
   visual is now wrong (`tutorials/*.yaml`). Do not rebuild the movie in-session unless
   asked; GitHub builds it on push.
9. Run `python tools/docs_impacted.py --mark-done`, then commit and push (see Git above).

## Writing style for sections
Read like a short methods paper: what the component does, the model or algorithm
with equations, its inputs/outputs, then validation with a figure. Plain sentences,
define every symbol, use `\why{}` boxes for the reason behind non-obvious choices.

## Adding a validation check
Create `validation/checks/<name>.py` with `run(docs) -> dict` (see polymer_scaling.py),
register it under `checks:` in docmap.yaml, link it from a module, and reference its
macros (`\<CamelName><Key>`) in the section and the status table (`00_status.tex`).

## Tutorial movies
A tutorial is `tutorials/NN_<topic>.yaml`: a title, `covers: [module ids]`, and scenes with
`say` (narration, plain spoken sentences, 2-4 per scene, no symbols or file paths read
aloud) and one visual (`image`, `code: {file, lines}`, or `bullets`). Write one when a
module is new or when asked; aim for 5-10 scenes: what it is, how it works, how to run
it, how to read the output. `python tools/make_tutorial.py <file>` builds the mp4 locally
with cached scenes; the tutorials workflow builds on push. Writing the scene text is the
only step that should cost assistant usage.
