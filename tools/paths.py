#!/usr/bin/env python3
"""Every location outside this repo comes from local_paths.yaml, through this file.

local_paths.yaml sits in the repo root, is per computer and is not committed
(template: local_paths.example.yaml). No other file in the repo may hard-code a
path outside the repo; ask this module instead.

In code:
    from tools.paths import data_dir, results_dir, documents_dir, get
    data_dir()                 # <project_dropbox>/data, created if missing
    get("lab_notebook_dir")    # any key, as a Path (never created)

Terminal:
    python tools/paths.py            # print every configured location
    python tools/paths.py --check    # same, plus whether each exists; exit 1 if a
                                     # required one is missing

Values may refer to other keys with {key}, e.g. data_dir: "{project_dropbox}/data",
so relocating the project's Dropbox folder means changing project_dropbox only.
"""
import argparse, pathlib, re, sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "local_paths.yaml"

# Keys every computer must define, in the order they are printed.
KEYS = ["dropbox_root", "project_dropbox", "data_dir", "results_dir", "documents_dir",
        "code_copy_dir", "lab_notebook_dir"]
# Used when a key is left out of local_paths.yaml (dropbox_root, project_dropbox and
# lab_notebook_dir have no default: they must be set there).
DEFAULTS = {
    "data_dir": "{project_dropbox}/data",
    "results_dir": "{project_dropbox}/results_raw",
    "documents_dir": "{project_dropbox}/documents",
    "code_copy_dir": "{project_dropbox}/code",
}
# Must exist for --check to pass, unless local_paths.yaml sets its own `required:` list.
DEFAULT_REQUIRED = ["dropbox_root", "lab_notebook_dir"]


def _read(config=None):
    cfg = pathlib.Path(config) if config else CONFIG
    if not cfg.exists():
        sys.exit(f"{cfg.name} is missing: copy local_paths.example.yaml to {cfg} and edit it.")
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    if "data_root" in raw and "project_dropbox" not in raw:   # older one-key layout
        raw["project_dropbox"] = raw.pop("data_root")
    return raw


def load(config=None):
    """All configured locations: {key: Path}, with {key} references expanded."""
    raw = _read(config)
    vals = {**DEFAULTS, **{k: v for k, v in raw.items() if k != "required"}}
    unset = [k for k in ("dropbox_root", "project_dropbox", "lab_notebook_dir") if k not in vals]
    if unset:
        sys.exit(f"local_paths.yaml must set: {', '.join(unset)} (see local_paths.example.yaml)")

    def expand(key, seen=()):
        if key in seen:
            sys.exit(f"local_paths.yaml: circular reference through {key}")
        if key not in vals:
            sys.exit(f"local_paths.yaml: unknown key {{{key}}}")
        return re.sub(r"\{(\w+)\}", lambda m: expand(m.group(1), seen + (key,)), str(vals[key]))

    return {k: pathlib.Path(expand(k)).expanduser() for k in vals}


def required(config=None):
    return list(_read(config).get("required", DEFAULT_REQUIRED))


def get(key, config=None):
    """One location as a Path. Never creates it."""
    paths = load(config)
    if key not in paths:
        sys.exit(f"local_paths.yaml has no key {key!r}; known: {', '.join(paths)}")
    return paths[key]


def _made(key):
    d = get(key)
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_dir():
    """Inputs: raw experimental data, anything not produced by this repo (created if missing)."""
    return _made("data_dir")


def results_dir():
    """Large outputs: run outputs, scans, caches, intermediate arrays (created if missing)."""
    return _made("results_dir")


raw_results_dir = results_dir   # older name


def documents_dir():
    """Built documents: design PDF, tutorial movies, notes (created if missing)."""
    return _made("documents_dir")


def check(config=None, out=sys.stdout):
    """Print each location and whether it exists. Returns the number of missing required ones."""
    paths, req = load(config), required(config)
    keys = KEYS + [k for k in paths if k not in KEYS]
    width = max(map(len, keys))
    missing = 0
    for k in keys:
        p = paths[k]
        ok = p.exists()
        tag = "required" if k in req else "optional"
        state = "ok" if ok else ("MISSING" if k in req else "not there yet")
        missing += (not ok) and k in req
        print(f"{k:<{width}}  {state:<13}  ({tag})  {p}", file=out)
    print(f"\n{'All required locations exist.' if not missing else f'{missing} required location(s) missing.'}",
          file=out)
    return missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="say whether each location exists; exit 1 if a required one is missing")
    ap.add_argument("--config", help="another local_paths.yaml (default: the one in the repo root)")
    a = ap.parse_args(argv)
    if a.check:
        return 1 if check(a.config) else 0
    for k, p in load(a.config).items():
        print(f"{k:<17} {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
