#!/usr/bin/env python3
"""Where this project's large files live (Dropbox, outside git).

In code:   from tools.paths import data_dir, raw_results_dir
Terminal:  python tools/paths.py     # prints the folders, creating them if missing
"""
import pathlib, sys
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _root():
    cfg = ROOT / "local_paths.yaml"
    if not cfg.exists():
        sys.exit("local_paths.yaml is missing: copy local_paths.example.yaml and set data_root "
                 "to this project's Dropbox folder.")
    return pathlib.Path(yaml.safe_load(cfg.read_text())["data_root"]).expanduser()


def _sub(name):
    d = _root() / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_dir():
    """Inputs: raw experimental data, anything not produced by this repo."""
    return _sub("data")


def raw_results_dir():
    """Large outputs: trajectories, movies, intermediate arrays."""
    return _sub("results_raw")


if __name__ == "__main__":
    print(f"data:        {data_dir()}\nresults_raw: {raw_results_dir()}")
