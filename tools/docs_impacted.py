#!/usr/bin/env python3
"""List the document modules and checks made stale by code changes.

Usage:
  python tools/docs_impacted.py            # changes since last documented commit
  python tools/docs_impacted.py --since REF
  python tools/docs_impacted.py --mark-done   # record HEAD as documented

Prints a short report (a few lines) so an assistant reads only what it must edit,
instead of re-reading the whole repo and the whole document.
"""
import argparse, fnmatch, json, pathlib, subprocess, sys
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT / "docs" / "doc_state.json"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def match(path, pattern):
    # '**' should also match zero directories (src/polymer/** matches src/polymer/x.py)
    return fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path, pattern.replace("/**", "/*"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since")
    ap.add_argument("--mark-done", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    head = git("rev-parse", "--short", "HEAD")

    if a.mark_done:
        state["documented_commit"] = head
        STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"Documentation marked current at {head}.")
        return

    since = a.since or state.get("documented_commit")
    if since:
        changed = git("diff", "--name-only", f"{since}..HEAD").splitlines()
        changed += git("diff", "--name-only").splitlines()  # uncommitted too
    else:
        changed = git("ls-files").splitlines()
        since = "(never documented: all files)"
    changed = sorted(set(changed))

    cfg = yaml.safe_load((ROOT / "docmap.yaml").read_text())
    hits, unmapped, script_checks = [], [], set()
    ignore = cfg.get("ignore", [])
    for f in changed:
        if f.startswith("docs/") or f == "docmap.yaml":
            continue
        own = [n for n, c in cfg["checks"].items() if c["script"] == f]
        if own:  # a check's own script changed: re-run it
            script_checks.update(own)
            continue
        if any(match(f, p) for p in ignore):
            continue
        mods = [m for m in cfg["modules"] if (ROOT / m["section"]).exists()  # add-on not installed
                and any(match(f, p) for p in m["code"])]
        if mods:
            for m in mods:
                hits.append((m, f))
        else:
            unmapped.append(f)

    by_mod = {}
    for m, f in hits:
        by_mod.setdefault(m["id"], {"section": m["section"], "checks": m["checks"], "files": []})["files"].append(f)
    checks = sorted({c for v in by_mod.values() for c in v["checks"]} | script_checks)

    stale_tuts = []
    for t in sorted((ROOT / "tutorials").glob("*.yaml")):
        covers = (yaml.safe_load(t.read_text()) or {}).get("covers", [])
        if set(covers) & set(by_mod):
            stale_tuts.append(f"tutorials/{t.name}")

    if a.json:
        print(json.dumps({"since": since, "head": head, "modules": by_mod,
                          "checks": checks, "tutorials": stale_tuts, "unmapped": unmapped}, indent=2))
        return

    print(f"Changes {since} -> {head}")
    if not by_mod and not unmapped and not checks:
        print("Nothing to update.")
    for mid, v in by_mod.items():
        print(f"  [{mid}] edit {v['section']}  (files: {', '.join(v['files'])})")
    if checks:
        print(f"  re-run checks: {' '.join(checks)}")
    if stale_tuts:
        print(f"  tutorials to review (edit only scenes that are now wrong): {' '.join(stale_tuts)}")
    if unmapped:
        print(f"  UNMAPPED (add to docmap.yaml or ignore): {', '.join(unmapped)}")


if __name__ == "__main__":
    sys.exit(main())
