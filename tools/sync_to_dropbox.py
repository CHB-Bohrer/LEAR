#!/usr/bin/env python3
"""Copy the project into its Dropbox folder (one way: repo -> Dropbox).

  python tools/sync_to_dropbox.py

Writes, at the locations set in local_paths.yaml (see tools/paths.py):
  code_copy_dir      a clean copy of every committed file, as of the latest commit
  documents_dir      built outputs: design PDF, tutorial movies, book builds
  project_dropbox/history.bundle  the full git history (restore: git clone history.bundle)

The working repo stays outside Dropbox; this is a readable copy and a backup.
Edit the repo, not the copy: code/ is replaced on every sync.
"""
import io, pathlib, shutil, subprocess, sys, tarfile, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paths import load


def main():
    paths = load()
    dest, code, docs = paths["project_dropbox"], paths["code_copy_dir"], paths["documents_dir"]
    for p in (dest, code, docs):
        if p.resolve() == ROOT or ROOT in p.resolve().parents:
            sys.exit(f"{p} is inside the repo; point local_paths.yaml at the Dropbox folder.")
    # code_copy_dir is wiped and rewritten on every sync: never let it be, or contain, another location.
    for k, p in paths.items():
        if k != "code_copy_dir" and (p.resolve() == code.resolve() or code.resolve() in p.resolve().parents):
            sys.exit(f"code_copy_dir ({code}) would overwrite {k} ({p}); fix local_paths.yaml.")
    dest.mkdir(parents=True, exist_ok=True)
    code.parent.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    tmp = code.parent / (code.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(tmp, filter="data")
    shutil.rmtree(code, ignore_errors=True)
    # Dropbox briefly locks a freshly written folder while it indexes it, so a
    # rename can fail; retry, then fall back to copying file by file.
    for _ in range(5):
        try:
            tmp.rename(code)
            break
        except PermissionError:
            time.sleep(2)
    else:
        shutil.copytree(tmp, code, dirs_exist_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)

    docs.mkdir(parents=True, exist_ok=True)
    built = [ROOT / "docs" / "main.pdf", *(ROOT / "tutorials" / "out").glob("*.mp4"),
             *(ROOT / "tutorials" / "out").glob("*.srt"), *(ROOT / "book" / "out").glob("*.*")]
    n = 0
    for f in built:
        if f.exists():
            name = "design-document.pdf" if f.name == "main.pdf" else f.name
            shutil.copy2(f, docs / name); n += 1

    subprocess.run(["git", "bundle", "create", str(dest / "history.bundle"), "--all"],
                   cwd=ROOT, capture_output=True, check=True)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()
    print(f"Dropbox copy updated to {head}: code/, history.bundle, {n} built document(s) -> {dest}")


if __name__ == "__main__":
    main()
