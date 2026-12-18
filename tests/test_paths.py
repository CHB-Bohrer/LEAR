"""tools/paths.py: local_paths.yaml loading, {key} references, and --check."""
import io, pathlib, shutil, sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import paths  # noqa: E402


def _cfg(tmp_path, body):
    f = tmp_path / "local_paths.yaml"
    f.write_text(body, encoding="utf-8")
    return f


def test_subfolders_follow_project_dropbox(tmp_path):
    f = _cfg(tmp_path, f'dropbox_root: "{tmp_path.as_posix()}/DB"\n'
                       'project_dropbox: "{dropbox_root}/Projects/LEAR"\n'
                       'lab_notebook_dir: "{dropbox_root}/notebook/lear"\n')
    p = paths.load(f)
    assert p["data_dir"] == tmp_path / "DB" / "Projects" / "LEAR" / "data"
    assert p["results_dir"].name == "results_raw" and p["documents_dir"].name == "documents"
    # moving the project = one line
    f.write_text(f.read_text().replace("Projects/LEAR", "Moved/LEAR"))
    assert paths.load(f)["data_dir"] == tmp_path / "DB" / "Moved" / "LEAR" / "data"


def test_old_data_root_key_still_works(tmp_path):
    f = _cfg(tmp_path, f'dropbox_root: "{tmp_path.as_posix()}"\ndata_root: "{tmp_path.as_posix()}/P"\n'
                       f'lab_notebook_dir: "{tmp_path.as_posix()}"\n')
    assert paths.load(f)["results_dir"] == tmp_path / "P" / "results_raw"


def test_check_exit_status(tmp_path):
    (tmp_path / "nb").mkdir()
    f = _cfg(tmp_path, f'dropbox_root: "{tmp_path.as_posix()}"\nproject_dropbox: "{{dropbox_root}}/P"\n'
                       'lab_notebook_dir: "{dropbox_root}/nb"\n')
    out = io.StringIO()
    assert paths.check(f, out) == 0                 # project folders optional by default
    assert "not there yet" in out.getvalue()
    shutil.rmtree(tmp_path / "nb")
    assert paths.main(["--check", "--config", str(f)]) == 1


def test_missing_key_and_cycle_are_errors(tmp_path):
    with pytest.raises(SystemExit):
        paths.load(_cfg(tmp_path, 'dropbox_root: "x"\n'))
    with pytest.raises(SystemExit):
        paths.load(_cfg(tmp_path, 'dropbox_root: "{project_dropbox}"\nproject_dropbox: "{dropbox_root}"\n'
                                  'lab_notebook_dir: "x"\n'))


def test_example_config_parses():
    p = paths.load(ROOT / "local_paths.example.yaml")
    assert set(paths.KEYS) <= set(p)
