"""The example of docs/Documentation/python.md runs as written, on a copy of the invented study."""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_python_page_example_runs(tmp_path, monkeypatch):
    page = (ROOT / "docs" / "Documentation" / "python.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", page, re.S)
    assert len(blocks) == 1
    shutil.copytree(ROOT / "tests" / "data" / "ecosystem_study_2", tmp_path / "my_study")
    monkeypatch.chdir(tmp_path)
    exec(compile(blocks[0], "python.md", "exec"), {})
    assert all((tmp_path / f).is_file() for f in ("activity.png", "contributions.png", "knockouts.png"))
    assert (tmp_path / "my_study" / "results_kinopt" / "run_config.json").is_file()
