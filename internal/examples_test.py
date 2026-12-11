import importlib
import json
import pathlib
import struct
import sys
from types import SimpleNamespace

import pytest
from utils import (
    EXAMPLES_ROOT,
    Example,
    ExampleType,
    get_examples,
    get_examples_json,
    render_example_md,
)

examples = [ex for ex in get_examples() if ex.type == ExampleType.MODULE]
examples = [ex for ex in examples if ex.metadata.get("pytest", True)]
example_ids = [ex.module for ex in examples]


@pytest.fixture(autouse=True)
def disable_auto_mount(monkeypatch):
    monkeypatch.setenv("MODAL_AUTOMOUNT", "0")
    yield


@pytest.fixture(autouse=False)
def add_root_to_syspath(monkeypatch):
    sys.path.append(str(EXAMPLES_ROOT))
    yield
    sys.path.pop()


@pytest.mark.parametrize("example", examples, ids=example_ids)
def test_filename(example):
    assert not example.repo_filename.startswith("/")
    assert pathlib.Path(example.repo_filename).exists()


@pytest.mark.parametrize("example", examples, ids=example_ids)
def test_import(example, add_root_to_syspath):
    importlib.import_module(example.module)


@pytest.mark.parametrize("example", examples, ids=example_ids)
def test_render(example):
    md = render_example_md(example)
    assert isinstance(md, str)
    assert len(md) > 0


def test_computer_use_windows_desktop_verifies_saved_result(
    monkeypatch, add_root_to_syspath
):
    demo = importlib.import_module("13_sandboxes.cua.computer_use_windows_desktop")
    files = {"/ModalDemo/note.txt": ""}
    sandbox = SimpleNamespace(filesystem=SimpleNamespace(read_text=files.__getitem__))
    endpoint = SimpleNamespace(get_url=lambda: "https://model.example")
    prompts = []
    replies = iter([{"action": "done"}, {"action": "press_key", "key": "ctrl+s"}])

    def ask_model(url, system, prompt, png):
        prompts.append(prompt)
        return next(replies)

    def act(sandbox, action, arguments):
        assert action == "press_key" and arguments["key"] == "ctrl+s"
        files["/ModalDemo/note.txt"] = "Hello from Notepad"

    monkeypatch.setattr(demo.modal.Sandbox, "from_id", lambda _: sandbox)
    monkeypatch.setattr(demo.modal.Server, "from_name", lambda *_: endpoint)
    monkeypatch.setattr(
        demo, "screenshot", lambda _: bytes(16) + struct.pack(">II", 1, 1)
    )
    monkeypatch.setattr(demo, "ask_model", ask_model)
    monkeypatch.setattr(demo, "act", act)
    monkeypatch.setattr(demo, "time", SimpleNamespace(sleep=lambda _: None))

    assert demo.run_agent.local("test-sandbox", task_index=0, max_steps=2)
    assert "The requested result did not verify" in prompts[1]


def test_json():
    data = get_examples_json()
    examples = json.loads(data)
    assert isinstance(examples, list)
    assert len(examples) > 0


def render_source(tmp_path, source: str) -> str:
    path = tmp_path / "pep723_fixture.py"
    path.write_text(source)
    return render_example_md(
        Example(
            type=ExampleType.MODULE,
            filename=str(path),
            repo_filename="pep723_fixture.py",
            stem="pep723_fixture",
            module="pep723_fixture",
        )
    )


def test_render_fences_pep723(tmp_path):
    md = render_source(
        tmp_path,
        """# ---
# cmd: ["uv", "run", "--script", "pep723_fixture.py"]
# ---
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "harbor==0.15.0",
# ]
# ///

# # Fixture title for docs
#
# Some prose.

x = 1
""",
    )
    fenced = '```python\n# /// script\n# requires-python = ">=3.12"\n# dependencies = [\n#   "harbor==0.15.0",\n# ]\n# ///\n```'
    assert fenced in md
    assert not md.lstrip().startswith("/// script")
    assert md.index("```python") < md.index("# Fixture title for docs")
    assert "Fixture title for docs" in md


def test_render_fences_arbitrary_pep723_type(tmp_path):
    md = render_source(
        tmp_path,
        '''# /// some-toml
# embedded-csharp = """
# ///
# /// text
# ///
# public class MyClass { }
# """
# ///

x = 1
''',
    )
    fenced = '```python\n# /// some-toml\n# embedded-csharp = """\n# ///\n# /// text\n# ///\n# public class MyClass { }\n# """\n# ///\n```'
    assert fenced in md


def test_render_ignores_unterminated_pep723(tmp_path):
    md = render_source(
        tmp_path,
        """# /// script
# requires-python = ">=3.12"

x = 1
""",
    )
    assert "```python\n# /// script" not in md
    assert md.lstrip().startswith("/// script")
