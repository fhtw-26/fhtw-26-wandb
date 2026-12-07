import ast
import re
from pathlib import Path

import nbformat
import pytest
from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob('*/*.ipynb'))


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_clean_and_compiles(path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    transform = TransformerManager()
    for cell in notebook.cells:
        assert not re.search(r'sk-(?:proj-)?[A-Za-z0-9_-]{20,}', cell.source)
        assert not re.search(r'wandb\.login\(\s*key\s*=\s*["\'][A-Za-z0-9]{20,}', cell.source)
        if cell.cell_type == 'code':
            assert cell.outputs == []
            assert cell.execution_count is None
            compile(transform.transform_cell(cell.source), str(path), 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_utility_copies_do_not_drift():
    assert (ROOT / '31-intro/utilities.py').read_bytes() == (ROOT / '32-diffusion/utilities.py').read_bytes()


def test_supported_integrations_import():
    from agents import Runner
    from langchain.agents import create_agent
    from langchain_openai import ChatOpenAI
    from transformers import TrainingArguments
    from weave.integrations.openai_agents.openai_agents import WeaveTracingProcessor

    assert all([Runner, create_agent, ChatOpenAI, TrainingArguments, WeaveTracingProcessor])
