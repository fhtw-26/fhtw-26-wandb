"""Check both the student starter and its in-memory completed logging exercise."""

from pathlib import Path
import hashlib
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import nbformat
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def enable_logging_blocks(source):
    """Apply exactly the uncommenting requested in the lesson, in memory only."""
    lines = []
    in_exercise = False
    for line in source.splitlines():
        if 'UNCOMMENT HERE' in line:
            in_exercise = True
        elif not line.strip():
            in_exercise = False
        elif in_exercise and line.strip() != '# Log metrics':
            indent = len(line) - len(line.lstrip())
            assert line[indent:].startswith('# ')
            line = line[:indent] + line[indent + 2:]
        lines.append(line)
    return '\n'.join(lines)


@pytest.mark.parametrize('completed', [False, True], ids=['student-starter', 'uncommented-exercise'])
def test_classification_logging_is_a_real_student_exercise(completed):
    notebook = nbformat.read(ROOT / '31-intro/01_intro_starter.ipynb', as_version=4)
    cells = {cell.id: cell for cell in notebook.cells}
    source = cells['original-09'].source
    assert source.count('UNCOMMENT HERE') == 3
    if completed:
        source = enable_logging_blocks(source)

    tracked = SimpleNamespace(log=Mock(), finish=Mock())
    dataset = torch.utils.data.TensorDataset(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))
    batches = torch.utils.data.DataLoader(dataset, batch_size=2)
    namespace = {
        'torch': torch, 'nn': torch.nn, 'Adam': torch.optim.Adam, 'math': math,
        'get_dataloaders': lambda *a, **kw: (batches, batches),
        'get_model': lambda dropout: torch.nn.Linear(2, 2),
        'validate_model': lambda *a: (torch.tensor(0.5), 1.0),
        'tqdm': lambda x, **kw: x, 'DATA_DIR': None, 'DEVICE': 'cpu', 'wandb': tracked,
    }
    exec(source, namespace)
    config = SimpleNamespace(batch_size=2, slice_size=2, valid_pct=0.5, dropout=0.0, lr=0.01, epochs=1)
    namespace['train_model'](config)
    if completed:
        assert tracked.log.call_count == 2
        train_metrics, val_metrics = [call.args[0] for call in tracked.log.call_args_list]
        assert train_metrics['train/example_ct'] == 2
        assert train_metrics['train/train_loss'] >= 0
        assert val_metrics == {'val/val_loss': 0.5, 'val/val_accuracy': 1.0}
        tracked.finish.assert_called_once_with()
    else:
        tracked.log.assert_not_called()
        tracked.finish.assert_not_called()

    # Completing the test must not complete the checked-in student worksheet.
    assert nbformat.read(ROOT / '31-intro/01_intro_starter.ipynb', as_version=4).cells == notebook.cells


MANIFEST = json.loads((ROOT / 'tests/fixtures/original_notebooks.json').read_text())


@pytest.mark.parametrize('relative', MANIFEST['notebooks'])
def test_original_cell_order_content_and_exercises_are_preserved(relative):
    notebook = nbformat.read(ROOT / relative, as_version=4)
    originals = MANIFEST['notebooks'][relative]
    assert len(notebook.cells) == len(originals)
    for cell, before in zip(notebook.cells, originals, strict=True):
        assert cell.id == before['id']
        assert cell.cell_type == before['type']
        if not before['technical_reasons']:
            assert hashlib.sha256(cell.source.encode()).hexdigest() == before['original_sha256']
    if relative == '31-intro/01_intro_starter.ipynb':
        # The training exercise differs only by a reproducible initialization.
        source = notebook.cells[9].source.replace('    torch.manual_seed(42)\n\n', '')
        assert hashlib.sha256(source.encode()).hexdigest() == originals[9]['original_sha256']


def test_short_checks_do_not_change_the_student_training_defaults():
    from scripts.notebook_test_copy import prepare_notebook

    path = '32-diffusion/02_diffusion_training_starter.ipynb'
    notebook = nbformat.read(ROOT / path, as_version=4)
    modified, _ = prepare_notebook(notebook, path)
    assert 'n_epoch = 32' in notebook.cells[5].source
    assert 'timesteps = 500' in notebook.cells[5].source
    assert 'n_epoch = 1' in modified.cells[5].source
    assert 'timesteps = 20' in modified.cells[5].source
