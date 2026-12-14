"""Check both the student starter and its in-memory completed logging exercise."""

from pathlib import Path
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
        if '## UNCOMMENT HERE:' in line:
            in_exercise = True
        elif not line.strip():
            in_exercise = False
        elif in_exercise:
            indent = len(line) - len(line.lstrip())
            assert line[indent:].startswith('# ')
            line = line[:indent] + line[indent + 2:]
        lines.append(line)
    return '\n'.join(lines)


@pytest.mark.parametrize('completed', [False, True], ids=['student-starter', 'uncommented-exercise'])
def test_classification_logging_is_a_real_student_exercise(completed):
    notebook = nbformat.read(ROOT / '31-intro/01_intro_starter.ipynb', as_version=4)
    cells = {cell.id: cell for cell in notebook.cells}
    source = cells['training-exercise'].source
    assert source.count('## UNCOMMENT HERE:') == 3
    if completed:
        source = enable_logging_blocks(source)

    tracked = SimpleNamespace(log=Mock(), finish=Mock())
    batches = [(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))]
    namespace = {
        'torch': torch, 'nn': torch.nn, 'Adam': torch.optim.Adam,
        'get_dataloaders': lambda *a, **kw: (batches, batches),
        'get_model': lambda dropout: torch.nn.Linear(2, 2),
        'validate_model': lambda *a: (torch.tensor(0.5), 1.0),
        'tqdm': lambda x: x, 'DATA_DIR': None, 'DEVICE': 'cpu', 'wandb': tracked,
    }
    exec(source, namespace)
    config = SimpleNamespace(batch_size=2, slice_size=2, valid_pct=0.5, dropout=0.0, lr=0.01, epochs=1)
    assert isinstance(namespace['train_model'](config), torch.nn.Module)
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
