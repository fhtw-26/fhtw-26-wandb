"""Protect the original download-and-sample workflow and legacy state_dict files."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import nbformat
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('wrapped', [False, True], ids=['original-state-dict', 'versioned-checkpoint'])
def test_loader_downloads_artifact_and_accepts_both_weight_formats(utilities, tmp_path, wrapped):
    notebook = nbformat.read(ROOT / '32-diffusion/03_diffusion_sampling_starter.ipynb', as_version=4)
    model_config = dict(n_feat=32 if wrapped else 64, n_cfeat=5, height=16,
                        timesteps=20, beta1=0.001, beta2=0.02)
    expected = utilities.ContextUnet(3, model_config['n_feat'], 5, 16).eval()
    payload = expected.state_dict()
    if wrapped:
        payload = {'format_version': 2, 'config': model_config, 'model_state': payload}
    torch.save(payload, tmp_path / 'context_model.pth')
    artifact = SimpleNamespace(download=Mock(return_value=str(tmp_path)), logged_by=Mock(return_value=None))
    api = SimpleNamespace(artifact=Mock(return_value=artifact))
    wandb = SimpleNamespace(Api=Mock(return_value=api), config=SimpleNamespace(update=Mock()))
    namespace = {'torch': torch, 'Path': Path, 'SimpleNamespace': SimpleNamespace,
                 'ContextUnet': utilities.ContextUnet, 'wandb': wandb}
    exec(notebook.cells[4].source, namespace)
    namespace['DEVICE'] = 'cpu'
    exec(notebook.cells[7].source, namespace)
    # Execute the same call as the student notebook, without any local ROOT or .env override.
    exec(notebook.cells[8].source, namespace)
    actual = namespace['nn_model']
    wandb.Api.assert_called_once_with()
    api.artifact.assert_called_once_with('fh-technikum-wien/sdc-diffusion-model/SDC-SpriteGen:latest', type='model')
    artifact.download.assert_called_once_with()
    artifact.logged_by.assert_called_once_with()
    assert not actual.training
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], value)
    with torch.inference_mode():
        output = actual(torch.zeros(1, 3, 16, 16), torch.ones(1, 1, 1, 1), c=torch.zeros(1, 5))
    assert output.shape == (1, 3, 16, 16)
    assert torch.isfinite(output).all()
    if wrapped:
        assert namespace['config'].timesteps == 20
    else:
        assert namespace['config'].timesteps == 500
        wandb.config.update.assert_not_called()


def test_artifact_errors_are_not_hidden_by_a_local_fallback():
    notebook = nbformat.read(ROOT / '32-diffusion/03_diffusion_sampling_starter.ipynb', as_version=4)
    api = SimpleNamespace(artifact=Mock(side_effect=RuntimeError('Artifact access denied')))
    namespace = {'wandb': SimpleNamespace(Api=lambda: api)}
    exec(notebook.cells[7].source, namespace)
    with pytest.raises(RuntimeError, match='Artifact access denied'):
        namespace['load_model']('fh-technikum-wien/sdc-diffusion-model/SDC-SpriteGen:latest')
