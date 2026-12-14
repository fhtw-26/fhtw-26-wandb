"""Reduce workloads in memory only; never modify the original student notebook."""

from copy import deepcopy


def prepare_notebook(notebook, relative, *, live=False):
    notebook = deepcopy(notebook)
    cells = {cell.id: cell for cell in notebook.cells}
    skipped = 0

    def replace(index, before, after):
        cell = cells[f'original-{index:02d}']
        assert before in cell.source, (relative, index, before)
        cell.source = cell.source.replace(before, after)

    if relative == '31-intro/01_intro_starter.ipynb':
        replace(7, 'epochs = 2', 'epochs = 1')
        replace(7, 'slice_size = 10_000', 'slice_size = 512')
    elif relative == '32-diffusion/02_diffusion_training_starter.ipynb':
        for before, after in [('num_samples = 30', 'num_samples = 5'),
                              ('timesteps = 500', 'timesteps = 20'),
                              ('n_feat = 64', 'n_feat = 32'),
                              ('batch_size = 100', 'batch_size = 64'),
                              ('n_epoch = 32', 'n_epoch = 1')]:
            replace(5, before, after)
        replace(9, 'CustomDataset.from_np(path=DATA_DIR)', 'CustomDataset.from_np(path=DATA_DIR).subset(256)')
    elif relative == '32-diffusion/03_diffusion_sampling_starter.ipynb':
        replace(4, 'num_samples = 30', 'num_samples = 5')
        replace(4, 'ddim_n = 25', 'ddim_n = 5')
        cells['original-13'].source += '\nctx_vector = ctx_vector[:config.num_samples]'
        # Substitute only the transport in this test copy. The student loader
        # still calls the Artifact API and never falls back to local weights.
        replace(7, 'api = wandb.Api()', '''api = SimpleNamespace(artifact=lambda name, type: SimpleNamespace(
        download=lambda: str(ROOT / '32-diffusion/data/weights'), logged_by=lambda: None))''')
    elif relative == '33-llm/05_train_llm_starter.ipynb':
        cells['original-09'].source += "\nds['train'] = ds['train'].select(range(16))\nds['test'] = ds['test'].select(range(8))"
        replace(11, '[900]', '[0]')
        replace(15, 'num_train_epochs=1,', 'num_train_epochs=1, max_steps=2, per_device_train_batch_size=2, per_device_eval_batch_size=2, save_strategy="no",')
        replace(18, 'max_new_tokens=50', 'max_new_tokens=16')
    elif relative == '44-using-weave/intro_notebook.ipynb':
        # Keep the original model and dataset definitions available in offline checks.
        if not live:
            cells['original-21'].source = cells['original-21'].source.split('\nresult =', 1)[0]
        replace(23, 'weave.publish(dataset)', "print('SKIP cloud dataset publication in offline check')")

    for cell in notebook.cells:
        tags = cell.metadata.get('tags', [])
        if 'requires-wandb' in tags or ('requires-openai' in tags and not live):
            cell.source = f"print('SKIP {cell.id}: requires a live service')"
            skipped += 1
    return notebook, skipped
