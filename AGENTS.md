# Original teaching notebooks

The user requires the original task state from fhtw-dsc-inf/wandb-lab-6 at commit 602b489, with necessary technical fixes only.

- Preserve the original cell count, order, Markdown, examples, tasks, commented scaffolds, and default parameter values. Do not add exercises, paraphrase explanations, combine cells, modernize a working teaching API, or simplify the default workloads.
- Keep the existing UNCOMMENT HERE blocks, learning-rate task, run-name placeholder, and both hyperparameter skeletons exactly as originally written. Never save completed answers in student notebooks.
- Keep proven technical fixes: working paths/dependencies, current authentication, valid noise schedules/checkpoints, correct loss masking, and supported API arguments. Document each necessary source change in tests/fixtures/original_notebooks.json and NOTEBOOK_RESTORATION.md.
- Preserve the requested shared course credentials/team and browser login instructions. Do not reintroduce embedded API keys or obsolete anonymous login settings.
- Use temporary in-memory copies for reduced test workloads and completed exercises. The test runner must not change the originals to make a smoke check pass.
- Preserve original cell IDs as original-NN for stable testing. Keep outputs and execution counts empty.
- No CI workflows unless explicitly requested. Run appropriate local tests and notebook checks before pushing.
