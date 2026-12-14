# W&B Lab 6: experiments, artifacts, and LLM evaluation

Track model training with **Weights & Biases**, save and reuse model artifacts, and inspect LLM calls, tools, and evaluations with **Weave**. All teaching notebooks are in English.

## Start here

The supported environment is **Python 3.11**. `uv.lock` pins the complete dependency graph, including compatible OpenAI Agents, LangChain, Transformers, W&B, and Weave versions.

In **GitHub Codespaces**, creating the dev container automatically runs `bash setup.sh`. Wait for setup to finish, then choose **W&B Lab 6 (Python 3.11)** as the notebook kernel.

On **Linux or macOS**, with Python and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```bash
bash setup.sh
uv run jupyter lab
```

On **Windows PowerShell**:

```powershell
uv sync --frozen
uv run python -m ipykernel install --user --name wandb-lab-6 --display-name "W&B Lab 6 (Python 3.11)"
uv run jupyter lab
```

`uv` can install the required Python version automatically. The lock selects CPU PyTorch wheels on Linux and Windows, keeping Codespaces practical. macOS uses the standard PyTorch wheels. The exercises default to CPU-compatible smoke settings; a CUDA installation is an optional, separate environment change, not required for this lab.

## Course configuration

The repository includes a shared course `.env`. The notebooks load it automatically, including in Codespaces created by students with read access to this repository. No Codespaces-secret permissions or separate credential setup are required to load these values. Template copies also include the file.

All notebooks use the shared course W&B account and the [fh-technikum-wien team](https://forge.coreweave.com/wandb/fh-technikum-wien) by default. Students do not need to enter a personal API key. Experiment runs, sweeps, artifacts, and Weave traces use this team; the existing project names are preserved. Browser access to the dashboard still depends on the project visibility and your signed-in account. You can also use your own W&B account. **A free account supports the online dashboard, experiment tracking, and Weave tracing/evaluation within its plan limits**; a paid subscription is not required for these exercises. See the [official plan comparison](https://www.coreweave.com/forge-pricing).

For personal credentials, set `WANDB_API_KEY` and `WANDB_ENTITY` in your environment to an account and namespace you can access; environment variables take precedence over the shared `.env`. Existing Codespaces secrets or exported variables can therefore override the course configuration. Restart the notebook kernel after changing configuration. `.env.example` is a reference, so do not copy it over the supplied `.env` during normal course setup.

| Setting | Default | Meaning |
| --- | --- | --- |
| `WANDB_MODE` | `online` | Upload runs to the dashboard and enable Weave tracing. Set `offline` to save runs locally. |
| `WANDB_API_KEY` | course `.env` | Shared course W&B credential; override in the environment to use your own. |
| `WANDB_ENTITY` | `fh-technikum-wien` | Course team for experiment tracking, sweeps, and Weave. Override to use another namespace you can access. |
| `OPENAI_API_KEY` | course `.env` | Shared course OpenAI credential. Live LLM cells use it unless overridden or explicitly disabled. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model available to your OpenAI project; examples use its tool-calling and sampling options. |
| `LAB_PROFILE` | `smoke` | Small datasets and short CPU runs. Set `full` for the larger training exercises. |
| `WANDB_MODEL_ARTIFACT` | empty | Optional accessible model artifact, e.g. `your-entity/sdc-sprite-diffusion/sprite-diffusion-v2:latest`. |

**W&B offline mode does not disable OpenAI calls.** If `OPENAI_API_KEY` is set, the LLM examples make real requests and may incur charges. Weave cloud traces are disabled in offline mode; this is not a local Weave trace store. In online mode, the Agents example routes its traces to Weave and replaces the default OpenAI trace exporter.

**Free/paid and online/offline are separate choices.** An existing web dashboard can still be opened while a training process runs offline, but that process does not upload its new metrics live. Upload those local runs later with `uv run wandb sync <run-directory>` to see their data in the dashboard. See the [offline-mode documentation](https://github.com/wandb/docs/blob/main/models/ref/cli/wandb-offline.mdx).

Online tracking needs access to the chosen entity and projects. Prompts, outputs, and tool inputs may appear in those traces; use the provided fictional examples. Sweeps and remote artifact downloads require online mode.

## Notebook order

These are **student notebooks**. Follow the explanations and cells in order. Worked examples are followed by tasks where you uncomment logging code, fill in settings, modify a prompt or tool, or compare experiments. `UNCOMMENT HERE` and `TODO` markers are intentional: complete them and rerun the edited definition cells before continuing. In the sprite-classification notebook, metric charts remain empty until you enable the logging blocks, and you must also enable the explicit run finish.

The original progression is preserved: configuration → run → metrics → comparisons; diffusion training → checkpoint/artifact → DDPM/DDIM → tables; simple LLM generations → traced creative chain → agents with tools; and Weave functions → nested calls/errors → objects/models/datasets → retrieval → evaluation. The smaller default workloads keep these steps practical on a CPU.

| Notebook | What to observe |
| --- | --- |
| [Basic example](1-basic_example/basic-example.ipynb) | Log simulated loss and accuracy with a run configuration. |
| [Sprite classification](31-intro/01_intro_starter.ipynb) | Uncomment training/validation logging and run finishing; change the learning rate, complete two configuration exercises, and compare runs. |
| [Diffusion training](32-diffusion/02_diffusion_training_starter.ipynb) | Train a small conditional U-Net, log generated images, and save a versioned checkpoint. |
| [Diffusion sampling](32-diffusion/03_diffusion_sampling_starter.ipynb) | Load the checkpoint, compare DDPM/DDIM in a table, and experiment with class mixing. **Run training first.** |
| [OpenAI Agents](33-llm/03-openai-agents-wandb.ipynb) | Collect generations in Tables, trace the explicit world-selection chain, then inspect an agent with tools. Modify its prompts and validation rule. |
| [LLM evaluation and LangChain](33-llm/04-llm-eval-tracking.ipynb) | Compare simple generations, a traced creative chain, and a LangChain tool agent. Change settings and inspect the differences. |
| [Small LLM fine-tuning](33-llm/05_train_llm_starter.ipynb) | Fine-tune TinyStories-33M with correctly masked padding labels. Downloads a public Hugging Face model and dataset; no OpenAI key needed. |
| [Weave introduction](44-using-weave/intro_notebook.ipynb) | Trace functions and LLM calls, inspect errors, version/retrieve objects and models, evaluate on a dataset, and try JSON extraction and an emoji bot. Complete the decorator/scorer exercises. |
| [Sweep](44-using-weave/sweep-agent.ipynb) | Define the objective and search space, register the sweep, run ten trials, then modify the search. |

Each notebook is intended for its own kernel. The bundled sprite arrays contain 89,400 examples; smoke runs use only a small subset. Smoke training proves the pipeline works, **not** that the generated images or text are high quality.

The sampling notebook uses `32-diffusion/data/weights/checkpoint.pt` by default. Checkpoints include configuration and `format_version=2`. Retrain with the corrected training notebook: older course checkpoints used a different noise schedule and a faulty residual projection and are not accepted as compatible models.

## Checks

```bash
uv run pytest -q
uv run python scripts/check_notebooks.py
uv run python scripts/check_notebooks.py --training
```

The default notebook check runs eight **starter** notebooks with cloud tracking and paid API calls disabled. It does not solve student tasks: commented logging blocks and configuration blanks remain untouched. It executes diffusion training before sampling, uses isolated kernels, and leaves committed notebooks without outputs. `--training` also downloads the Hugging Face assets and runs two fine-tuning steps. The local tests separately enable the classification logging exercise in memory and verify its metrics and run finishing; they also exercise the restored creative chains and tool agents with simulated API responses.

For a small real OpenAI integration test:

```bash
uv run python scripts/check_notebooks.py --live
```

This reads `OPENAI_API_KEY` from the environment or the root `.env`, or prompts without echoing or saving it. It runs the Agents, LangChain/chat-completion, and Weave evaluation examples, while W&B stays offline. API usage is billed to that key. W&B/Weave cloud upload and sweep permissions must be tested separately with a working W&B login.

To intentionally update dependencies, run `uv lock --upgrade`, rerun the local checks, and regenerate the pip compatibility export with `uv run python scripts/export_requirements.py`. The export includes the extra index needed for CPU PyTorch wheels. Prefer `uv sync --frozen` for the supported environment.

## Shared course credentials

The root `.env` is intentionally tracked for distribution to course participants. Anyone with repository read access receives its credentials. The W&B key authenticates as the shared course account, rather than as an anonymous user. The account must have write access to `fh-technikum-wien`. All notebooks load the same configuration through `lab_helpers.configure()`. Offline checks remain available without cloud authentication.
