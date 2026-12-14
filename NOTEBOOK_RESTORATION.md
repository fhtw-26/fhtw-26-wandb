# Original notebook restoration

Historical baseline: [`602b489`](https://github.com/fhtw-dsc-inf/wandb-lab-6/commit/602b489de32c84e954dd2ed1e097259b84404a9e) — the state before the December 2026 rewrites.

All nine notebooks are copied from that baseline. All 186 cells retain their original order and type. Unchanged cell sources are checked against SHA-256 fingerprints of the original Git contents. Original tasks, commented logging blocks, configuration placeholders, example counts, and default training parameters are retained. The classification training function differs only by a fixed initialization seed; both hyperparameter exercise cells are unchanged.

Only the requested current course authentication/dashboard instructions and necessary technical fixes are applied. Stored outputs/execution counters are cleared, the kernel metadata points to Python 3.11, and stable cell identifiers are added for tests. The manual `Trace` teaching API is retained because the installed SDK supports it. No new student exercises, smoke-profile defaults, alternate deterministic models, or replacement teaching sections are introduced.

Short validation workloads exist only in `scripts/notebook_test_copy.py`. That script changes a temporary in-memory copy, skips cells requiring live services in offline checks, and never saves the modified copy over the student file.

The existing dependency/environment fixes and corrected diffusion utilities remain in place. The shared Weave setup avoids importing Weave in offline mode, because importing it with an active W&B run can otherwise initialize cloud tracking. Shared secrets remain in the course `.env`, as explicitly requested.

## Changes by original cell

Cell numbers below are zero-based, matching the original notebook JSON. All cells not listed have exactly the original source text.

### `1-basic_example/basic-example.ipynb`

- Cell 1: Load the shared course configuration independently of the notebook working directory.
- Cell 3: Correct the notebook path.
- Cell 4: Replace the obsolete anonymous-login claim with the requested course access instructions.
- Cell 5: Use the shared environment key instead of an embedded key; respect offline mode.

### `31-intro/01_intro_starter.ipynb`

- Cell 1: Load the shared course configuration independently of the notebook working directory. Resolve the course utility module when the kernel starts at the repository root.
- Cell 5: Resolve the bundled dataset independently of the working directory.
- Cell 9: Use the same model initialization for hyperparameter comparisons; keep every logging exercise commented.
- Cell 12: Replace the obsolete anonymous-login instructions.
- Cell 13: Use the shared environment key instead of embedded or anonymous credentials.
- Cell 14: Keep the explicitly requested current student dashboard login.
- Cell 16: Remove the unsupported anonymous setting; the environment supplies team and credentials.

### `32-diffusion/02_diffusion_training_starter.ipynb`

- Cell 1: Load the shared course configuration independently of the notebook working directory. Resolve the corrected diffusion utilities.
- Cell 3: Use shared environment credentials instead of anonymous/embedded login.
- Cell 5: Resolve the bundled dataset path. Save checkpoints in the course data directory.
- Cell 14: Version the corrected checkpoint and store its architecture/noise settings. Convert normalized BCHW tensors to valid display images.

### `32-diffusion/03_diffusion_sampling_starter.ipynb`

- Cell 4: Use the byte-identical original pretrained model uploaded to `fh-technikum-wien`, as explicitly requested. The course key can access this Artifact.
- Cell 1: Load the shared course configuration independently of the notebook working directory. Resolve the corrected diffusion utilities.
- Cell 2: Use the shared environment credentials.
- Cell 7: Download the configured Artifact using the course key and accept both its plain state_dict and newer versioned checkpoints. Use weights_only=True. No local fallback or mandatory retraining.
- Cell 23: Convert normalized CHW tensors to valid display images.
- Cell 25: Avoid accidentally reusing the still-active model-loading run.

### `33-llm/03-openai-agents-wandb.ipynb`

- Cell 1: Load the shared course configuration independently of the notebook working directory. Correct the notebook path.
- Cell 2: Load the course environment while preserving explicit environment overrides.
- Cell 3: Use shared credentials and a bounded OpenAI client; retries are applied to awaited calls.
- Cell 6: Import settings needed to apply the temperature already recorded by the original chain. Use the configured course model while retaining the original default.
- Cell 8: Initialize Weave before installing its tracing processor, and respect offline mode.
- Cell 9: Fix the ineffective retry around an async generator while retaining n=5, six attempts, and the original exponential-backoff settings.
- Cell 15: Use the same configured model in the chain.
- Cell 16: Apply the temperature that the original trace records.
- Cell 21: Initialize Weave before installing its tracing processor, and respect offline mode.

### `33-llm/04-llm-eval-tracking.ipynb`

- Cell 1: Load the shared course configuration independently of the notebook working directory. Load the shared root environment without replacing explicit overrides.
- Cell 2: Use the configured model with the original default. Bound request duration and avoid stacking SDK retries with the existing retry decorator.
- Cell 3: Use shared credentials and the actual notebook path instead of embedded/anonymous login.
- Cell 5: Use the configured course model consistently.
- Cell 12: Use the configured course model consistently.
- Cell 13: Use the supported completion-token parameter. Serialize token usage into the manually assembled trace metadata.
- Cell 17: Use the current BaseTool import path.
- Cell 18: Use the configured model and bounded requests.
- Cell 20: Initialize current Weave tracing instead of an obsolete environment switch.
- Cell 21: Provide role/content tuples for the second and third LangChain invocations.

### `33-llm/05_train_llm_starter.ipynb`

- Cell 1: Load the shared course configuration independently of the notebook working directory.
- Cell 3: Use shared credentials instead of anonymous/embedded login.
- Cell 10: Terminate training targets with a real EOS token. Mask padding labels without masking genuine EOS tokens.
- Cell 14: Remove unsupported anonymous mode.
- Cell 15: Use the current Transformers argument name. Use the current argument while preserving the original CPU setting.
- Cell 18: Supply the configured padding token for generation.

### `44-using-weave/intro_notebook.ipynb`

- Cell 2: Replace obsolete installation/secrets-panel instructions with the explicitly requested course configuration.
- Cell 3: Remove the missing set_env import and embedded API key; load the course configuration.
- Cell 7: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 10: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 13: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 15: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 18: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 21: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 27: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 29: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 31: Use configured team/model, supported request parameters, and bounded OpenAI requests. Use the current scorer output parameter and the actual model return type. Match the corrected scorer parameter.
- Cell 32: Use configured team/model, supported request parameters, and bounded OpenAI requests.
- Cell 33: Use configured team/model, supported request parameters, and bounded OpenAI requests.

### `44-using-weave/sweep-agent.ipynb`

- Cell 2: Load the shared course configuration independently of the notebook working directory. Use the configured key and avoid login prompts in offline checks. Close each sweep trial before requesting the next configuration.

## Pretrained model transfer

The original `context_model.pth` was copied without retraining or modifying its weights to `fh-technikum-wien/sdc-diffusion-model/SDC-SpriteGen:v0` (alias `latest`). A download using the shared course key was verified against the source SHA-256: `375de9db15d6667449772856c58668e7034ce07b1121c060545c7fc785906544`. Students can open the sampling notebook and download this model directly; the historical source organization is no longer needed.

Live validation loaded this Artifact through the notebook loader using the shared course key and sampled one image per class with DDPM (500 steps) and DDIM (25 steps). Results: [sampling check](https://forge.coreweave.com/wandb/fh-technikum-wien/sdc-diffusion-model/runs/x64axf3e).
