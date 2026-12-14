"""Execute lab notebooks in isolated kernels without saving their outputs.

Default: no credentials or OpenAI calls; W&B stays offline.
--training: also download public Hugging Face assets and fine-tune for two steps.
--live: prompt securely for an OpenAI key and exercise the three LLM notebooks.
"""

import argparse
import getpass
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import nbformat
from dotenv import load_dotenv
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
from notebook_test_copy import prepare_notebook

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = [
    '1-basic_example/basic-example.ipynb',
    '31-intro/01_intro_starter.ipynb',
    '32-diffusion/02_diffusion_training_starter.ipynb',
    '32-diffusion/03_diffusion_sampling_starter.ipynb',
    '33-llm/03-openai-agents-wandb.ipynb',
    '33-llm/04-llm-eval-tracking.ipynb',
    '44-using-weave/intro_notebook.ipynb',
    '44-using-weave/sweep-agent.ipynb',
]
LIVE = [DEFAULT[4], DEFAULT[5], DEFAULT[6]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', action='store_true')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('notebooks', nargs='*', help='Optional repo-relative notebook paths')
    args = parser.parse_args()
    os.environ.update(WANDB_MODE='offline', WANDB_API_KEY='',
                      OPENAI_AGENTS_DISABLE_TRACING='1', WANDB_MODEL_ARTIFACT='', MPLBACKEND='Agg')
    if args.live:
        load_dotenv(ROOT / '.env', override=False)
        os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY') or getpass.getpass('OpenAI API key (hidden; not saved): ')
        if not os.environ['OPENAI_API_KEY']:
            parser.error('--live requires a key')
    else:
        # SDK objects may be constructed, but tagged request cells are skipped.
        os.environ['OPENAI_API_KEY'] = 'offline-notebook-check'
        os.environ['OPENAI_BASE_URL'] = 'http://127.0.0.1:9/v1'
    notebooks = args.notebooks or list(LIVE if args.live else DEFAULT)
    if args.training:
        notebooks.append('33-llm/05_train_llm_starter.ipynb')
    with tempfile.TemporaryDirectory(prefix='wandb-lab-kernels-') as directory:
        kernel = Path(directory) / 'lab-test'
        kernel.mkdir()
        (kernel / 'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'Lab test', 'language': 'python',
        }))
        specs = KernelSpecManager(kernel_dirs=[directory])
        for relative in notebooks:
            path = (ROOT / relative).resolve()
            if not path.is_relative_to(ROOT):
                parser.error('Notebook must be inside the repository')
            print(f'RUN {relative}', flush=True)
            start = time.perf_counter()
            manager = AsyncKernelManager(kernel_name='lab-test', kernel_spec_manager=specs)
            notebook, skipped = prepare_notebook(nbformat.read(path, as_version=4), relative, live=args.live)
            client = NotebookClient(notebook, km=manager,
                                    timeout=600, resources={'metadata': {'path': str(path.parent)}})
            try:
                with client.setup_kernel(cleanup_kc=True):
                    client.execute()
            except Exception as exc:
                print(f'FAIL {relative}: {type(exc).__name__}', flush=True)
                if not args.live:
                    print(str(exc), flush=True)
                else:
                    # SDK errors can include the supplied key: redact before printing.
                    detail = getattr(exc, 'evalue', type(exc).__name__)
                    detail = detail.replace(os.environ['OPENAI_API_KEY'], '[REDACTED]')
                    detail = re.sub(r'sk-[A-Za-z0-9_*.-]+', '[REDACTED]', detail)
                    print(f'{getattr(exc, "ename", "Error")}: {detail[:1500]}', flush=True)
                return 1
            print(f'PASS {relative} ({time.perf_counter() - start:.1f}s; {skipped} live-service cells skipped)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
