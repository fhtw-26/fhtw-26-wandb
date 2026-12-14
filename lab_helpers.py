"""Lab helpers; environment variables override the shared course .env."""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

ROOT = Path(__file__).resolve().parent


def as_wandb_image(tensor):
    """Convert a normalized CHW image to the HWC uint8 form expected by W&B."""
    return ((tensor.detach().cpu().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).byte().numpy()


def configure():
    load_dotenv(ROOT / ".env", override=False)
    os.environ.setdefault("WANDB_MODE", "online")
    os.environ.setdefault("OPENAI_AGENTS_DISABLE_TRACING", "1")
    return ROOT


def project_name(name):
    """Use a personal W&B entity when explicitly configured."""
    entity = os.getenv("WANDB_ENTITY", "").strip()
    return f"{entity}/{name}" if entity else name


def setup_weave(name, *, agents=False):
    """Use the dashboard by default; respect an explicit offline setting."""
    configure()
    online = os.environ["WANDB_MODE"] == "online"
    client = None
    if online:
        # Importing Weave with an active W&B run can initialize cloud tracking.
        # Avoid that import entirely when this helper is asked to stay offline.
        import weave

        client = weave.init(project_name(name))
    if agents:
        from agents import set_trace_processors, set_tracing_disabled

        set_tracing_disabled(not online)
        if online:
            from weave.integrations.openai_agents.openai_agents import WeaveTracingProcessor

            set_trace_processors([WeaveTracingProcessor()])
    return client


def require_openai_key():
    configure()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set your own OPENAI_API_KEY in the root .env or environment before running this cell.")


@retry(
    retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)),
    wait=wait_random_exponential(min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
async def run_agent_with_retry(agent, prompt, **kwargs):
    """Retry the awaited request, not the creation of an async generator."""
    from agents import Runner

    return await Runner.run(agent, prompt, **kwargs)


def causal_labels(input_ids, attention_mask):
    """Ignore padding while preserving real EOS tokens in causal-LM training."""
    return [token if keep else -100 for token, keep in zip(input_ids, attention_mask, strict=True)]
