from unittest.mock import AsyncMock
import builtins

import httpx
import pytest
from openai import APIConnectionError, AuthenticationError
from tenacity import wait_none

from lab_helpers import causal_labels, run_agent_with_retry, setup_weave


def test_offline_setup_does_not_import_weave(monkeypatch):
    monkeypatch.setenv('WANDB_MODE', 'offline')
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name != 'weave', 'Weave import can initialize cloud tracking for an active run'
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded_import)
    assert setup_weave('test') is None


def test_padding_mask_preserves_real_eos():
    assert causal_labels([10, 20, 99, 99, 99], [1, 1, 1, 0, 0]) == [10, 20, 99, -100, -100]


async def test_async_request_retries_transient_failure(monkeypatch):
    from agents import Runner

    failure = APIConnectionError(request=httpx.Request('POST', 'https://api.openai.com/v1/responses'))
    run = AsyncMock(side_effect=[failure, failure, 'success'])
    monkeypatch.setattr(Runner, 'run', run)
    assert await run_agent_with_retry.retry_with(wait=wait_none())(object(), 'hello') == 'success'
    assert run.await_count == 3


async def test_authentication_error_is_not_retried(monkeypatch):
    from agents import Runner

    response = httpx.Response(401, request=httpx.Request('POST', 'https://api.openai.com/v1/responses'))
    failure = AuthenticationError('test: invalid credentials', response=response, body=None)
    run = AsyncMock(side_effect=failure)
    monkeypatch.setattr(Runner, 'run', run)
    with pytest.raises(AuthenticationError):
        await run_agent_with_retry.retry_with(wait=wait_none())(object(), 'hello')
    assert run.await_count == 1


def test_offline_tracing_does_not_initialize_cloud(monkeypatch):
    import agents
    import weave

    monkeypatch.setenv('WANDB_MODE', 'offline')
    monkeypatch.setattr(weave, 'init', lambda *args: pytest.fail('Unexpected cloud initialization'))
    disabled = []
    monkeypatch.setattr(agents, 'set_tracing_disabled', disabled.append)
    assert setup_weave('test', agents=True) is None
    assert disabled == [True]


def test_online_agents_use_weave_processor(monkeypatch):
    import agents
    import weave
    from weave.integrations.openai_agents.openai_agents import WeaveTracingProcessor

    monkeypatch.setenv('WANDB_MODE', 'online')
    monkeypatch.setenv('WANDB_ENTITY', 'student')
    projects, disabled, processors = [], [], []
    sentinel = object()

    def initialize(project):
        projects.append(project)
        return sentinel

    monkeypatch.setattr(weave, 'init', initialize)
    monkeypatch.setattr(agents, 'set_tracing_disabled', disabled.append)
    monkeypatch.setattr(agents, 'set_trace_processors', processors.extend)
    assert setup_weave('test', agents=True) is sentinel
    assert projects == ['student/test']
    assert disabled == [False]
    assert len(processors) == 1 and isinstance(processors[0], WeaveTracingProcessor)
