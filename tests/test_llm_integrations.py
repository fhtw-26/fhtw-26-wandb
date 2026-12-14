"""Exercise the notebook tools through real SDKs with in-memory HTTP responses."""

import ast
import inspect
import json
from pathlib import Path

import httpx
import nbformat
from openai import AsyncOpenAI, OpenAI

ROOT = Path(__file__).resolve().parents[1]


async def definitions(monkeypatch, relative, cell_ids):
    monkeypatch.setenv('OPENAI_API_KEY', '')
    monkeypatch.setenv('WANDB_MODE', 'offline')
    monkeypatch.chdir(ROOT)
    namespace = {'__name__': '__main__'}
    notebook = nbformat.read(ROOT / relative, as_version=4)
    cells = {cell.id: cell for cell in notebook.cells}
    for cell_id in cell_ids:
        code = compile(cells[cell_id].source, relative, 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(code, namespace)
        if inspect.isawaitable(result):
            await result
    return namespace


async def test_agents_notebook_executes_tools_and_collects_usage(monkeypatch):
    from agents import OpenAIResponsesModel

    ns = await definitions(monkeypatch, '33-llm/03-openai-agents-wandb.ipynb', [
        'lab-bootstrap', 'llm-settings', 'system-prompt', 'agent-definition',
        'generation-helper', 'worlds', 'creative-chain', 'tool-agent-definition',
    ])
    requests = []

    def respond(request):
        assert request.url.path == '/v1/responses'
        body = json.loads(request.content)
        requests.append(body)
        turn = len(requests)
        if turn <= 2:
            name, arguments = ('pick_world', '{}') if turn == 1 else ('validate_name', '{"name":"Moss Knight"}')
            output = [{'type': 'function_call', 'id': f'fc_{turn}', 'call_id': f'call_{turn}',
                       'name': name, 'arguments': arguments, 'status': 'completed'}]
        else:
            output = [{'type': 'message', 'id': 'msg_3', 'role': 'assistant', 'status': 'completed',
                       'content': [{'type': 'output_text', 'text': 'Moss Knight', 'annotations': []}]}]
        return httpx.Response(200, json={
            'id': f'resp_{turn}', 'object': 'response', 'created_at': 1, 'model': 'gpt-4o-mini',
            'status': 'completed', 'output': output, 'parallel_tool_calls': True,
            'tool_choice': 'auto', 'tools': body['tools'],
            'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15,
                      'input_tokens_details': {'cached_tokens': 0},
                      'output_tokens_details': {'reasoning_tokens': 0}},
        })

    async with AsyncOpenAI(api_key='offline-test', max_retries=0,
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))) as client:
        agent = ns['tool_agent']
        agent.model = OpenAIResponsesModel('gpt-4o-mini', openai_client=client)
        result = await ns['run_agent_with_retry'](agent, 'Create a hero name.', max_turns=6)
        ns['creative_agent'].model = OpenAIResponsesModel('gpt-4o-mini', openai_client=client)
        chain_result = await ns['run_creative_chain']('hero')
    assert result.final_output == 'Moss Knight'
    assert result.context_wrapper.usage.total_tokens == 45
    assert len(requests) == 4
    assert chain_result == 'Moss Knight'
    assert 'fantasy world description:' in json.dumps(requests[-1]['input'])
    outputs = [item for item in requests[2]['input'] if item.get('type') == 'function_call_output']
    assert len(outputs) == 2
    assert 'True' in outputs[-1]['output'] or 'true' in outputs[-1]['output']


async def test_chat_and_langchain_notebook_complete_tool_round_trips(monkeypatch):
    ns = await definitions(monkeypatch, '33-llm/04-llm-eval-tracking.ipynb', [
        'lab-bootstrap', 'llm-settings', 'openai-client', 'system-prompt',
        'generation-functions', 'worlds', 'creative-chain', 'langchain-tools',
    ])
    requests = []

    def respond(request):
        assert request.url.path == '/v1/chat/completions'
        body = json.loads(request.content)
        requests.append(body)
        tool_messages = [message for message in body['messages'] if message['role'] == 'tool']
        if body.get('tools') and len(tool_messages) < 2:
            name = 'pick_world' if not tool_messages else 'validate_name'
            arguments = '{}' if not tool_messages else '{"name":"Moss Knight"}'
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': f'call_{len(tool_messages)}', 'type': 'function',
                 'function': {'name': name, 'arguments': arguments}},
            ]}
            finish = 'tool_calls'
        else:
            message, finish = {'role': 'assistant', 'content': 'Moss Knight'}, 'stop'
        return httpx.Response(200, json={
            'id': f'chatcmpl_{len(requests)}', 'object': 'chat.completion', 'created': 1,
            'model': 'gpt-4o-mini', 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        with OpenAI(api_key='offline-test', http_client=http_client) as client:
            ns['client'] = client
            assert ns['generate_name']('hero') == {'text': 'Moss Knight', 'usage': {
                'completion_tokens': 5, 'prompt_tokens': 10, 'total_tokens': 15,
                'completion_tokens_details': None, 'prompt_tokens_details': None,
            }}
            assert ns['run_creative_chain']('hero') == 'Moss Knight'
            assert 'fantasy world description:' in requests[-1]['messages'][-1]['content']
            model = ns['ChatOpenAI'](model='gpt-4o-mini', api_key='offline-test',
                                    http_client=http_client, max_tokens=128, timeout=30, max_retries=0)
            agent = ns['create_agent'](model=model, tools=[ns['pick_world'], ns['validate_name']])
            result = agent.invoke({'messages': [{'role': 'user', 'content': 'Create a hero name.'}]},
                                  config={'recursion_limit': 12})
    assert result['messages'][-1].content == 'Moss Knight'
    assert len([message for message in result['messages'] if message.type == 'tool']) == 2
    assert len(requests) == 5
