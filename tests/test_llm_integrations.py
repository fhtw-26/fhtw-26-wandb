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
    monkeypatch.setenv('OPENAI_API_KEY', 'offline-test')
    monkeypatch.setenv('WANDB_API_KEY', '')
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
        'original-01', 'original-02', 'original-03', 'original-05', 'original-06',
        'original-09', 'original-14', 'original-15', 'original-16', 'original-20', 'original-21',
    ])
    requests, traces = [], []
    monkeypatch.setattr(ns['Trace'], 'log', lambda self, name: traces.append((name, self)))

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
        agent = ns['agent_with_tools']
        agent.model = OpenAIResponsesModel('gpt-4o-mini', openai_client=client)
        result = await ns['run_agent_with_retry'](agent, 'Create a hero name.', max_turns=6)
        original_agent = ns['Agent']
        ns['Agent'] = lambda **kwargs: original_agent(**{**kwargs, 'model': OpenAIResponsesModel('gpt-4o-mini', openai_client=client)})
        chain_result = await ns['run_creative_chain']('hero')
        generations = [value async for value in ns['generate'](agent, 'hero', n=1)]
    assert result.final_output == 'Moss Knight'
    assert result.context_wrapper.usage.total_tokens == 45
    assert len(requests) == 5
    assert generations == ['Moss Knight']
    assert chain_result is None
    assert traces[-1][0] == 'creative_trace'
    assert traces[-1][1].outputs == {'response': 'Moss Knight'}
    assert len(traces[-1][1]._span.child_spans) == 2
    assert 'fantasy world description:' in json.dumps(requests[3]['input'])
    outputs = [item for item in requests[2]['input'] if item.get('type') == 'function_call_output']
    assert len(outputs) == 2
    assert 'correct name' in outputs[-1]['output']


async def test_chat_and_langchain_notebook_complete_tool_round_trips(monkeypatch):
    ns = await definitions(monkeypatch, '33-llm/04-llm-eval-tracking.ipynb', [
        'original-01', 'original-02', 'original-03', 'original-05', 'original-07',
        'original-11', 'original-12', 'original-13', 'original-17', 'original-18', 'original-19',
    ])
    requests, traces = [], []
    monkeypatch.setattr(ns['Trace'], 'log', lambda self, name: traces.append((name, self)))

    def respond(request):
        assert request.url.path == '/v1/chat/completions'
        body = json.loads(request.content)
        requests.append(body)
        tool_messages = [message for message in body['messages'] if message['role'] == 'tool']
        if body.get('tools') and len(tool_messages) < 2:
            name = 'pick_world' if not tool_messages else 'validate_name'
            arguments = '{"query":"hero"}' if not tool_messages else '{"query":"Moss Knight"}'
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
            ns['openai_client'] = client
            table = ns['wandb'].Table(columns=['system_prompt', 'user_prompt', 'generations', 'elapsed_time',
                                              'timestamp', 'model', 'prompt_tokens', 'completion_tokens', 'total_tokens'])
            ns['generate_and_print'](ns['system_prompt'], 'hero', table)
            assert table.data[0][2] == ['Moss Knight']
            assert table.data[0][-1] == 15
            ns['run_creative_chain']('hero')
            assert traces[-1][1].outputs == {'response': 'Moss Knight'}
            assert len(traces[-1][1]._span.child_spans) == 2
            assert 'fantasy world description:' in requests[-1]['messages'][-1]['content']
            model = ns['ChatOpenAI'](model='gpt-4o-mini', api_key='offline-test',
                                    http_client=http_client, max_tokens=128, timeout=30, max_retries=0)
            agent = ns['create_agent'](model=model, tools=ns['tools'])
            result = agent.invoke({'messages': [{'role': 'user', 'content': 'Create a hero name.'}]},
                                  config={'recursion_limit': 12})
    assert result['messages'][-1].content == 'Moss Knight'
    assert len([message for message in result['messages'] if message.type == 'tool']) == 2
    assert len(requests) == 5
