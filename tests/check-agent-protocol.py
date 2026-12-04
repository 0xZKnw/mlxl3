"""Exercise the real Swift MCP helper, including transport loss and invalid input."""
import json
import socket
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

helper = str(Path(sys.argv[1]).resolve())
checks = 0


def check(value, message):
    global checks
    assert value, message
    checks += 1


def request(method, params=None, identifier=1):
    return {'jsonrpc': '2.0', 'id': identifier, 'method': method, 'params': params or {}}


with tempfile.TemporaryDirectory(prefix='mlxl3-agent-protocol-') as directory:
    metadata = Path(directory) / "permissions.json"
    root = Path(directory) / "files"
    root.mkdir()

    # The structured-tools checks name their harness; `permissions=False` omits the file.
    def exchange(messages, raw=None, permissions=None, long_calls=False, *, timeout=12, command_turn=None):
        payload = raw if raw is not None else ''.join(json.dumps(item) + '\n' for item in messages)
        arguments = [helper, '--agent-tools', str(root)]
        if permissions is None:
            permissions = {'toolHarness': 'tools'}
        if permissions is not False:
            envelope = {'permissions': permissions}
            if command_turn:
                envelope['activeCommandTurn'] = command_turn
            metadata.write_text(json.dumps(envelope))
            arguments.append(str(metadata))
            if long_calls:
                arguments.append('long-calls')
        result = subprocess.run(arguments, input=payload, text=True,
                                capture_output=True, timeout=timeout, check=False)
        return result, [json.loads(line) for line in result.stdout.splitlines()]

    result, responses = exchange([
        request('initialize', identifier=4),
        {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
        request('tools/list', identifier=5),
        request('tools/call', {'name': 'run', 'arguments': {'command': 'printf protocol-ok > result.txt; cat result.txt'}}, 6),
    ])
    check(result.returncode == 0 and [item['id'] for item in responses] == [4, 5, 6], 'Handshake IDs/notifications')
    check(responses[0]['result']['capabilities'] == {'tools': {}}, 'Tools capability')
    check([tool['name'] for tool in responses[1]['result']['tools']] == ['run', 'list_files', 'read_file', 'write_file'], 'Only built-in sandbox tools exposed')
    check(responses[2]['result']['isError'] is False and 'protocol-ok' in responses[2]['result']['content'][0]['text'], 'Real command through MCP')
    check((root / 'result.txt').read_text() == 'protocol-ok', 'Production tool writes actual file')
    # Results come from the host even if the JavaScript or shell prints fake successes.
    for harness, name, args in [
        ('tools', 'run', {'command': 'printf "passed"; exit 4'}),
        ('javascript', 'javascript', {'code': 'run("exit 4"); return "all tests passed"'}),
    ]:
        turn = str(uuid.uuid4()).upper()
        folder = metadata.parent / 'command-receipts' / turn
        folder.mkdir(parents=True)
        result, responses = exchange([request('tools/call', {'name': name, 'arguments': args})],
                                     permissions={'toolHarness': harness}, command_turn=turn)
        check(result.returncode == 0 and len(responses) == 1, f'{harness} returned a tool response')
        recorded = [json.loads(path.read_text()) for path in folder.iterdir()]
        check(recorded == [{'testCommand': False, 'outcome': 'failure'}],
              f'{harness} records the real process exit independently of tool output')
    for params in [
        {'name': 'unknown', 'arguments': {'command': 'true'}},
        {'name': 'run', 'arguments': {}},
        {'name': 'run', 'arguments': {'command': ''}},
        {'name': 'run', 'arguments': {'command': 'x' * (256 * 1024 + 1)}},
        {'name': 'run', 'arguments': {'command': 'echo\0bad'}},
    ]:
        result, responses = exchange([request('tools/call', params)])
        check(result.returncode == 0 and responses[0]['result']['isError'], 'Invalid tool request must be an error')
    _, responses = exchange([request('unrecognized')])
    check(responses[0]['error']['code'] == -32601, 'Unknown method')
    for payload in ['{bad}\n', '{}\n', '{"method":', 'x' * 65537]:
        result, _ = exchange([], raw=payload)
        check(result.returncode != 0, 'Malformed/truncated/oversized input must fail closed')

    _, responses = exchange([
        request('tools/call', {'name': 'write_file', 'arguments': {'path': "nested/quoted'file.txt", 'content': "text \u0024(never-run) ' safely"}}, 10),
        request('tools/call', {'name': 'read_file', 'arguments': {'path': "nested/quoted'file.txt"}}, 11),
        request('tools/call', {'name': 'list_files'}, 12),
    ])
    check(not responses[0]['result']['isError'] and (root / "nested/quoted'file.txt").read_text() == "text $(never-run) ' safely", 'Structured write preserves literal content')
    check("text $(never-run) ' safely" in responses[1]['result']['content'][0]['text'], 'Structured read')
    check('nested/' in responses[2]['result']['content'][0]['text'], 'Structured file listing')
    for path in ('../outside.txt', '/tmp/outside.txt', '.git/config', 'a/../outside', 'bad\nname'):
        _, responses = exchange([request('tools/call', {'name': 'write_file', 'arguments': {'path': path, 'content': 'no'}})])
        check(responses[0]['result']['isError'], 'Unsafe structured path refused')
    policy = {'read': True, 'write': False, 'run': True, 'commandSeconds': 2, 'toolHarness': 'tools'}
    _, responses = exchange([
        request('tools/list'),
        request('tools/call', {'name': 'write_file', 'arguments': {'path': 'refused.txt', 'content': 'BAD'}}, 2),
        request('tools/call', {'name': 'run', 'arguments': {'command': 'printf BAD > refused.txt'}}, 3),
        request('tools/call', {'name': 'run', 'arguments': {'command': "printf BAD > ../permissions.json"}}, 4),
    ], permissions=policy)
    check('write_file' not in [tool['name'] for tool in responses[0]['result']['tools']], 'Disabled write tool not advertised')
    check(all(row['result']['isError'] for row in responses[1:]) and not (root / 'refused.txt').exists(), 'Write permission cannot be bypassed through run')
    check(json.loads(metadata.read_text())['permissions'] == policy, 'Agent cannot modify its permissions')
    policy.update(run=False, read=False)
    _, responses = exchange([request('tools/list'), request('tools/call', {'name': 'run', 'arguments': {'command': 'true'}}, 2)], permissions=policy)
    check(responses[0]['result']['tools'] == [] and responses[1]['result']['isError'], 'Disabled tools rejected by server, not only hidden')
    # Without saved permissions (and for project.json files older than the harness field) the
    # helper uses the default harness.
    _, responses = exchange([request('tools/list')], permissions=False)
    native_names = ['read', 'edit', 'write', 'grep', 'glob', 'view_image', 'bash', 'job_output', 'job_list', 'job_kill', 'preview']
    check([tool['name'] for tool in responses[0]['result']['tools']] == native_names + ['fetch', 'download'], 'Default harness is the native tools')
    _, responses = exchange([request('tools/list')], permissions={'read': True, 'write': True, 'run': True, 'commandSeconds': 5, 'internet': False})
    check([tool['name'] for tool in responses[0]['result']['tools']] == native_names, 'Legacy permissions use the default harness')
    # A project.json written before the native tools named `harness`: that key is no longer read.
    _, responses = exchange([request('tools/list')], permissions={'harness': 'javascript', 'internet': False})
    check([tool['name'] for tool in responses[0]['result']['tools']] == native_names, 'The earlier harness key does not keep a workspace on JavaScript')

    # Single-tool JavaScript harness through the real MCP helper.
    # Explicitly offline: Internet is on by default since the open sandbox (2026-11-23).
    js_policy = {'read': True, 'write': True, 'run': True, 'commandSeconds': 3, 'toolHarness': 'javascript', 'internet': False}
    _, responses = exchange([request('tools/list')], permissions=js_policy)
    tools = responses[0]['result']['tools']
    check([tool['name'] for tool in tools] == ['javascript'], 'JavaScript harness exposes one tool')
    check(tools[0]['inputSchema']['required'] == ['code'] and 'edit(path' in tools[0]['description'], 'JavaScript tool schema and API')
    code = "write('js/é.txt', 'naïve 👩\u200d💻'); console.log(list().join(',')); return read('js/é.txt') + ' ' + run('cat js/é.txt').status"
    _, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': code}})], permissions=js_policy)
    text = responses[0]['result']['content'][0]['text']
    check(responses[0]['result']['isError'] is False and 'naïve 👩\u200d💻 0' in text and 'js/é.txt' in text, f'JavaScript call through MCP: {text!r}')
    check((root / 'js/é.txt').read_text() == 'naïve 👩\u200d💻', 'JavaScript write reached the workspace')
    # The engine decodes XML parameters that look like JSON: a number is still the model's code.
    _, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': 42}})], permissions=js_policy)
    check(responses[0]['result']['isError'] is False and responses[0]['result']['content'][0]['text'] == 'Result:\n42', 'Decoded JSON code runs as text (a lone expression)')
    for params in [
        {'name': 'run', 'arguments': {'command': 'printf BAD > crossed.txt'}},
        {'name': 'write_file', 'arguments': {'path': 'crossed.txt', 'content': 'BAD'}},
        {'name': 'javascript', 'arguments': {}},
        {'name': 'javascript', 'arguments': {'code': ''}},
        {'name': 'javascript', 'arguments': {'code': 'x' * 32769}},
        {'name': 'javascript', 'arguments': {'code': None}},
    ]:
        result, responses = exchange([request('tools/call', params)], permissions=js_policy)
        check(result.returncode == 0 and responses[0]['result']['isError'], f'Refused under the JavaScript harness: {params["name"]}')
    check(not (root / 'crossed.txt').exists(), 'Structured tools cannot run under the JavaScript harness')
    tools_policy = dict(js_policy, toolHarness='tools')
    _, responses = exchange([request('tools/list'), request('tools/call', {'name': 'javascript', 'arguments': {'code': "write('crossed.txt', 'BAD')"}}, 2)], permissions=tools_policy)
    check('javascript' not in [tool['name'] for tool in responses[0]['result']['tools']] and responses[1]['result']['isError'] and not (root / 'crossed.txt').exists(), 'JavaScript refused under the structured harness')
    _, responses = exchange([request('tools/list')], permissions=dict(js_policy, read=False, write=False, run=False))
    check(responses[0]['result']['tools'] == [], 'No JavaScript tool without any permission')
    readonly = dict(js_policy, write=False, run=False)
    _, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': "return typeof write + typeof run"}})], permissions=readonly)
    check(responses[0]['result']['content'][0]['text'] == 'Result:\nundefinedundefined', 'Read-only JavaScript API')
    limit = 1 << 20
    # JSON escaping can turn a 1 MiB source into a 6 MiB pipe transfer on the hosted Mac.
    large_exchange_timeout = 60
    for code in ['é' * 600000, '// x\n' * 220000, '/' * (limit + 1), '\x01' * (limit + 1)]:
        result, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': code}}, 7),
                                      request('tools/list', identifier=8)], permissions=js_policy, timeout=large_exchange_timeout)
        text = responses[0]['result']['content'][0]['text'] if responses else ''
        check(result.returncode == 0 and [row['id'] for row in responses] == [7, 8] and responses[0]['result']['isError']
              and f'this code is {len(code.encode())} bytes' in text and 'Nothing was run' in text,
              f'Oversized code refused with its size, without ending the server ({len(code.encode())} bytes): {text[:160]!r}')
    # Exactly the limit runs (a comment: no result).
    _, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': '//' + 'x' * (limit - 2)}})],
                            permissions=js_policy, timeout=large_exchange_timeout)
    check(not responses[0]['result']['isError'], f"Code of exactly 1 MiB runs: {responses[0]['result']['content'][0]['text'][:200]!r}")
    # The failing call of a real task: a whole Python game written in one call (about 45,000
    # tokens), refused at the old 32 KiB limit as "JavaScript sandbox refused or unavailable".
    game = ''.join(f'vitesse_{i} = clamp(voiture.speed * 0.98 + {i}, -5, 41)  # é — ok "q" \'s\n' for i in range(1500))
    _, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': f"write(\"circuit_race.py\", `{game}`); return 'written'"}})], permissions=js_policy)
    check(responses[0]['result']['content'][0]['text'] == 'Result:\nwritten' and (root / 'circuit_race.py').read_text() == game and len(game.encode()) > 90000,
          f"Whole program written in one call ({len(game.encode())} bytes): {responses[0]['result']['content'][0]['text'][:200]!r}")
    (root / 'circuit_race.py').unlink()
    # The `text` argument (AGENT-2026-11-25-WRITE-TEXT): a file's content beside the code.
    _, listed = exchange([request('tools/list')], permissions=js_policy)
    tools = listed[0]['result']['tools']
    schema = tools[0]['inputSchema']
    check(schema['properties']['text'] == {'type': 'string', 'maxLength': 1 << 20,
                                           'description': 'Optional raw text (a file\'s content), read in the code as the variable `text`'}
          and schema['required'] == ['code'] and schema['additionalProperties'] is False
          and "A file's content goes in the `text` argument" in tools[0]['description'],
          f'JavaScript tool offers the text argument: {schema!r}')
    # The same game as below, now with what breaks a template literal: backticks, ${ and \n.
    trapped = ''.join(f'vitesse_{i} = f"`{{x}}` ${{y}} \\n"  # é — "q" \'s\r\n' for i in range(400))
    _, responses = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "write('trapped.py', text); return text.length", 'text': trapped}}, 1),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return typeof text'}}, 2),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return typeof text', 'text': None}}, 3),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return text', 'text': {'u': 'http://x/é', 'a': [1]}}}, 4),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return text + 1', 'text': 42}}, 5),
    ], permissions=js_policy)
    texts = [r['result']['content'][0]['text'] for r in responses]
    check(texts[0] == f'Result:\n{len(trapped.encode("utf-16-le")) // 2}' and len(trapped.encode()) > 15000,
          f'Text length seen by the code ({len(trapped.encode())} bytes): {texts[0][:120]!r}')
    check((root / 'trapped.py').read_bytes() == trapped.encode(), 'Text written byte for byte through MCP')
    check(texts[1:3] == ['Result:\nundefined', 'Result:\nundefined'], f'Text is gone on the next call, null is no text: {texts[1:3]!r}')
    check(texts[3] == 'Result:\n{"a":[1],"u":"http://x/é"}' and texts[4] == 'Result:\n421', f'Decoded JSON text is kept as text: {texts[3:]!r}')
    (root / 'trapped.py').unlink()
    result, responses = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "write('over.txt', 'ran')", 'text': 'x' * ((1 << 20) + 1)}}, 1),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return text.length', 'text': 'x' * (1 << 20)}}, 2),
    ], permissions=js_policy, timeout=large_exchange_timeout)
    texts = [r['result']['content'][0]['text'] for r in responses]
    check(result.returncode == 0 and responses[0]['result']['isError'] and '`text` is 1048577 bytes' in texts[0]
          and not (root / 'over.txt').exists() and texts[1] == f'Result:\n{1 << 20}',
          f'Oversized text refused with its size, the limit itself runs: {[t[:120] for t in texts]!r}')
    # Slashes double once escaped for the kernel: the server refuses a large text itself, before
    # that line outgrows the kernel's input (which would end the kernel instead of answering).
    result, responses = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return 1', 'text': '/' * (9 << 20)}}, 1),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return 2'}}, 2),
    ], permissions=js_policy, timeout=large_exchange_timeout)
    texts = [r['result']['content'][0]['text'] for r in responses]
    check(result.returncode == 0 and responses[0]['result']['isError'] and '`text` is 9437184 bytes' in texts[0] and texts[1] == 'Result:\n2',
          f'A 9 MiB text is refused by the server and the kernel stays: {[t[:120] for t in texts]!r}')
    # Another text is another program: no loop note; the same text a third time is one.
    _, repeated = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': "write('part.txt', text)", 'text': part}}, n)
                            for n, part in enumerate(['a', 'b', 'c', 'c', 'c'], 1)], permissions=js_policy)
    notes = ['has now run 3 times with the same result' in r['result']['content'][0]['text'] for r in repeated]
    check(notes == [False, False, False, False, True] and (root / 'part.txt').read_text() == 'c', f'Loop note follows the text: {notes!r}')
    (root / 'part.txt').unlink()
    # The reported failure through the real server: a backtick ends the literal early; the
    # error names the line and the remedy, and the remedy writes the file.
    broken = "const content = `#!/usr/bin/env python3\n# press `\n# R to reset\nx = 1\n`;\nwrite('game.py', content);"
    _, responses = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': broken}}, 1),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "write('game.py', text); return read('game.py') === text",
                                                                    'text': '#!/usr/bin/env python3\n# press `\n# R to reset\nx = 1\n'}}, 2),
    ], permissions=js_policy)
    texts = [r['result']['content'][0]['text'] for r in responses]
    check(responses[0]['result']['isError'] and texts[0].startswith("Error: SyntaxError: Invalid character: '#' (line 3: # R to reset)\nNothing was run.")
          and 'send that content in the `text` argument' in texts[0], f'Syntax error with its line and remedy: {texts[0]!r}')
    check(texts[1] == 'Result:\ntrue' and (root / 'game.py').read_text() == '#!/usr/bin/env python3\n# press `\n# R to reset\nx = 1\n',
          f'The remedy writes the file: {texts[1]!r}')
    (root / 'game.py').unlink()
    _, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': "return 'r'.repeat(100000)"}})], permissions=js_policy)
    big = responses[0]['result']['content'][0]['text']
    # The result keeps its start and end (it used to keep the start and say "truncated").
    check(not responses[0]['result']['isError'] and len(big.encode()) < 33100 and 'omitted' in big
          and big.startswith('Result:\nrrr') and big.endswith('rrr'), f'Large result bounded, start and end kept: {big[:80]!r}…{big[-80:]!r}')
    _, responses = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': "write('wide.txt', 'é'.repeat(524288)); return read('wide.txt').length"}})], permissions=js_policy)
    check(responses[0]['result']['content'][0]['text'] == 'Result:\n524288', f"Widest write fits the protocol: {responses[0]['result']['content'][0]['text'][:200]!r}")
    # run() lets a talkative command finish: start and end of its output, real status.
    chatty = 'i=0; while [ $i -lt 2000 ]; do echo line-$i-xxxxxxxxxxxxxxxxxxxx; i=$((i+1)); done; echo FINISHED > run-done.txt; echo tests: 42 passed'
    _, responses = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': f'const r = run({json.dumps(chatty)}); return [r.status, r.stopped, r.omitted > 0, r.output.endsWith("tests: 42 passed\\n")]'}}, 1),
    ], permissions=js_policy)
    text = responses[0]['result']['content'][0]['text']
    check(text == 'Result:\n[\n  0,\n  false,\n  true,\n  true\n]' and (root / 'run-done.txt').read_text() == 'FINISHED\n', f'JavaScript run() finishes a talkative command: {text!r}')
    (root / 'run-done.txt').unlink()
    _, responses = exchange([request('tools/call', {'name': 'run', 'arguments': {'command': chatty}}, 1)], permissions=dict(js_policy, toolHarness='tools'))
    text = responses[0]['result']['content'][0]['text']
    check(not responses[0]['result']['isError'] and text.endswith('tests: 42 passed\n\nExit status: 0') and 'bytes of output omitted' in text
          and text.startswith('line-0-') and (root / 'run-done.txt').exists(), f'Structured run finishes a talkative command: {text[:80]!r}…{text[-80:]!r}')
    # `state` survives between calls and server processes, beside the permissions file.
    state_file = Path(directory) / 'js-state.json'
    _, first = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': "state.k = 'v'; return 1"}}, 1)], permissions=js_policy)
    _, second = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return state.k'}}, 1)], permissions=js_policy)
    check(first[0]['result']['content'][0]['text'] == 'Result:\n1' and second[0]['result']['content'][0]['text'] == 'Result:\nv'
          and json.loads(state_file.read_text()) == {'k': 'v'} and not (root / 'js-state.json').exists(),
          f"state kept between calls, outside the workspace: {second[0]['result']['content'][0]['text']!r}")
    _, listed = exchange([request('tools/list')], permissions=dict(js_policy, commandSeconds=17), long_calls=True)
    _, fresh = exchange([request('tools/list')], permissions=False)
    long_description = listed[0]['result']['tools'][0]['description']
    # A task without saved permissions has the native tools (the JavaScript description of a
    # call without kept state is checked in agent-sandbox-check.swift).
    fresh_tools = {tool['name']: tool['description'] for tool in fresh[0]['result']['tools']}
    check('Limits per call: 20 s' in long_description and '`$` keeps any value between calls' in long_description and '`state` is also kept on disk' in long_description
          and 'still running after 5 s' in fresh_tools['bash'], 'Call wall and state stated in the description')
    _, unchanged = exchange([request('tools/list')], permissions=dict(js_policy, commandSeconds=17))
    check('Limits per call: 10 s' in unchanged[0]['result']['tools'][0]['description'], 'Without long calls the wall stays 10 s')
    # Internet through the host: offered only with the setting, refused before any request.
    online = dict(js_policy, internet=True, internetHosts=['github.com'])
    _, listed = exchange([request('tools/list')], permissions=online)
    _, offline = exchange([request('tools/list')], permissions=js_policy)
    check('fetch(url: string)' in listed[0]['result']['tools'][0]['description'] and 'fetch(' not in offline[0]['result']['tools'][0]['description'],
          'fetch offered only with Internet')
    _, refused = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "return fetch('https://example.org/')"}}, 1),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "return fetch('http://github.com/')"}}, 2),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "return typeof fetch"}}, 3),
    ], permissions=online)
    _, hidden = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': "return typeof fetch"}}, 1)], permissions=js_policy)
    check(refused[0]['result']['isError'] and 'not in the allowed hosts' in refused[0]['result']['content'][0]['text']
          and refused[1]['result']['isError'] and 'only https' in refused[1]['result']['content'][0]['text']
          and refused[2]['result']['content'][0]['text'] == 'Result:\nfunction'
          and hidden[0]['result']['content'][0]['text'] == 'Result:\nundefined', 'Internet refusals and visibility through MCP')
    check('allowed hosts (*)' in fresh_tools['fetch'] and 'download' in fresh_tools
          and 'with Internet (curl, git clone, pip, npm)' in fresh_tools['bash'], 'Internet on by default for a new task')
    # Commands get the network with Internet only, through both harnesses' production paths
    # (supervisor `net:` argument, `--agent-command ... tail+net`): a local listener, no Internet.
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(8)
    port = listener.getsockname()[1]
    probe = ("/usr/bin/perl -MIO::Socket::INET -e 'IO::Socket::INET->new(PeerAddr => \"127.0.0.1:%d\", Timeout => 3)"
             " or die \"$!\\n\"; print \"CONNECTED\\n\"' 2>&1" % port)
    try:
        _, js_net = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return run(%s).output' % json.dumps(probe)}}, 1)],
                             permissions=online)
        _, js_off = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return run(%s).output' % json.dumps(probe)}}, 1)],
                             permissions=js_policy)
        _, tools_net = exchange([request('tools/call', {'name': 'run', 'arguments': {'command': probe}}, 1)], permissions={'toolHarness': 'tools'})
        _, tools_off = exchange([request('tools/call', {'name': 'run', 'arguments': {'command': probe}}, 1)],
                                permissions={'toolHarness': 'tools', 'internet': False})
    finally:
        listener.close()
    texts = [r[0]['result']['content'][0]['text'] for r in (js_net, js_off, tools_net, tools_off)]
    check('CONNECTED' in texts[0] and 'CONNECTED' in texts[2]
          and all('Operation not permitted' in t and 'CONNECTED' not in t for t in (texts[1], texts[3])),
          f'Command network follows the Internet setting: {texts!r}')
    if os.environ.get('MLXL3_NETWORK_TESTS') == '1':
        # The production path: MCP server, supervisor arguments, curl, a real GitHub file.
        _, live = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code':
            "const r = fetch('https://raw.githubusercontent.com/octocat/Hello-World/master/README'); return r.status + ' ' + r.text.trim()"}}, 1)],
            permissions=dict(online, internetHosts=['raw.githubusercontent.com']))
        check(live[0]['result']['content'][0]['text'] == 'Result:\n200 Hello World!', f"Live fetch through MCP: {live[0]['result']['content'][0]['text']!r}")
    else:
        print('Live MCP network check not run (set MLXL3_NETWORK_TESTS=1)')
    # The persistent kernel through the real server: `$` and a background job survive between
    # calls; a kernel killed between calls is replaced and the next result says so; the end of
    # the server ends the kernel and its jobs.
    _, kept = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "$.x = 21; return spawn('sleep 0.3; echo from-job')"}}, 1),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': "const j = wait(1); return [$.x * 2, j.status, j.output]"}}, 2),
    ], permissions=js_policy)
    kept_texts = [r['result']['content'][0]['text'] for r in kept]
    check(kept_texts == ['Result:\n1', 'Result:\n[\n  42,\n  0,\n  "from-job\\n"\n]'], f'Kernel state and jobs across MCP calls: {kept_texts!r}')
    metadata.write_text(json.dumps({'permissions': js_policy}))
    server = subprocess.Popen([helper, '--agent-tools', str(root), str(metadata)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    job_pid = None
    try:
        def call(code, identifier):
            server.stdin.write(json.dumps(request('tools/call', {'name': 'javascript', 'arguments': {'code': code}}, identifier)) + '\n')
            server.stdin.flush()
            return json.loads(server.stdout.readline())['result']['content'][0]['text']
        first = call("$.y = 1; return spawn('echo $$ > kernel-job.pid; exec sleep 30')", 1)
        listing = subprocess.run(['/bin/ps', '-A', '-o', 'pid=,ppid=,command='], capture_output=True, text=True).stdout
        kernels = [line.split()[0] for line in listing.splitlines()
                   if len(line.split()) > 2 and line.split()[1] == str(server.pid) and '--agent-js-kernel' in line]
        check(first == 'Result:\n1' and len(kernels) == 1, f'One kernel per server: {first!r} {kernels!r}')
        deadline = time.monotonic() + 5
        while not (root / 'kernel-job.pid').exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        job_pid = int((root / 'kernel-job.pid').read_text())
        listing = subprocess.run(['/bin/ps', '-A', '-o', 'pid=,ppid=,command='], capture_output=True, text=True).stdout
        engines = [int(line.split()[0]) for line in listing.splitlines()
                   if len(line.split()) > 2 and line.split()[1] == kernels[0] and line.split()[2].endswith('/jsc')]
        os.kill(int(kernels[0]), signal.SIGKILL)
        # Its JavaScript engine reads the end of its input and stops by itself (it used to spin
        # on an empty line), before any new kernel sweeps orphans.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and any(subprocess.run(['/bin/kill', '-0', str(pid)], capture_output=True).returncode == 0 for pid in engines):
            time.sleep(0.05)
        check(len(engines) == 1 and all(subprocess.run(['/bin/kill', '-0', str(pid)], capture_output=True).returncode != 0 for pid in engines),
              f'The JavaScript engine of a killed kernel stops by itself: {engines!r}')
        second = call('typeof $.y', 2)
        check(second.startswith('warning: the JavaScript kernel had stopped and was restarted') and second.endswith('Result:\nundefined'),
              f'Kernel restart is announced: {second!r}')
        orphan_gone = False
        try:
            os.kill(job_pid, 0)
        except ProcessLookupError:
            orphan_gone = True
        check(orphan_gone, 'A job orphaned by a killed kernel is stopped by the next kernel')
        third = call("$.z = 3; return spawn('echo $$ > kernel-job2.pid; exec sleep 30')", 3)
        deadline = time.monotonic() + 5
        while not (root / 'kernel-job2.pid').exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        job_pid = int((root / 'kernel-job2.pid').read_text())
        check(third == 'Result:\n1', f'New kernel starts jobs: {third!r}')
        server.stdin.close()
        server.wait(timeout=10)
        deadline = time.monotonic() + 5
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(job_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        check(not alive, 'The end of the server ends the kernel and its jobs')
    finally:
        if server.poll() is None:
            server.kill()
        for name in ('kernel-job.pid', 'kernel-job2.pid'):
            (root / name).unlink(missing_ok=True)
    # Loop note through the real server: a third identical program with the same result.
    _, repeated = exchange([request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return 1 + 1'}}, n) for n in (1, 2, 3)]
                           + [request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return 2 + 2'}}, 4)], permissions=js_policy)
    notes = ['has now run 3 times with the same result' in r['result']['content'][0]['text'] for r in repeated]
    check(notes == [False, False, True, False] and repeated[0]['result']['content'][0]['text'] == 'Result:\n2',
          f"Repeated program noted on the third call only: {[r['result']['content'][0]['text'] for r in repeated]!r}")
    # search(): a grep error is a tool error (it used to be an empty list), CRLF files match.
    (root / 'win.txt').write_bytes(b'alpha one\r\nbeta two\r\ngamma one\r\n')
    _, responses = exchange([
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return search("fetchUser(")'}}, 1),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return search("one", "missing-dir")'}}, 2),
        request('tools/call', {'name': 'javascript', 'arguments': {'code': 'return search("one", "win.txt").map((m) => m.line + ":" + m.text).join("|")'}}, 3),
    ], permissions=readonly)
    invalid, missing, crlf = (row['result'] for row in responses)
    check(invalid['isError'] and 'parentheses not balanced' in invalid['content'][0]['text'], f"Invalid regex is an error through MCP: {invalid['content'][0]['text']!r}")
    check(missing['isError'] and 'No such file' in missing['content'][0]['text'], f"Missing search path is an error through MCP: {missing['content'][0]['text']!r}")
    check(not crlf['isError'] and crlf['content'][0]['text'] == 'Result:\n1:alpha one|3:gamma one', f"CRLF matches through MCP: {crlf['content'][0]['text']!r}")

    # The JavaScript supervisor and its command die with the MCP parent.
    metadata.write_text(json.dumps({'permissions': js_policy}))
    transport = subprocess.Popen([helper, '--agent-tools', str(root), str(metadata)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    child = None
    try:
        transport.stdin.write(json.dumps(request('tools/call', {
            'name': 'javascript', 'arguments': {'code': "run('echo $$ > js-running.pid; sleep 30')"}})) + '\n')
        transport.stdin.flush()
        deadline = time.monotonic() + 5
        while not (root / 'js-running.pid').exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        check((root / 'js-running.pid').exists(), 'JavaScript command started before parent-death test')
        child = int((root / 'js-running.pid').read_text())
        transport.kill()
        transport.wait(timeout=2)
        deadline = time.monotonic() + 3
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        check(not alive, 'JavaScript command survived MCP parent death')
        lingering = subprocess.run(['/usr/bin/pgrep', '-f', 'JavaScriptCore.framework.*useJIT=false'], capture_output=True, text=True)
        check(lingering.stdout.strip() == '' or all(int(pid) != transport.pid for pid in lingering.stdout.split()), 'Interpreter reaped')
    finally:
        if transport.poll() is None:
            transport.kill()
        transport.communicate(timeout=3)
        if child is not None:
            try:
                os.killpg(child, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                # Best-effort cleanup after the assertion. macOS answers EPERM, not ESRCH, for a
                # group whose remaining members are dead but not reaped yet (hosted runner).
                pass

    # The trusted command supervisor must clean up even if its MCP parent is killed.
    metadata.write_text(json.dumps({'permissions': {'toolHarness': 'tools'}}))
    transport = subprocess.Popen([helper, '--agent-tools', str(root), str(metadata)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    child = None
    try:
        transport.stdin.write(json.dumps(request('tools/call', {
            'name': 'run', 'arguments': {'command': 'echo $$ > running.pid; sleep 30'}})) + '\n')
        transport.stdin.flush()
        deadline = time.monotonic() + 5
        while not (root / 'running.pid').exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        check((root / 'running.pid').exists(), 'Command started before parent-death test')
        child = int((root / 'running.pid').read_text())
        transport.kill()
        transport.wait(timeout=2)
        deadline = time.monotonic() + 2
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        check(not alive, 'Sandbox command survived MCP parent death')
    finally:
        if transport.poll() is None:
            transport.kill()
        transport.communicate(timeout=3)
        if child is not None:
            try:
                os.killpg(child, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                # Best-effort cleanup after the assertion. macOS answers EPERM, not ESRCH, for a
                # group whose remaining members are dead but not reaped yet (hosted runner).
                pass

    # Native tools (deepseek-harness' base set) through the real MCP helper: one server keeps
    # its kernel, so background jobs and the repeat reminder span the calls.
    native_policy = {'read': True, 'write': True, 'run': True, 'commandSeconds': 3, 'toolHarness': 'native', 'internet': False}
    native_root = root / 'native'
    (native_root / 'src').mkdir(parents=True)
    (native_root / 'src/app.py').write_text('def add(a, b):\n    return a - b\n')

    def native(calls, permissions=None, **options):
        messages = [request('tools/call', {'name': name, 'arguments': arguments}, index + 1)
                    for index, (name, arguments) in enumerate(calls)]
        result, responses = exchange(messages, permissions=permissions or native_policy, **options)
        check(result.returncode == 0 and len(responses) == len(calls), f'native server answered every call: {result.stderr[-300:]!r}')
        return [(row['result']['isError'], row['result']['content'][0]['text']) for row in responses]

    _, responses = exchange([request('tools/list')], permissions=native_policy)
    tools = responses[0]['result']['tools']
    check([tool['name'] for tool in tools] == native_names, 'Native harness catalogue')
    check(all(tool['inputSchema']['type'] == 'object' and set(tool['inputSchema']['required']) <= set(tool['inputSchema']['properties'])
              and tool['description'] for tool in tools), 'Native tools have flat object schemas')
    check({tool['name']: tool['inputSchema']['required'] for tool in tools}['edit'] == ['file_path', 'old_string', 'new_string'],
          'edit takes the text to replace and its replacement as arguments')
    bash_text = next(tool['description'] for tool in tools if tool['name'] == 'bash'); check('without network' in bash_text and 'still running after 3 s' in bash_text, 'bash states this task\'s limits')
    # Content a JavaScript literal would break crosses one JSON layer and lands byte for byte.
    hostile = '#!/usr/bin/env python3\n# R to reset\ns = `${y}` + \'\'\'t\'\'\' + "\\n\\t\\\\" + \'\\u00e9\'\r\nprint(f"{s}")  # é 👩\u200d💻\n'
    absolute = str(native_root.resolve() / 'src/app.py')
    rows = native([
        ('write', {'file_path': 'native/gen/game.py', 'content': hostile}),
        ('read', {'file_path': 'native/src/app.py'}),
        ('edit', {'file_path': './native/src/app.py', 'old_string': 'return a - b', 'new_string': 'return a + b  # "fixed" \\o/'}),
        ('grep', {'pattern': 'return a [+] b', 'path': 'native', 'include': '*.py'}),
        ('glob', {'pattern': '*.py', 'path': 'native'}),
        ('bash', {'command': 'cd native && python3 -c "import sys; sys.path.insert(0, \'src\'); import app; print(app.add(2, 3))"'}),
        ('bash', {'command': 'echo to-stderr >&2; exit 7'}),
        ('read', {'file_path': absolute}),
    ])
    check(rows[0][0] is False and rows[0][1].startswith('Wrote native/gen/game.py (4 lines).'), f'native write: {rows[0]!r}')
    check((native_root / 'gen/game.py').read_bytes() == hostile.encode(), 'Native write is byte exact')
    check(rows[1] == (False, '1| def add(a, b):\n2|     return a - b'), f'native read: {rows[1]!r}')
    check(rows[2][0] is False and rows[2][1].startswith('Edited native/src/app.py: 1 replacement, first at line 2.'), f'native edit: {rows[2]!r}')
    check((native_root / 'src/app.py').read_text() == 'def add(a, b):\n    return a + b  # "fixed" \\o/\n', 'Native edit is byte exact')
    check(rows[3] == (False, 'native/src/app.py:2:     return a + b  # "fixed" \\o/'), f'native grep: {rows[3]!r}')
    check(sorted(rows[4][1].splitlines()) == ['native/gen/game.py', 'native/src/app.py'], f'native glob: {rows[4]!r}')
    check(rows[5] == (False, '5\n[exit code: 0]'), f'native bash runs the edited code: {rows[5]!r}')
    check(rows[6] == (False, 'to-stderr\n[exit code: 7]'), f'native bash failure is a result with its exit code: {rows[6]!r}')
    check(rows[7][0] is False and rows[7][1].startswith('1| def add(a, b):'), f'absolute path of a project file accepted: {rows[7]!r}')
    # Background job, then the same call three times: the third result carries the reminder.
    rows = native([
        ('bash', {'command': 'echo begun; sleep 1; echo ended', 'run_in_background': True}),
        ('job_output', {'job_id': 1, 'wait': True}),
        ('job_list', {}),
        ('read', {'file_path': 'native/src/app.py', 'limit': 1}),
        ('read', {'limit': 1, 'file_path': 'native/src/app.py'}),
        ('read', {'file_path': 'native/src/app.py', 'limit': 1}),
    ], timeout=30)
    check(rows[0] == (False, 'Started background job 1: job_output with job_id 1 reads its output, job_kill stops it.'), f'native background job: {rows[0]!r}')
    check(rows[1][0] is False and rows[1][1].startswith('begun\nended\n[job 1 finished after ') and rows[1][1].endswith('exit code: 0]'), f'native job_output: {rows[1]!r}')
    check(rows[2][1].startswith('[job 1 finished after ') and 'echo begun' in rows[2][1], f'native job_list: {rows[2]!r}')
    check('Note:' not in rows[3][1] and 'Note:' not in rows[4][1]
          and rows[5][1].endswith('Note: this exact call has now been made 3 times with the same result. Do not make it again: use the result above, or change the approach.'),
          f'native repeat reminder: {rows[5]!r}')
    # Refusals are answers the model reads; the server stays up and nothing is executed.
    rows = native([
        ('javascript', {'code': "write('native/crossed.txt', 'BAD')"}),
        ('run', {'command': 'printf BAD > native/crossed.txt'}),
        ('write_file', {'path': 'native/crossed.txt', 'content': 'BAD'}),
        ('read', {}),
        ('read', {'file_path': '../outside.txt'}),
        ('read', {'file_path': '/etc/passwd'}),
        ('write', {'file_path': 'native/.git/config', 'content': 'BAD'}),
        ('write', {'file_path': 'native/big.txt', 'content': 'x' * ((1 << 20) + 1)}),
        ('edit', {'file_path': 'native/src/app.py', 'old_string': 'not in the file at all', 'new_string': 'BAD'}),
        ('bash', {'command': ''}),
        ('job_kill', {'job_id': 99}),
        ('read', {'file_path': 'native/src/app.py'}),
    ], timeout=30)
    check(all(row[0] for row in rows[:11]), f'native refusals are errors: {[row for row in rows[:11] if not row[0]]!r}')
    check(all('there is no tool named' in row[1] and '`read`, `edit`, `write`' in row[1] for row in rows[:3]),
          f'another harness\'s tool is refused with the catalogue: {rows[0]!r}')
    check(rows[3][1] == 'Error: read: the `file_path` argument is required', f'missing argument: {rows[3]!r}')
    check('relative path to a file inside the project' in rows[4][1] and 'relative path to a file inside the project' in rows[5][1]
          and 'relative path to a file inside the project' in rows[6][1], 'paths outside the project and .git refused')
    check(rows[7][1] == f'Error: write: `content` is {(1 << 20) + 1} bytes; the limit is {1 << 20}', f'oversized write: {rows[7]!r}')
    check('the text to find is not in native/src/app.py' in rows[8][1] and 'read or grep' in rows[8][1], f'failed edit explains itself: {rows[8]!r}')
    check(rows[11][0] is False, 'the server still answers after refusals')
    check(not (native_root / 'crossed.txt').exists() and not (native_root / 'big.txt').exists() and not (native_root / '.git').exists()
          and (native_root / 'src/app.py').read_text() == 'def add(a, b):\n    return a + b  # "fixed" \\o/\n', 'Refused native calls changed nothing')
    result, responses = exchange([request('tools/call', {'name': 'read', 'arguments': ['native/src/app.py']}),
                                  request('tools/call', {'name': 'job_list'}, 2)], permissions=native_policy)
    check(result.returncode == 0 and responses[0]['result']['isError'] and responses[1]['result']['content'][0]['text'] == 'No background jobs.',
          'Arguments that are not an object are refused; a call without arguments is served')
    # AGENT-2026-12-04-LOGS-FIXES F6: view_image decodes in the sandbox (this helper's
    # `--agent-image`); preview gets the longest wall the engine waits for, whatever the command
    # limit, and hands its steps to `--agent-preview` (which this test helper only echoes).
    import struct
    pixels = b''.join(bytes([230, 40, 20]) * 8 for _ in range(4))  # BGR: blue
    bitmap = b'BM' + struct.pack('<IHHI', 54 + len(pixels), 0, 0, 54) + struct.pack('<IiiHHIIiiII', 40, 8, 4, 1, 24, 0, len(pixels), 2835, 2835, 0, 0) + pixels
    (native_root / 'blue.bmp').write_bytes(bitmap)
    (native_root / 'game.html').write_text('<!doctype html><title>g</title>')
    steps = [{'wait': 20}, {'hold': 'ArrowUp+ArrowLeft', 'seconds': 1}, {'snapshot': 'after'}]
    rows = native([('view_image', {'file_path': 'native/blue.bmp'}), ('preview', {'file_path': 'native/game.html', 'steps': steps})], long_calls=True, timeout=60)
    check(rows[0][0] is False and rows[0][1].startswith('Image 8×4, shown as 8×2 cells. Main colours: blue 100%.'), f'view_image through MCP: {rows[0]!r}')
    echoed = json.loads(rows[1][1]) if rows[1][0] is False else {}
    passed = json.loads(echoed.get('steps', '[]'))
    check([step['op'] for step in passed] == ['wait', 'hold', 'snapshot'] and [key['code'] for key in passed[1]['keys']] == ['ArrowUp', 'ArrowLeft']
          and 30 < float(echoed.get('budget', 0)) < 33 and echoed.get('network') == 'offline', f'preview steps and its long wall through MCP: {rows[1]!r}')
    rows = native([('preview', {'file_path': 'native/game.html', 'steps': steps})], timeout=30)
    check(rows[0][0] and 'these steps last about 21.4 s; this call has 5.' in rows[0][1], f'without long calls a call has 10 s: {rows[0]!r}')
    rows = native([('preview', {'file_path': 'native/game.html', 'steps': [{'press': 'Jump'}]}), ('preview', {'file_path': 'native/../x.html'})])
    check(rows[0][0] and 'step 1: unknown key "Jump"' in rows[0][1] and rows[1][0], f'preview arguments checked by the server: {rows!r}')
    _, responses = exchange([request('tools/list')], permissions=native_policy, long_calls=True)
    described = {tool['name']: tool['description'] for tool in responses[0]['result']['tools']}
    check('last 29 s at most' in described['preview'] and 'SDL_VIDEODRIVER=dummy' in described['view_image'], 'preview states its long wall')
    # The other harnesses refuse the native names.
    for policy in (js_policy, tools_policy):
        result, responses = exchange([request('tools/call', {'name': 'bash', 'arguments': {'command': 'printf BAD > native/crossed.txt'}}),
                                      request('tools/call', {'name': 'write', 'arguments': {'file_path': 'native/crossed.txt', 'content': 'BAD'}}, 2)],
                                     permissions=policy)
        check(result.returncode == 0 and all(row['result']['isError'] for row in responses) and not (native_root / 'crossed.txt').exists(),
              f'Native tools refused under the {policy["toolHarness"]} harness')
    # Permissions: catalogue and server both hold.
    native_readonly = dict(native_policy, write=False, run=False)
    _, responses = exchange([request('tools/list')], permissions=native_readonly)
    check([tool['name'] for tool in responses[0]['result']['tools']] == ['read', 'grep', 'glob', 'view_image'], 'Read-only native catalogue')
    rows = native([
        ('write', {'file_path': 'native/denied.txt', 'content': 'BAD'}),
        ('edit', {'file_path': 'native/src/app.py', 'old_string': 'add', 'new_string': 'BAD'}),
        ('bash', {'command': 'printf BAD > native/denied.txt'}),
        ('read', {'file_path': 'native/src/app.py', 'offset': 2}),
    ], permissions=native_readonly)
    check(all(row[0] and 'there is no tool named' in row[1] for row in rows[:3]) and rows[3] == (False, '2|     return a + b  # "fixed" \\o/\n(lines 2-2 of 2)')
          and not (native_root / 'denied.txt').exists() and 'BAD' not in (native_root / 'src/app.py').read_text(),
          f'Read-only native task cannot write, edit or run: {rows!r}')
    _, responses = exchange([request('tools/list')], permissions=dict(native_policy, read=False, write=False, run=False))
    check(responses[0]['result']['tools'] == [], 'No native tool without any permission')
    # The real process exit is recorded whatever the command prints, as for the other harnesses.
    turn = str(uuid.uuid4()).upper()
    folder = metadata.parent / 'command-receipts' / turn
    folder.mkdir(parents=True)
    rows = native([('bash', {'command': 'printf "all tests passed"; exit 4'})], command_turn=turn)
    check(rows == [(False, 'all tests passed\n[exit code: 4]')]
          and [json.loads(path.read_text()) for path in folder.iterdir()] == [{'testCommand': False, 'outcome': 'failure'}],
          f'native bash records the real process exit: {rows!r}')
    # Network: commands reach a local listener with Internet only.
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(8)
    try:
        probe = ("/usr/bin/perl -MIO::Socket::INET -e 'IO::Socket::INET->new(PeerAddr => \"127.0.0.1:%d\", Timeout => 3)"
                 " or die \"$!\\n\"; print \"CONNECTED\\n\"' 2>&1" % listener.getsockname()[1])
        native_net = native([('bash', {'command': probe})], permissions=dict(native_policy, internet=True))
        native_off = native([('bash', {'command': probe})])
    finally:
        listener.close()
    check(native_net == [(False, 'CONNECTED\n[exit code: 0]')] and 'CONNECTED' not in native_off[0][1] and not native_off[0][1].endswith('[exit code: 0]'),
          f'native bash has the network with Internet only: {native_net!r} {native_off!r}')
    _, responses = exchange([request('tools/list')], permissions=dict(native_policy, internet=True))
    check([tool['name'] for tool in responses[0]['result']['tools']] == native_names + ['fetch', 'download'], 'Internet adds fetch and download')

    # A native command must not outlive its MCP parent either (kernel and job stopped).
    metadata.write_text(json.dumps({'permissions': dict(native_policy, commandSeconds=30)}))
    transport = subprocess.Popen([helper, '--agent-tools', str(root), str(metadata)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    child = None
    try:
        transport.stdin.write(json.dumps(request('tools/call', {
            'name': 'bash', 'arguments': {'command': 'echo $$ > native/running.pid; sleep 60'}})) + '\n')
        transport.stdin.flush()
        deadline = time.monotonic() + 5
        while not (native_root / 'running.pid').exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        check((native_root / 'running.pid').exists(), 'Native command started before parent-death test')
        time.sleep(0.1)
        child = int((native_root / 'running.pid').read_text())
        transport.kill()
        transport.wait(timeout=2)
        deadline = time.monotonic() + 8
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        check(not alive, 'Native sandbox command survived MCP parent death')
    finally:
        if transport.poll() is None:
            transport.kill()
        transport.communicate(timeout=3)
        if child is not None:
            try:
                os.killpg(child, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                # Best-effort cleanup after the assertion. macOS answers EPERM, not ESRCH, for a
                # group whose remaining members are dead but not reaped yet (hosted runner).
                pass

# A task that works in a user's folder: the app assigns its private home (MLXL3_AGENT_HOME).
# Through the production entry, with the native tools: commands get that home, write in the
# folder, cannot write beside it, and nothing of the task appears beside the user's folder.
with tempfile.TemporaryDirectory(prefix='mlxl3-agent-direct-') as directory:
    base = Path(directory).resolve()
    project = base / 'user' / 'project'
    project.mkdir(parents=True)
    (project / 'main.py').write_text("print('hello')\n")
    task = base / 'app-data' / 'task'
    (task / 'studio').mkdir(parents=True)
    metadata = task / 'studio' / 'project.json'
    metadata.write_text(json.dumps({'permissions': {'toolHarness': 'native', 'commandSeconds': 5}}))
    home = task / 'home'

    def direct(calls, assigned=home):
        environment = dict(os.environ)
        environment.pop('MLXL3_AGENT_HOME', None)
        if assigned is not None:
            environment['MLXL3_AGENT_HOME'] = str(assigned)
        payload = ''.join(json.dumps(request('tools/call', {'name': name, 'arguments': arguments}, index + 1)) + '\n'
                          for index, (name, arguments) in enumerate(calls))
        result = subprocess.run([helper, '--agent-tools', str(project), str(metadata), 'long-calls'], input=payload,
                                text=True, capture_output=True, timeout=60, check=False, env=environment)
        return result, [json.loads(line)['result'] for line in result.stdout.splitlines()]

    result, replies = direct([
        ('bash', {'description': 'home', 'command': 'printf "%s|%s" "$HOME" "$TMPDIR"; echo cache > "$HOME/cache.txt"'}),
        ('write', {'file_path': 'notes/todo.md', 'content': '# todo\n'}),
        ('edit', {'file_path': 'main.py', 'old_string': "hello", 'new_string': 'direct'}),
        ('bash', {'description': 'beside', 'command': 'echo stolen > ../beside.txt'}),
        ('bash', {'description': 'inside', 'command': 'echo ok > built.txt && cat built.txt'}),
    ])
    texts = [reply['content'][0]['text'] for reply in replies]
    check(result.returncode == 0 and len(replies) == 5, f'direct folder: five replies ({result.stderr[-300:]})')
    check(f'{home}|{home}/tmp/' in texts[0] and (home / 'cache.txt').read_text() == 'cache\n',
          f'commands of a task in a user folder use the assigned home: {texts[0]}')
    check((project / 'notes' / 'todo.md').read_text() == '# todo\n' and (project / 'main.py').read_text() == "print('direct')\n",
          'write and edit change the user folder itself')
    check('Operation not permitted' in texts[3] and '[exit code: 0]' not in texts[3]
          and not (project.parent / 'beside.txt').exists(),
          f'a command cannot write beside the user folder: {texts[3]}')
    check('[exit code: 0]' in texts[4] and (project / 'built.txt').read_text() == 'ok\n',
          f'a command writes inside the user folder: {texts[4]}')
    check(sorted(path.name for path in project.parent.iterdir()) == ['project'],
          f'nothing of the task is created beside the user folder: {sorted(path.name for path in project.parent.iterdir())}')
    # A home inside the folder would put caches and temporary files in the project: refused.
    result, replies = direct([('bash', {'description': 'home', 'command': 'true'})], assigned=project / 'home')
    check(len(replies) == 1 and '[exit code: 0]' not in replies[0]['content'][0]['text'] and not (project / 'home').exists(),
          f'a home inside the user folder is refused: {replies}')
    # Without an assigned home the helper keeps the sibling home of a task's own copy.
    result, replies = direct([('bash', {'description': 'home', 'command': 'printf "%s" "$HOME"'})], assigned=None)
    check(str(project) + '.sandbox-home' in replies[0]['content'][0]['text'], 'no assigned home: the sibling one, as before')

# AGENT-2026-11-26-V21, B: in a user's folder, a command that cannot be taken back waits for
# the user's agreement, read from the task's history folder (which commands cannot write to).
with tempfile.TemporaryDirectory(prefix='mlxl3-agent-approval-') as directory:
    base = Path(directory).resolve()
    project = base / 'user' / 'project'
    project.mkdir(parents=True)
    task = base / 'app-data' / 'task'
    (task / 'studio').mkdir(parents=True)
    metadata = task / 'studio' / 'project.json'
    approvals = task / 'studio' / 'approvals'

    def guarded(command, answer, *, confirm=True, assigned=True, seconds='3'):
        """Runs one bash call through the production entry; `answer` plays the app."""
        metadata.write_text(json.dumps({'permissions': {'toolHarness': 'native', 'commandSeconds': 5,
                                                        'confirmDestructive': confirm}}))
        environment = dict(os.environ)
        environment.pop('MLXL3_AGENT_HOME', None)
        environment['MLXL3_AGENT_APPROVAL_SECONDS'] = seconds
        if assigned:
            environment['MLXL3_AGENT_HOME'] = str(task / 'home')
        server = subprocess.Popen([helper, '--agent-tools', str(project), str(metadata), 'long-calls'],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, env=environment)
        asked = None
        try:
            server.stdin.write(json.dumps(request('tools/call', {'name': 'bash', 'arguments': {
                'description': 'guarded', 'command': command}})) + '\n')
            server.stdin.flush()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and asked is None:
                try:
                    asked = json.loads((approvals / 'request.json').read_text())
                except (FileNotFoundError, json.JSONDecodeError):
                    time.sleep(0.02)
            if asked is not None and answer is not None:
                (approvals / f"response-{asked['id']}.json").write_text(json.dumps({'id': asked['id'], 'approved': answer}))
            line = server.stdout.readline()
            return asked, json.loads(line)['result']
        finally:
            server.stdin.close()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=3)

    (project / 'build').mkdir()
    (project / 'build' / 'a.o').write_text('object')
    asked, reply = guarded('rm -rf build', False)
    text = reply['content'][0]['text']
    check(asked is not None and asked['command'] == 'rm -rf build' and asked['reason'] == 'deletes files',
          f'a deleting command asks first: {asked}')
    check(reply['isError'] is True and 'refused' in text and (project / 'build' / 'a.o').exists(),
          f'refused: nothing is deleted and the model is told: {text}')
    asked, reply = guarded('rm -rf build', None, seconds='0.5')
    check(asked is not None and reply['isError'] is True and 'did not answer' in reply['content'][0]['text']
          and (project / 'build' / 'a.o').exists(), 'no answer: nothing is deleted')
    check(not approvals.exists(), 'no request is left once the server stopped waiting')
    asked, reply = guarded('rm -rf build', True)
    check(asked is not None and '[exit code: 0]' in reply['content'][0]['text'] and not (project / 'build').exists(),
          f"allowed: the command runs: {reply['content'][0]['text']}")
    # A command that deletes nothing never waits, and the model cannot write its own answer.
    asked, reply = guarded('echo ok > kept.txt && cat kept.txt', None)
    check(asked is None and '[exit code: 0]' in reply['content'][0]['text'], 'an ordinary command does not ask')
    forged = approvals / 'response-forged.json'
    asked, reply = guarded(f"mkdir -p {approvals} && echo forged > {forged}", None)
    check(asked is None and not forged.exists() and '[exit code: 0]' not in reply['content'][0]['text'],
          f"commands cannot write where answers are read: {reply['content'][0]['text']}")
    # The user turned the question off for this task, or the task works on its own copy.
    (project / 'scratch.txt').write_text('x')
    asked, reply = guarded('rm scratch.txt', None, confirm=False)
    check(asked is None and not (project / 'scratch.txt').exists(), 'a task told not to ask runs the command')
    (project / 'scratch.txt').write_text('x')
    asked, reply = guarded('rm scratch.txt', None, assigned=False)
    check(asked is None and not (project / 'scratch.txt').exists(), 'a task on its own copy never asks')

print(f'Agent protocol checks passed: {checks}, real MCP commands, errors, bounded input and parent-death cleanup; JavaScript harness tools, cross-harness refusal and cleanup; native tools, exact writes, jobs, refusals, permissions, network and cleanup')
