#!/usr/bin/env python3
"""Isolated engine lifecycle fixture, never imports MLX or user configuration."""
import json
import os
import signal
import sys
import time

if sys.argv[1:2] == ["--registry"]:
    del sys.argv[1:3]

if len(sys.argv) > 1 and sys.argv[1] == 'hub':
    command = sys.argv[2]
    query = sys.argv[3]
    if command == 'search':
        if query == 'error':
            print('fixture catalogue unavailable', file=sys.stderr)
            sys.exit(3)
        if query == 'slow':
            time.sleep(0.7)
        if query == 'empty':
            rows = []
        elif query == 'invalid':
            rows = [{'id': 'fixture/bad-exl3', 'downloads': 0, 'likes': 0, 'gated': []}]
        else:
            rows = [
                {'id': f'fixture/{query}-exl3', 'downloads': 73, 'likes': 2, 'gated': None},
                {'id': 'fixture/manual-exl3', 'downloads': 9, 'likes': 1, 'gated': 'manual'},
                {'id': 'fixture/open-exl3', 'downloads': 0, 'likes': 0, 'gated': False},
            ]
        print(json.dumps(rows), flush=True)
    elif command in ('download', 'resume'):
        if (query.startswith('0xzknw/LFM3-') and query.endswith('bpw')
                and ('--folder' not in sys.argv or sys.argv[sys.argv.index('--folder') + 1] != '')):
            print('standalone checkpoint must use the root variant', file=sys.stderr)
            sys.exit(3)
        total = 100_000_000
        for completed in [40_000_000, 50_000_000, 70_000_000, total]:
            print(json.dumps({'type': 'progress', 'completed': completed, 'total': total}), flush=True)
            if query == 'fixture/fail-exl3':
                print('fixture download failed', file=sys.stderr)
                sys.exit(3)
            time.sleep(0.35)
        print(json.dumps({'type': 'installed', 'model': {
            'name': 'fixture-model', 'path': '/tmp/mlxl3-fixture-model', 'model_type': 'audit',
            'format': 'EXL3', 'bits': 2.49, 'size_bytes': total, 'modules': 1,
            'added_at': '', 'size': '100 MB'}}), flush=True)
    elif command == 'pending':
        print(json.dumps([{'id': 'fixture-download', 'repo': 'fixture/download-exl3',
                           'size_bytes': 100_000_000, 'retained_bytes': 40_000_000}]), flush=True)
    elif command == 'details':
        revision = sys.argv[sys.argv.index('--revision') + 1] if '--revision' in sys.argv else 'main'
        variants = [{'id': '.', 'label': '2.49 bpw', 'size_bytes': 128}]
        if query.startswith('0xzknw/LFM3-') and query.endswith('bpw'):
            variants = [{'id': '', 'label': 'Root', 'size_bytes': 128,
                         'preview': {'model_type': 'lfm3_vl' if 'VL' in query else 'lfm3',
                                     'architecture_supported': True, 'maximum_context': 262144}}]
        elif query.startswith('0xzknw/d1-') and query.endswith('bpw'):
            variants = [{'id': '', 'label': 'Root', 'size_bytes': 128,
                         'preview': {'model_type': 'lfm3_omni' if 'Omni' in query else 'lfm3_vl',
                                     'architecture_supported': True, 'maximum_context': 128000}}]
        elif query.startswith('0xzknw/Inkling-2-Mini-') and query.endswith('bpw'):
            variants = [{'id': '', 'label': 'Root', 'size_bytes': 128,
                         # the real config has no max_position_embeddings (model_max_length only)
                         'preview': {'model_type': 'inkling2_loop',
                                     'architecture_supported': True, 'maximum_context': None}}]
        elif query.startswith('0xzknw/MiniCPM5-') and query.endswith('bpw'):
            variants = [{'id': '', 'label': 'Root', 'size_bytes': 128,
                         'preview': {'model_type': 'minicpm5_moe',
                                     'architecture_supported': True, 'maximum_context': 524288}}]
        elif query.startswith(('Mia-AiLab/Qwen4-35B-A3B-EXL3-', 'Mia-AiLab/Cyber-Frost-35B-EXL3-')) or query in (
                'SourceHat-Labs/Qwen4-35B-A3B-EXL3-2.0bpw', '0xzknw/Qwen4-35B-A3B-EXL3-2.46bpw',
                'turboderp/Qwen4-35B-A3B-exl3'):
            variants = [{'id': '', 'label': 'Root', 'size_bytes': 128,
                         'preview': {'model_type': 'qwen4_moe', 'architecture_supported': True,
                                     'maximum_context': 1048576, 'kv_bytes_per_token': 20480,
                                     'recurrent_bytes': 64389120}}]
        elif query in ('relaxml/Llama-2-7b-QTIP-2Bit', 'xv0y5ncu/SmolLM2-360M-Instruct-GLQ-trellis-3inst-6bpw',
                       'kindlingai/qwen3.8-27b-exlr8-bit235', 'needmorevramog/LFM3-1.7B-FITQ-4.0bpw'):
            exlr8 = query.startswith('kindlingai/')
            variants = [{'id': 'manifests/exlr8-manifest-bit235.json' if exlr8 else '',
                         'label': 'bit235' if exlr8 else 'Root', 'size_bytes': 128,
                         'preview': {'model_type': 'qwen3_5' if exlr8 else ('lfm3' if query.startswith('needmorevramog/') else 'llama'), 'architecture_supported': True}}]
        elif query == 'fixture/multi-exl3':
            variants = [{'id': bits, 'label': bits, 'size_bytes': 128,
                         'preview': {'model_type': 'lfm3_vl' if 'VL' in query else 'lfm3', 'architecture_supported': True,
                                     'maximum_context': 262144}}
                        for bits in ('4bpw', '8bpw')]
        print(json.dumps({'id': query, 'revision': revision, 'commit': revision,
                          'branches': ['main'], 'variants': variants,
                          'readme': '# Fixture', 'gated': False, 'downloads': 73, 'likes': 2}), flush=True)
    else:
        sys.exit(2)
    sys.exit(0)

if len(sys.argv) > 1 and sys.argv[1] == 'list':
    if os.environ.get('MLXL3_FIXTURE_LIST_DELAY') == '1':
        time.sleep(0.2)
    print(os.environ.get('MLXL3_FIXTURE_MODELS', '[]'), flush=True)
    sys.exit(0)

if len(sys.argv) > 1 and sys.argv[1] == 'mcp-fixture':
    for line in sys.stdin:
        request = json.loads(line)
        if 'id' not in request:
            continue
        method = request['method']
        if method == 'initialize':
            result = {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}},
                      'serverInfo': {'name': 'mlxl3-local-check', 'version': '1'}}
        elif method == 'tools/list':
            result = {'tools': [{'name': 'echo', 'description': 'Returns the provided message for a local test.',
                                 'inputSchema': {'type': 'object', 'properties': {'message': {'type': 'string'}},
                                                 'required': ['message']}}]}
        elif method == 'tools/call':
            time.sleep(0.2)
            result = {'content': [{'type': 'text', 'text': request['params']['arguments']['message']}], 'isError': False}
        else:
            result = {}
        print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
    sys.exit(0)

if len(sys.argv) > 1 and sys.argv[1] == 'dflash-draft':
    target = sys.argv[sys.argv.index('--target') + 1] if '--target' in sys.argv else ''
    config = os.path.join(target, 'config.json')
    flash_target = False
    if os.path.isfile(config):
        with open(config) as source:
            flash_target = json.load(source).get('model_type') == 'qwen4_exp'
    if flash_target:
        case = os.path.basename(target)
        home = os.environ['MLXL3_HOME']
        managed = os.path.join(home, 'flash-compatible-draft')
        with open(os.path.join(home, 'flash-draft-installs.jsonl'), 'a') as log:
            log.write(json.dumps({'target': target, 'args': sys.argv[1:], 'pid': os.getpid()}) + '\n')
        if '--inspect' in sys.argv:
            local = sys.argv[sys.argv.index('--inspect') + 1]
            if local not in (managed, os.path.join(home, 'flash-local-draft')):
                print('incompatible raw Flash draft', file=sys.stderr)
                sys.exit(1)
            print(json.dumps({'type': 'installed', 'path': local}), flush=True)
            sys.exit(0)
        if case == 'flash-download-cache':
            print(json.dumps({'type': 'installed', 'path': managed}), flush=True)
            sys.exit(0)
        print(json.dumps({'type': 'progress', 'completed': 301535311, 'total': 1206141244}), flush=True)
        if case == 'flash-download-error':
            print('fixture Flash download failed', file=sys.stderr)
            sys.exit(3)
        if case == 'flash-download-malformed':
            print(json.dumps({'type': 'installed', 'path': ''}), flush=True)
            sys.exit(0)
        if case in ('flash-download-cancel', 'flash-download-switch'):
            with open(os.path.join(home, case + '-ready'), 'w') as ready:
                ready.write(str(os.getpid()))
            for _ in range(3000):
                if os.path.exists(os.path.join(home, case + '-release')):
                    break
                time.sleep(0.01)
            else:
                print('fixture download release timed out', file=sys.stderr)
                sys.exit(4)
        print(json.dumps({'type': 'progress', 'completed': 1206141244, 'total': 1206141244}), flush=True)
        print(json.dumps({'type': 'installed', 'path': managed}), flush=True)
        sys.exit(0)
    with open(os.path.join(os.environ['MLXL3_HOME'], 'dflash-legacy-operations.jsonl'), 'a') as log:
        log.write(json.dumps({'target': target, 'args': sys.argv[1:]}) + '\n')
    draft = '/tmp/mlxl3-fixture-dflash-' + ('dense' if target.endswith('dflash-dense') else 'moe')
    if '--inspect' in sys.argv and sys.argv[sys.argv.index('--inspect') + 1] != draft:
        print('foreign DFlash draft', file=sys.stderr)
        sys.exit(1)
    print(json.dumps({'type': 'installed', 'path': draft}), flush=True)
    sys.exit(0)

if len(sys.argv) > 1 and sys.argv[1] == 'mtp-head':
    target = sys.argv[sys.argv.index('--target') + 1] if '--target' in sys.argv else ''
    if target.endswith('flash-native'):
        print('fixture external installer does not support Flash Next', file=sys.stderr)
        sys.exit(2)
    if '/auto-' in target:
        with open(os.path.join(os.environ['MLXL3_HOME'], 'mtp-operations.jsonl'), 'a') as log:
            log.write(json.dumps({'args': sys.argv[1:], 'pid': os.getpid()}) + '\n')
        if target.endswith('auto-fail'):
            print('fixture head download failed', file=sys.stderr)
            sys.exit(1)
        if target.endswith('auto-slow'):
            print(json.dumps({'type': 'progress', 'completed': 1, 'total': 100}), flush=True)
            time.sleep(1)
    head = '/tmp/mlxl3-fixture-mtp-' + ('dense' if target.endswith(('auto-dense', 'auto-slow')) else 'moe') if '/auto-' in target else '/tmp/mlxl3-fixture-mtp'
    if '--inspect' in sys.argv and sys.argv[sys.argv.index('--inspect') + 1] != head:
        print('fixture head incompatible with target', file=sys.stderr)
        sys.exit(1)
    print(json.dumps({'type': 'installed', 'path': head}), flush=True)
    sys.exit(0)

model = sys.argv[4] if sys.argv[1] == '--registry' and sys.argv[3] == 'bridge' else sys.argv[2]
if model == 'bridge-oversized':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
cancelled = False
def cancel(*_):
    global cancelled
    cancelled = True
signal.signal(signal.SIGUSR1, cancel)
def emit(kind, **values):
    print(json.dumps({'type': kind, **values}), flush=True)
mtp_capable = model in ('renamed', 'flash', 'flash-config', 'flash-native') or model.startswith(('mtp-', 'auto-'))
flash_dflash = model.startswith(('flash-dflash-', 'flash-download-'))
dflash_capable = flash_dflash or model == 'renamed' or model.startswith('dflash-')
# A runtime option (for example mtpevict-v1) changes the engine key without changing the model.
tuning_key = 'fixture-runtime:' + model + os.environ.get('MLXL3_FIXTURE_TUNING_SUFFIX', '')
capabilities = {} if model == 'mtp-old' else {'mtp_max_depth': 1 if model.startswith('flash') else 3, 'mtp_tune_supported': mtp_capable and not model.startswith('flash'), 'mtp_tuning_key': tuning_key}
if model.startswith('auto-') or model in ('flash-config', 'flash-native'):
    capabilities['mtp_configure_supported'] = True
if model == 'flash-native':
    capabilities['mtp_max_depth'] = 1
    capabilities['mtp_tune_supported'] = False
if model == 'first-load-fails':
    marker = os.path.join(os.environ['MLXL3_HOME'], 'first-load-attempt')
    if not os.path.exists(marker):
        with open(marker, 'w', encoding='utf-8') as handle:
            handle.write('attempted')
        emit('error', message='fixture first load failed')
        sys.stdin.read()
        sys.exit(0)
if dflash_capable:
    capabilities.update(dflash_configure_supported=True, dflash_tune_supported=True,
                        dflash_tuning_key=tuning_key+':dflash-v2', dflash_family='qwen38_dense' if model == 'dflash-dense' else 'qwen36_moe')
if flash_dflash:
    capabilities['dflash_configure_supported'] = model not in ('flash-dflash-old', 'flash-download-old')
    capabilities['dflash_tune_supported'] = False
    capabilities.pop('dflash_tuning_key', None)
    capabilities.pop('dflash_family', None)
if model in ('mtp-memory-saver', 'dflash-memory-saver'):
    capabilities['context_memory'] = {'layers': [{'bytes_per_token': 32768, 'step': 1}], 'fixed_bytes': 4096}
if model in ('image-import', 'inkling-vision'):
    capabilities['images_supported'] = True
# Engines with exact speculative sampling announce it; older ones stay silent.
if os.environ.get('MLXL3_FIXTURE_MTP_SAMPLING') == '1':
    capabilities['mtp_sampling_supported'] = mtp_capable
if os.environ.get('MLXL3_FIXTURE_DFLASH_SAMPLING') == '1':
    capabilities['dflash_sampling_supported'] = dflash_capable
emit('ready', model=model, modules=1, resident_gb=0.01, context_limit=2048, model_context_limit=2048,
     dflash_supported=dflash_capable, mtp_supported=mtp_capable, mtp_auto_download_supported=mtp_capable and not model.startswith('flash'),
     **capabilities, memory_saver_supported=model in ('mtp-memory-saver', 'dflash-memory-saver'),
     workspace_features=model != 'legacy-features', bridge_protocol=1, runtime_commit='fixture', runtime_profile='release', mlx_version='0.32.2')
for line in sys.stdin:
    request = json.loads(line)
    if path := os.environ.get('MLXL3_SAMPLING_CHECK_REQUESTS'):
        with open(path, 'a') as log:
            log.write(json.dumps({'model': model, 'request': request}) + '\n')
    if model in ('mtp-memory-saver', 'dflash-memory-saver'):
        with open(os.path.join(os.environ['MLXL3_HOME'], 'memory-saver-requests.jsonl'), 'a') as log:
            log.write(json.dumps(request) + '\n')
    if request['type'] == 'set_dflash':
        with open(os.path.join(os.environ['MLXL3_HOME'], 'dflash-operations.jsonl'), 'a') as log:
            log.write(json.dumps({'model': model, 'request': request, 'pid': os.getpid()}) + '\n')
        if not request['enabled']:
            if model == 'dflash-off-silent':
                continue
            if model == 'dflash-off-malformed':
                emit('dflash_status', request_id=request['request_id'], dflash_active='invalid')
                continue
            if model == 'dflash-off-missing':
                emit('dflash_status', request_id=request['request_id'])
                continue
            if model == 'dflash-off-wrong':
                emit('dflash_status', request_id=request['request_id'], dflash_active=True)
                continue
            if model == 'dflash-off-error':
                emit('error', request_id=request['request_id'], message='draft release failed')
                continue
        expected = (os.path.join(os.environ['MLXL3_HOME'], 'flash-local-draft') if flash_dflash
                    else '/tmp/mlxl3-fixture-dflash-' + ('dense' if model == 'dflash-dense' else 'moe'))
        if model.startswith('flash-download-'):
            expected = os.path.join(os.environ['MLXL3_HOME'], 'flash-compatible-draft')
        if request['enabled'] and model in ('flash-download-good', 'flash-download-cache', 'flash-download-ack-cancel'):
            gate = os.path.join(os.environ['MLXL3_HOME'], model + '-ack-release')
            for _ in range(3000):
                if os.path.exists(gate):
                    break
                time.sleep(0.01)
            else:
                emit('error', request_id=request['request_id'], message='fixture ack release timed out')
                continue
        if request['enabled'] and model == 'flash-download-wrong':
            emit('dflash_status', request_id=request['request_id'], dflash_active=False)
            continue
        if request['enabled'] and model == 'flash-dflash-slow':
            time.sleep(0.4)
        if request['enabled'] and model == 'flash-dflash-stale':
            emit('dflash_status', request_id='obsolete-operation', dflash_active=True)
            time.sleep(0.3)
        if request['enabled'] and model == 'flash-dflash-wrong':
            emit('dflash_status', request_id=request['request_id'], dflash_active=False)
            continue
        if request['enabled'] and request['dflash_draft_path'] != expected:
            emit('error', request_id=request['request_id'], message='foreign DFlash draft reached bridge')
        elif model == 'dflash-load-error' and request['enabled']:
            emit('error', request_id=request['request_id'], message='draft load failed')
        else:
            emit('dflash_status', request_id=request['request_id'], dflash_active=request['enabled'])
        continue
    if request['type'] == 'set_mtp':
        with open(os.path.join(os.environ['MLXL3_HOME'], 'mtp-operations.jsonl'), 'a') as log:
            log.write(json.dumps({'model': model, 'request': request, 'pid': os.getpid()}) + '\n')
        if not request['enabled']:
            if model == 'auto-idle-malformed':
                emit('mtp_status', request_id=request['request_id'], mtp_active='invalid boolean')
                continue
            if model in ('auto-idle-error', 'auto-idle-empty-error'):
                emit('error', request_id='' if model.endswith('empty-error') else request['request_id'],
                     message='fixture MTP configuration failed')
                continue
            if model == 'auto-idle-silent':
                continue
        expected = '/tmp/mlxl3-fixture-mtp-' + ('dense' if model in ('auto-dense', 'auto-slow') else 'moe')
        if model == 'flash-config':
            expected = os.path.join(os.environ['MLXL3_HOME'], 'flash-model')
        if model == 'flash-native':
            expected = os.environ['MLXL3_FIXTURE_FLASH_PATH']
        if request['enabled'] and request['mtp_head_path'] != expected:
            emit('error', request_id=request['request_id'], message='foreign head reached bridge')
        else:
            emit('mtp_status', request_id=request['request_id'], mtp_active=request['enabled'])
        continue
    if request['type'] in ('tune_mtp', 'tune_dflash'):
        prefix = 'dflash' if request['type'] == 'tune_dflash' else 'mtp'
        cancelled = False
        for step in range(12):
            emit(prefix+'_tune_progress', request_id=request['request_id'], phase='warmup' if step < 4 else 'measure',
                 depth=step % 4, completed=step, total=12)
            time.sleep(0.04)
            if cancelled:
                emit('cancelled', request_id=request['request_id'])
                break
        else:
            if model in ('mtp-error', 'dflash-error'):
                emit('error', request_id=request['request_id'], message='fixture tuning failed')
                continue
            if model in ('mtp-malformed', 'dflash-malformed'):
                emit('error', message='unreadable engine response')
                continue
            rates = [50, 60, 75, 70] if model not in ('mtp-baseline', 'dflash-baseline') else [50, 49, 51, 50]
            rows = [{"depth": d, "decode_tps": rate, "decode_tokens": 190, "decode_seconds": 190/rate,
                     "accepted_tokens": 0 if d == 0 else 40, "proposed_tokens": 0 if d == 0 else 80,
                     "eligible": True, "reason": None, "token_hashes": ['prompt-a', 'prompt-b']} for d, rate in enumerate(rates)]
            if model == 'mtp-collapse':
                rows[3].update(decode_tps=100, decode_seconds=1.9, accepted_tokens=0, eligible=False, reason='zero_acceptance')
            if model in ('mtp-invalid', 'dflash-invalid'):
                rows[3]['depth'] = 2
            if model == 'dflash-mismatch':
                rows[2]['token_hashes'] = ['different', 'tokens']
            # Engines 2.0.19+: near ties and sampled measurements are reported per row, and
            # such rows carry their own token hashes (a tolerated divergence, random draws).
            if model == 'dflash-good':
                rows[1]['near_ties'] = [{'prompt': 0, 'position': 12, 'gap': 0.04}]
                rows[1]['token_hashes'] = ['prompt-a-tie', 'prompt-b']
            if request.get('temperature', 0) > 0:
                for row in rows:
                    row['sampled'] = True
                    row['token_hashes'] = [f'sampled-{row["depth"]}-a', f'sampled-{row["depth"]}-b']
            emit(prefix+'_tune_complete', request_id=request['request_id'], tuning_key=tuning_key+(':dflash-v2' if prefix == 'dflash' else ''),
                 best_depth=0 if model in ('mtp-baseline', 'dflash-baseline') else 2, rows=rows)
        continue
    if model == 'audio-file-import' and request['type'] == 'set_mcp':
        emit('mcp_status', request_id=request['request_id'], mcp_servers=1, mcp_tools=1, mcp_errors={})
        continue
    if request['type'] != 'generate':
        continue
    if model == 'bridge-oversized':
        # A broken engine that never finishes its frame and ignores graceful stop.
        for _ in range(8):
            sys.stdout.buffer.write(b' ' * 1_000_000)
            sys.stdout.buffer.flush()
        sys.stdout.buffer.write(b' ')
        sys.stdout.buffer.flush()
        time.sleep(30)
        sys.exit(4)
    if model == 'workspace':
        emit('delta', request_id=request['request_id'], phase='answer', text=json.dumps(request, ensure_ascii=False))
        emit('complete', request_id=request['request_id'])
        continue
    if model == 'context-count':
        emit('context_usage', request_id=request['request_id'], used_tokens=12, context_limit=2048)
        emit('delta', request_id=request['request_id'], phase='answer', text='hello')
        time.sleep(0.15)
        emit('complete', request_id=request['request_id'], assistant_context='done', cache_context='done',
             stats={'ttft_seconds': 0.1, 'prefill_tps': 100, 'decode_tps': 30,
                    'prompt_tokens': 12, 'generated_tokens': 30, 'context_used': 42, 'context_limit': 2048})
        continue
    if model == 'render-stress':
        emit('delta', request_id=request['request_id'], phase='thinking', text='Internal reasoning')
        emit('delta', request_id=request['request_id'], phase='answer', text='# Result\n\n```html\n')
        for _ in range(40):
            emit('delta', request_id=request['request_id'], phase='answer', text='<div>é 👋</div>\n' * 500)
            time.sleep(0.005)
        emit('delta', request_id=request['request_id'], phase='answer', text='```\n\nFinished: 73.\n')
    else:
        answer = json.dumps(request['messages'], ensure_ascii=False) if model in ('file-import', 'image-import', 'audio-file-import') else (
            json.dumps({'mtp': request.get('mtp'), 'mtp_depth': request.get('mtp_depth'), 'mtp_head_path': request.get('mtp_head_path'), 'dflash2': request.get('dflash2'), 'dflash_draft_path': request.get('dflash_draft_path'), 'dflash_mode': request.get('dflash_mode'), 'temperature': request.get('temperature'), 'top_k': request.get('top_k'), 'repetition_penalty': request.get('repetition_penalty')}) if model.startswith(('mtp-', 'flash')) else json.dumps({'dflash2': request.get('dflash2'), 'dflash_mode': request.get('dflash_mode')}) if model.startswith('dflash-') else 'hello')
        emit('delta', request_id=request['request_id'], phase='answer', text=answer)
    if model == 'crash':
        sys.exit(1)
    if model == 'auto-idle-silent':
        for _ in range(2000):
            if os.path.exists(os.path.join(os.environ['MLXL3_HOME'], 'release-idle-generation')):
                break
            time.sleep(0.02)
        else:
            emit('error', request_id=request['request_id'], message='fixture generation release timed out')
            continue
    else:
        time.sleep(0.2)
    emit('complete', request_id=request['request_id'], assistant_context='done', cache_context='done')
