"""Read-only B2 adapter. Recover omitted deterministic inputs, never expected outputs."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

scripts = Path(sys.argv[1])
sys.path.insert(0, str(scripts))
from adr070_oracle.common import Weights, summary


torch.set_num_threads(1)
seal = (scripts / 'fixtures/adr070-oracle.json').read_bytes()
if hashlib.sha256(seal).hexdigest() != '2572026ebe118a6e51cc0bb32fcd5ee9f3352e68856a4336809550f251c76078':
    raise ValueError('unrecognized B2 seal')
expected = json.loads(seal)['digests']


def emit(key, x):
    data = np.ascontiguousarray(x, dtype='<f4')
    sys.stdout.buffer.write(struct.pack('<II', len(key), data.size))
    sys.stdout.buffer.write(key.encode('ascii'))
    sys.stdout.buffer.write(data)


with np.load(sys.argv[2], allow_pickle=False) as tape:
    for p in (11, 20):
        root = f'real{p}'
        fields = {k: tape[k] for k in tape.files if k.startswith(root + '/')}
        if summary(fields) != {root: expected[root]}:
            raise ValueError(f'{root}: B2 real-layer digest mismatch')
        for k, v in fields.items():
            if '/moe/' not in k:
                emit(k, v)
        w = Weights(f'physical{p}')
        prefix = Weights(f'prefix{p}')
        streams = 3 if p == 11 else 1

        def put(name, x):
            emit(root + '/' + name, x)

        put('completed', prefix('blocks', 2 if p == 11 else 4, 2304, scale=1))
        kv = prefix('kv', 3, 2, 8, 128, scale=1)
        put('prior_k', kv[:, 0])
        put('prior_v', kv[:, 1])
        put('attn_query', w('attn_query', streams, 2304, f32=True, scale=1))
        put('mlp_query', w('mlp_query', 2304, f32=True, scale=1))
        put('norm', torch.stack([w(f'norm{i}', 2304, base=1, scale=.1) for i in range(streams)]))
        put('post_norm', w('post_norm', 2304, base=1, scale=.1))
        if p == 11:
            put('message_query', w('message_query', 4, 2304, f32=True, scale=1))
            put('down', torch.stack([w(f'gate{i}.down', 64, 4608) for i in range(4)]))
            put('forget_gain', torch.stack([w(f'gate{i}.{name}', 2304, 64)
                                            for i in range(4) for name in ('forget', 'gain')]))
        q, k, v = torch.from_numpy(fields[root + '/attention_inputs'])
        put('raw_q', w.linear('q', q, 3072, rounded=False))
        put('raw_rel', w.linear('rel', q, 384, rounded=False))
        put('qs', w('qs', 24, 128, base=1))
        put('rs', w('rs', 24, 16, base=1))
        put('profiles', w('profiles', 16, 1024, scale=.25))
        put('out_gate', w.linear('out_gate', q, 3072, rounded=False))
        for name, x in [('k', k), ('v', v)]:
            put(name + '_taps', w(name + '.taps', 4, 1024, scale=.3))
            if p == 11:
                put(name + '_dyn', w.linear(name + '.dynamic', x, 32, rounded=False))
        for key in ('attn_conv', 'mlp_conv'):
            put(key, w(key, 4, 2304, scale=.3))
