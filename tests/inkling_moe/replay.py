"""Reconstruct only input weights; read all expected sites from the sealed B2 tape."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

scripts = Path(sys.argv[1])
sys.path.insert(0, str(scripts))
from adr070_oracle.common import Weights, seeded, summary
from adr070_oracle.quant import wire40


torch.set_num_threads(1)
seal = (scripts / 'fixtures/adr070-oracle.json').read_bytes()
if hashlib.sha256(seal).hexdigest() != '2572026ebe118a6e51cc0bb32fcd5ee9f3352e68856a4336809550f251c76078':
    raise ValueError('unrecognized B2 seal')
expected = json.loads(seal)['digests']


def packed(name, cols, nv):
    # Same keyed input draws as the real-width synthetic checkpoint. Only hit
    # experts materialize; the caller supplies 5/512 as the separate NV factor.
    rng = seeded(name)
    if nv:
        pairs = rng.integers(256, size=(2304, cols // 2), dtype=np.uint8)
        scales = rng.integers(42, 58, size=(2304, cols // 16), dtype=np.uint8)
        return wire40(pairs, scales)
    codes = rng.integers(30, 62, size=(2304, cols), dtype=np.uint8)
    codes |= rng.integers(2, size=codes.shape, dtype=np.uint8) << 7
    scales = rng.integers(122, 125, size=(2304, cols // 32), dtype=np.uint8)
    return np.concatenate((scales[..., None], codes.reshape(2304, -1, 32)), axis=-1)


def emit(x, dtype='<f4'):
    sys.stdout.buffer.write(np.ascontiguousarray(x, dtype=dtype))


p = int(sys.argv[3])
if p not in (11, 20):
    raise ValueError('expected a sealed real-width physical layer')
nv = p == 11
root = f'real{p}'
with np.load(sys.argv[2], allow_pickle=False) as tape:
    fields = {k: tape[k] for k in tape.files if k.startswith(root + '/')}
if summary(fields) != {root: expected[root]}:
    raise ValueError(f'{root}: B2 real-layer digest mismatch')
weights = Weights(f'physical{p}')
emit(fields[root + '/mlp_input'])
emit(weights('router', 128, 2304))
emit(weights('bias', 128, scale=.1, f32=True))
moe = root + '/moe/'
emit(fields[moe + 'router'])
ids = fields[moe + 'ids']
emit(ids, '<u4')
emit(fields[moe + 'weights'])
for key in ('w2/w13', 'w2/intermediate', 'down', 'accumulated'):
    emit(fields[moe + key])
for key in ('w13/', 'w2/'):
    emit(fields[moe + key + 'codes'], 'u1')
    emit(fields[moe + key + 'scales'], 'u1')
    if nv:
        emit(fields[moe + key + 'outer'])
for suffix, cols in (('13', 2304), ('2', 1152)):
    for eid in ids:
        emit(packed(f'physical{p}/expert{eid}.{suffix}', cols, nv), 'u1')
