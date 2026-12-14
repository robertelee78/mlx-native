"""Read-only adapter for the frozen B2 candidate, not a model qualification."""
import hashlib
import struct
import sys

import numpy as np

# Per-site seals cover names, dtype, shape and every C-order byte, including
# omitted non-activation fields in the two physical-layer captures.
SEALS = {
    'nv': 'd8ab449b0018caebd42aa88b54454c5e6ad9783acaabd29838b2ccc7cf0071fd',
    'mx': 'fdb948528e1e321d58afd0a5fd436b9c43e8e0b0b8736ddc10624695c8b17dc1',
    'real11': 'd395878faaaf4f69a9ddf02614fcf95c66b8b3cb8eaadaa1a14a162ffddddac5',
    'real20': '75d71dacad7d10092d104bb4496de22b0e79de356b6087a7cd07e744d20d42e7',
}

with np.load(sys.argv[1], allow_pickle=False) as tape:
    for root, expected in SEALS.items():
        digest = hashlib.sha256()
        for key in sorted(k for k in tape.files if k.startswith(root + '/')):
            x = tape[key]
            digest.update(f'{key}:{x.dtype.str}:{x.shape}\0'.encode())
            digest.update(np.ascontiguousarray(x))
            if (root.startswith('real') and not key.endswith('/mlp_input')
                    and '/moe/w13/' not in key and '/moe/w2/' not in key):
                continue
            if key.endswith('/w13'):
                continue
            # Preserve F32 payloads verbatim, widen only code and boolean bytes.
            if x.dtype.str == '<f4':
                data = x.view('<u4')
            elif x.dtype.str in ('|u1', '|b1'):
                data = x.astype('<u4')
            else:
                raise ValueError(f'unexpected dtype at {key}')
            sys.stdout.buffer.write(struct.pack('<II', len(key), data.size))
            sys.stdout.buffer.write(key.encode('ascii'))
            sys.stdout.buffer.write(np.ascontiguousarray(data))
        if digest.hexdigest() != expected:
            raise ValueError(f'{root}: B2 control seal mismatch')
