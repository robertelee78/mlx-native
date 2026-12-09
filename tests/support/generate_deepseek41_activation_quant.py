#!/usr/bin/env python3
"""Developer-only, source-locked BF16 activation fixtures; never imports native code.

Run with the retained CPU oracle environment, --hf2q-root and --source. The
recipe below is frozen independently of Metal output. Only single 16/32-value
blocks execute. Consumers tile these blocks across production widths/rows.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
KERNEL_SHA256 = "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455"
STANDIN_SHA256 = "46e52cec20a566d2f312475c81eccf44758e2eb6ad0e98d41923060bb2d78df3"
INVENTORY_SHA256 = "02797a9e28cc933e0ab6030366e6e330a5a2decef1e2d57e6fa8355080deab9b"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def recipe(torch):
    # All inputs are defined as exact BF16 bits, not candidate-generated floats.
    def bf(value):
        return int(torch.tensor(value, dtype=torch.bfloat16).view(torch.uint16))

    cases = [("signed_zero", [0, 0x8000] * 16)]
    for name, bits in [("subnormal", 1), ("largest_subnormal", 0x7f),
                       ("smallest_normal", 0x80), ("bf16_max", 0x7f7f)]:
        cases.append((name, [bits, bits | 0x8000, 0, 0x8000] * 8))
    # Put the last E2M1 midpoint inside the first 16 lanes as well, so
    # compressed-KV's shorter group cannot accidentally miss that tie.
    upper = [bf(v) for v in (6., -6., 5., -5., 4.96875, -4.96875,
                             5.03125, -5.03125, 0., -0., .25, -.25,
                             .75, -.75, 1.25, -1.25)]
    cases.append(("fp4_upper_tie", upper * 2))
    tiny = [bf(6. * 2.**-126), bf(-6. * 2.**-126)]
    for value in (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.):
        tiny.extend([bf(value * 2.**-126), bf(-value * 2.**-126)])
    cases.append(("fp4_floor_subnormal_ties", tiny * 2))
    for exponent in (-120, -22, -9, -1, 0, 9, 118):
        for multiplier, label in [(448., "fp8"), (6., "fp4")]:
            center = bf(multiplier * 2.**exponent)
            for delta in (-1, 0, 1):
                peak = center + delta
                # Amax and the last element are deliberately different: catches
                # accidental lane-zero scaling and nibble/next-block mistakes.
                values = [0, 0x8000, peak, peak | 0x8000]
                values += [bf(v * 2.**exponent) for v in
                           (.25, -.25, .75, -.75, 1.25, -1.25, 1.75, -1.75,
                            2.5, -2.5, 3.5, -3.5, 5., -5.)]
                cases.append((f"{label}_power_{exponent}_{delta:+}", (values * 2)[:32]))
    # Complete E4M3 midpoint corpus, with a fixed amax fixing scale=1.
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    midpoints = ((levels[:-1] + levels[1:]) * .5).tolist()
    for start in range(0, len(midpoints), 4):
        values = []
        for midpoint in midpoints[start:start + 4]:
            center = bf(midpoint)
            for delta in (-1, 0, 1):
                bits = max(0, center + delta)
                values.extend([bits, bits | 0x8000])
        values += [bf(448.)]
        cases.append((f"fp8_ties_{start}", (values + [0, 0x8000] * 16)[:32]))
    # E4M3 scale rounding, saturation boundary and BF16 reconstruction ties.
    for value in (0.01165771484375, 0.01171875, 0.01177978515625,
                  2.8125, 3., 3.1875, 5., 6., 6.375, 7.5, 9.,
                  2688., 2784., 2800., 4096.):
        values = [bf(v) for v in (value, -value, value / 3., -value / 3.,
                                  value / 7., -value / 7., 0., -0.)]
        cases.append((f"kv_scale_{value}", values * 4))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf2q-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    root = options.hf2q_root.resolve()
    # Verify source and oracle bytes BEFORE importing either source program.
    inventory = root / "docs/research/adr066-reference-inventory.json"
    standin = root / "scripts/adr066_oracle/kernels.py"
    assert sha(inventory.read_bytes()) == INVENTORY_SHA256
    assert sha(standin.read_bytes()) == STANDIN_SHA256
    assert sha((options.source / "kernel.py").read_bytes()) == KERNEL_SHA256
    sys.path.insert(0, str(root / "scripts"))
    import torch
    from adr066_oracle import kernels
    from adr066_oracle.reference import locked_sources
    provenance = locked_sources(options.source)
    assert provenance["revision"] == REVISION
    torch.set_num_threads(1)
    inputs = recipe(torch)
    raw_inputs = b"".join(struct.pack("<32H", *bits) for _, bits in inputs)
    metadata = {
        "schema": "deepseek41-activation-quant-v1", "revision": REVISION,
        "kernel_sha256": KERNEL_SHA256, "standin_sha256": STANDIN_SHA256,
        "inventory_sha256": INVENTORY_SHA256, "input_sha256": sha(raw_inputs),
        "generator_sha256": sha(Path(__file__).read_bytes()),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "bf16_input_blocks": len(inputs), "acceptance": "exact bytes; no tolerance",
    }
    lines = ["# " + json.dumps(metadata, sort_keys=True)]
    for fmt, block in [("fp8", 32), ("mxfp4", 32), ("kvfp4", 16)]:
        for name, values in inputs:
            bits = values[:block]
            x = torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16).reshape(1, block)
            if fmt == "fp8":
                q, s = kernels.act_quant(x, block, "ue8m0", torch.float8_e8m0fnu)
                fake = kernels.act_quant(x.clone(), block, "ue8m0", torch.float8_e8m0fnu, True)
            else:
                dtype = torch.float8_e4m3fn if fmt == "kvfp4" else torch.float8_e8m0fnu
                q, s = kernels.fp4_act_quant(x, block, scale_dtype=dtype)
                fake = kernels.fp4_act_quant(x.clone(), block, True, dtype)
            raw = lambda t: bytes(t.contiguous().view(torch.uint8).flatten().tolist()).hex()
            lines.append(" ".join((fmt, name, raw(x), raw(q), raw(s), raw(fake))))
    # Exclusive creation prevents accidental golden blessing from a later run.
    with options.output.open("x") as output:
        output.write("\n".join(lines) + "\n")
    print(json.dumps(metadata, sort_keys=True))
    print("fixture_sha256=" + sha(options.output.read_bytes()))


if __name__ == "__main__":
    main()
