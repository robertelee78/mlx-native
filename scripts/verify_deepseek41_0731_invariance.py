#!/usr/bin/env python3
"""Compare S1's old 0731 compiler inputs and actual GPU code in one reserved window.

The new top-three map declaration is excluded only from the old-source comparison.
Whole runtime archives are not code hashes: their UUID/dependency metadata varies.
Each selected function's embedded GPU __text sections are compared instead.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

SHADERS = (
    "deepseek_moe_routing", "deepseek_moe_activation",
    "deepseek_selection_witness", "deepseek_indexer",
    "deepseek_compressor", "moe_mm_id_map0",
)
SWIFT = r'''
import Foundation
import Metal
let args = CommandLine.arguments
let plan = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: args[1]))) as! [[String: Any]]
guard let device = MTLCreateSystemDefaultDevice() else { fatalError("Metal device unavailable") }
for item in plan {
    let library: MTLLibrary
    if item["mode"] as! String == "runtime" {
        let source = try String(contentsOfFile: item["source"] as! String, encoding: .utf8)
        library = try device.makeLibrary(source: source, options: MTLCompileOptions())
    } else {
        library = try device.makeLibrary(URL: URL(fileURLWithPath: item["library"] as! String))
    }
    for task in item["tasks"] as! [[String: String]] {
        let name = task["function"]!
        guard let function = library.makeFunction(name: name) else { fatalError("Missing function: \(name)") }
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.label = name
        let archive = try device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor())
        try archive.addComputePipelineFunctions(descriptor: descriptor)
        try archive.serialize(to: URL(fileURLWithPath: task["archive"]!))
    }
}
'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(argv, **kwargs):
    return subprocess.run(argv, check=True, capture_output=True, timeout=60, **kwargs).stdout


def function_hashes(path):
    """Read the compiler's bounded MTLB function metadata, not instructions."""
    result = {}
    with path.open("rb") as stream:
        header = stream.read(88)
        if header[:4] != b"MTLB" or len(header) != 88:
            raise ValueError("Unsupported compiler metallib header")
        offset, extent = struct.unpack_from("<QQ", header, 24)
        stream.seek(offset)
        count = struct.unpack("<I", stream.read(4))[0]
        # The compiler's extent covers records, excluding their leading count.
        end = offset + 4 + extent
        for _ in range(count):
            size = struct.unpack("<I", stream.read(4))[0]
            if size < 4 or stream.tell() + size - 4 > end:
                raise ValueError("Function metadata exceeds its compiler section")
            body = stream.read(size - 4)
            cursor, fields = 0, {}
            while cursor < len(body):
                tag = body[cursor:cursor + 4]
                cursor += 4
                if tag == b"ENDT":
                    break
                length = struct.unpack_from("<H", body, cursor)[0]
                cursor += 2
                if cursor + length > len(body):
                    raise ValueError("Truncated compiler function tag")
                fields[tag] = body[cursor:cursor + length]
                cursor += length
            name = fields[b"NAME"].rstrip(b"\0").decode()
            code_hash = fields[b"HASH"]
            if name in result or len(code_hash) != 32:
                raise ValueError("Duplicate name or invalid compiler function hash")
            result[name] = code_hash.hex()
    if not result:
        raise ValueError("No compiled functions")
    return result


def gpu_code_hashes(archive, arch):
    """Use Apple's archive decoder; hash each nested GPU object's __text bytes."""
    dump = run([
        "xcrun", "metal-objdump", "--macho", f"--arch={arch}",
        "--full-contents", "--section=__TEXT,__compute", str(archive),
    ]).decode()
    data = bytearray()
    for line in dump.splitlines():
        words = line.split()
        if len(words) > 1 and re.fullmatch(r"[0-9a-f]{16}", words[0]):
            for word in words[1:]:
                if not re.fullmatch(r"[0-9a-f]{8}", word):
                    raise ValueError("Unsupported compiler section-dump format")
                data.extend(struct.pack("<I", int(word, 16)))
    result = []
    magic = bytes.fromhex("cffaedfe")
    for match in re.finditer(re.escape(magic), data):
        base = match.start()
        if base + 32 > len(data) or struct.unpack_from("<I", data, base + 4)[0] != 0x01000013:
            continue
        commands = struct.unpack_from("<I", data, base + 16)[0]
        cursor = base + 32
        for _ in range(commands):
            command, size = struct.unpack_from("<II", data, cursor)
            if size < 8 or cursor + size > len(data):
                raise ValueError("Truncated GPU object load command")
            if command == 0x19:
                count = struct.unpack_from("<I", data, cursor + 64)[0]
                for index in range(count):
                    section = cursor + 72 + index * 80
                    if section + 80 > cursor + size:
                        raise ValueError("Truncated GPU object section")
                    name = bytes(data[section:section + 16]).rstrip(b"\0")
                    if name != b"__text":
                        continue
                    length = struct.unpack_from("<Q", data, section + 40)[0]
                    offset = struct.unpack_from("<I", data, section + 48)[0]
                    if not length or base + offset + length > len(data):
                        raise ValueError("Invalid GPU code section extent")
                    result.append({"bytes": length, "sha256": digest(data[base + offset:base + offset + length])})
            cursor += size
    if not result:
        raise ValueError("No GPU function code extracted")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--gpu-arch", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserved-window", action="store_true")
    args = parser.parse_args()
    if not args.reserved_window:
        parser.error("reserve the shared host before compiler/GPU work")
    environment = dict(os.environ)
    environment.pop("MACOSX_DEPLOYMENT_TARGET", None)
    if environment.get("HF2Q_PIPELINE_TG_MULT_HINT") == "1":
        parser.error("this proof uses the default pipeline descriptor without a threadgroup hint")
    receipt = {
        "schema": "mlx-native.deepseek41-0731-invariance.v1", "status": "pass",
        "baseline_commit": run(["git", "rev-parse", "HEAD"], cwd=args.baseline).decode().strip(),
        "candidate_base_commit": run(["git", "rev-parse", "HEAD"], cwd=args.candidate).decode().strip(),
        "metal_compiler": run(["xcrun", "metal", "--version"]).decode().splitlines()[0],
        "macos_version": run(["sw_vers", "-productVersion"]).decode().strip(),
        "macos_build": run(["sw_vers", "-buildVersion"]).decode().strip(),
        "gpu_arch": args.gpu_arch, "pipeline_threadgroup_hint": False,
        "precompiled_options": ["-sdk", "macosx", "metal", "-O3"],
        "runtime_options": "MTLCompileOptions defaults; same as non-precise registry entries",
        "scope": "S1 old routing, activation, witness, indexer, compressor and existing map specializations; no model quality/performance claim",
        "functions": {}, "sources": {},
    }
    with tempfile.TemporaryDirectory(prefix="deepseek41-invariance-") as temporary:
        scratch = Path(temporary)
        plan, tasks = [], []
        for shader in SHADERS:
            relative = Path("src/shaders") / f"{shader}.metal"
            sources, compiled = {}, {}
            for label, root in (("baseline", args.baseline), ("candidate", args.candidate)):
                source = (root / relative).read_bytes()
                normalized = source
                if shader == "moe_mm_id_map0" and label == "candidate":
                    declaration = b"MOE_MM_ID_MAP0_VARIANT(3)\n"
                    if source.count(declaration) != 1:
                        raise ValueError("Expected exactly one new top-three instantiation")
                    normalized = source.replace(declaration, b"")
                sources[label] = run([
                    "xcrun", "-sdk", "macosx", "metal", "-E", "-P", "-x", "metal", "-",
                ], input=normalized, env=environment)
                air = scratch / f"{shader}-{label}.air"
                library = scratch / f"{shader}-{label}.metallib"
                run(["xcrun", "-sdk", "macosx", "metal", "-O3", "-c", str(relative), "-o", str(air)], cwd=root, env=environment)
                run(["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(library)])
                compiled[label] = function_hashes(library)
                receipt["sources"].setdefault(shader, {})[label] = digest(source)
                for mode in ("precompiled", "runtime"):
                    item = {"mode": mode, "source": str(root / relative), "library": str(library), "tasks": []}
                    for name in compiled["baseline"]:
                        archive = scratch / f"{mode}-{label}-{name}.archive"
                        item["tasks"].append({"function": name, "archive": str(archive)})
                        tasks.append((mode, label, name, archive))
                    plan.append(item)
            if sources["baseline"] != sources["candidate"]:
                raise ValueError(f"0731 preprocessed source changed: {shader}")
            receipt["sources"][shader]["0731_preprocessed_sha256"] = digest(sources["baseline"])
            for name, code_hash in compiled["baseline"].items():
                if compiled["candidate"].get(name) != code_hash:
                    raise ValueError(f"Compiled 0731 function changed: {name}")
                receipt["functions"][name] = {"canonical_compiler_hash": code_hash}
        swift = scratch / "runtime.swift"
        swift.write_text(SWIFT)
        runner = scratch / "runtime"
        run(["swiftc", "-O", str(swift), "-o", str(runner)])
        plan_file = scratch / "plan.json"
        plan_file.write_text(json.dumps(plan))
        run([str(runner), str(plan_file)])
        actual = {}
        for mode, label, name, archive in tasks:
            actual[mode, label, name] = gpu_code_hashes(archive, args.gpu_arch)
        for name, entry in receipt["functions"].items():
            for mode in ("precompiled", "runtime"):
                before = actual[mode, "baseline", name]
                if before != actual[mode, "candidate", name]:
                    raise ValueError(f"GPU function changed on {mode}: {name}")
                entry[f"{mode}_gpu_text"] = before
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"PASS: {len(receipt['functions'])} old functions; preprocessed/compiler/precompiled-GPU/runtime-GPU hashes match")


if __name__ == "__main__":
    main()
