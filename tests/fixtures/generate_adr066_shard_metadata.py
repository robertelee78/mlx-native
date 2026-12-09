#!/usr/bin/env python3
"""Derive compact L1 metadata from the exact, metadata-only B2-locked member.

Developer fixture tool only: no weights, runtime fallback, or native parser use.
Input bytes must already have been retrieved using verified bounded HTTP ranges.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

SOURCE_SIZE = 5780589
SOURCE_SHA256 = "cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f"
SOURCE_URL = "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/8a6ec9cf118e785a362ea94ee123c61c70553be6/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf"
OMIT = {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class DirectoryReader:
    def __init__(self, data):
        self.data = data
        self.position = 24

    def take(self, size):
        end = self.position + size
        if end > len(self.data):
            raise ValueError("truncated metadata record")
        result = self.data[self.position:end]
        self.position = end
        return result

    def integer(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.integer("<Q"))

    def value(self, kind, depth=0):
        if depth > 64:
            raise ValueError("metadata array nesting exceeds 64")
        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind == 8:
            self.string()
        elif kind == 9:
            element = self.integer("<I")
            count = self.integer("<Q")
            if element in widths:
                self.take(count * widths[element])
            else:
                for _ in range(count):
                    self.value(element, depth + 1)
        elif kind in widths:
            self.take(widths[kind])
        else:
            raise ValueError(f"unknown metadata type {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--retrieval-receipts", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.source.stat().st_size != SOURCE_SIZE:
        raise ValueError("source is not the locked metadata-only member size")
    source = args.source.read_bytes()
    if sha256(source) != SOURCE_SHA256 or struct.unpack_from("<IIQQ", source) != (0x46554747, 3, 0, 92):
        raise ValueError("source is not the complete locked 92-record metadata-only member")
    receipts = json.loads(args.retrieval_receipts.read_text())
    for receipt in receipts:
        start, end = map(int, receipt["range"].removeprefix("bytes=").split("-"))
        if receipt["status"] != 206 or receipt["content_range"] != f"bytes {start}-{end}/{SOURCE_SIZE}" or sha256(source[start:end + 1]) != receipt["sha256"]:
            raise ValueError("retrieval receipt does not bind the source bytes")
    reader = DirectoryReader(source)
    output = bytearray(source[:24])
    records, omitted = {}, {}
    for _ in range(92):
        start = reader.position
        key = reader.string().decode("utf-8")
        wire = reader.integer("<I")
        value_start = reader.position
        reader.value(wire)
        end = reader.position
        if key in records or key in omitted:
            raise ValueError("duplicate source metadata key")
        identity = {"source_start": start, "source_end_exclusive": end, "wire_type": wire,
                    "source_record_sha256": sha256(source[start:end])}
        if key in OMIT:
            omitted[key] = identity
        else:
            target = len(output)
            output.extend(source[start:end])
            records[key] = dict(identity, start=target, end_exclusive=len(output), value_start=target + value_start - start)
    if reader.position != len(source) or set(omitted) != OMIT or len(records) != 89:
        raise ValueError("source metadata coverage is incomplete")
    output[16:24] = struct.pack("<Q", 89)
    manifest = {
        "schema": "mlx.adr066-l1-real-shard-metadata.v1",
        "purpose": "Complete derived 89-record metadata-only GGUF; NOT the unmodified 92-record source. Synthetic bodies are built by adr066_shards.rs.",
        "source": {"url": SOURCE_URL, "revision": "8a6ec9cf118e785a362ea94ee123c61c70553be6",
                   "size": SOURCE_SIZE, "sha256": SOURCE_SHA256, "metadata_count": 92, "tensor_count": 0,
                   "identity_scope": "All bytes of the metadata-only member match its locked LFS SHA-256. No tensor payload was downloaded.",
                   "prefix_sha256": "f0be22d11dbde5b6f92624dc1c1ef61e60236697df82715f5911ac494b190ee1",
                   "prefix_range_inclusive": [0, 521696]},
        "retrieval": {"method": "bounded GET Range, Accept-Encoding identity; reject non-206/mismatched Content-Range before body", "ranges": receipts, "tensor_payload_bytes": 0},
        "omitted_records": omitted,
        "derived": {"file": "adr066_shard_metadata.gguf", "metadata_count": 89, "tensor_count": 0,
                    "size": len(output), "sha256": sha256(output), "records": records,
                    "restamps": [{"range_half_open": [16, 24], "field": "metadata_count", "old": 92, "new": 89}],
                    "split_fields": {"split.no": 0, "split.count": 9, "split.tensors.count": 1043},
                    "note": "Every retained metadata record is verbatim. No padding, tensor directory, or tensor payload is added."},
        "consumer_fixture_restamps": {
            "split.no": {"wire_type": 2, "values": [0, 1], "purpose": "first shard and negative wrong-no case"},
            "split.count": {"wire_type": 2, "values": [4, 5], "purpose": "five-member synthetic set and negative filename/count mismatch"},
            "split.tensors.count": {"wire_type": 5, "values": [3], "purpose": "two body tensors plus one independently encoded table"},
            "optional_appended_record": {"key": "deepseek41.engram.encoding", "wire_type": 8,
                                         "values": ["mxfp8", "mxfp8_e4m3_e8m0_32", "f8_e4m3"],
                                         "metadata_count_restamp": [89, 90], "purpose": "inherited marker and contradiction cases"}}
    }
    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / manifest["derived"]["file"]).write_bytes(output)
    (args.output_directory / "adr066_shard_metadata.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"source_sha256": SOURCE_SHA256, "derived_sha256": manifest["derived"]["sha256"], "derived_bytes": len(output), "records": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
