# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Trace the V10 release component catalog and the three V9 prompt source artifacts."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from urllib.parse import urlsplit

from p1_sft_prompt_inputs import RELEASES, read
from p1_sft_seed_inventory import ROOT
from rigging.filesystem.storage_path import StoragePath


def layout(value: object, depth: int = 0) -> dict:
    if isinstance(value, dict):
        return {"kind": "object", "fields": sorted(value)[:40], "count": len(value)}
    if isinstance(value, list):
        return {
            "kind": "list", "count": len(value),
            "first": layout(value[0], depth + 1) if value and depth < 2 else None,
        }
    return {"kind": type(value).__name__}


def resolve(root: StoragePath, value: object) -> StoragePath | None:
    if isinstance(value, str):
        return StoragePath(value) if urlsplit(value).scheme else root / value
    if isinstance(value, dict):
        for key in ("uri", "path"):
            if isinstance(value.get(key), str):
                return resolve(root, value[key])
    return None


def cache_formats(data: dict) -> dict:
    components = data["components"]
    formats = Counter(
        json.dumps(item.get("format"), sort_keys=True)
        for item in components.values()
    )
    return {
        "tokenizer": data.get("tokenizer"),
        "formats": dict(formats),
        "component_examples": sorted(components)[:8],
    }


def cache_ledger_layout(data: dict) -> dict:
    return {
        split: {
            "components": len(entries),
            "entry": layout(next(iter(entries.values()))) if entries else None,
            "ledger": layout(next(iter(entries.values())).get("ledger")) if entries else None,
        }
        for split, entries in data["splits"].items()
    }


def cache_identity(cache_dir: str, ledger: dict) -> str:
    fields = ("layout", "finished_shards", "shard_rows", "field_counts_by_shard", "total_num_rows")
    identity = [cache_dir, {field: ledger.get(field) for field in fields}]
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def sft_cache_coverage() -> dict:
    caches = {}
    for version, (episode, release) in RELEASES.items():
        root = ROOT / episode / release
        data = read(root / "data.json")
        entries = read(root / "cache_catalog.json")["splits"]["train"]
        for name in sorted(data["components"]):
            if not name.startswith("sft/"):
                continue
            entry = entries[name]
            key = cache_identity(entry["cache_dir"], entry["ledger"])
            cache = caches.setdefault(key, {
                "cache_dir": entry["cache_dir"],
                "versions": [],
                "ledger_rows": entry["ledger"]["total_num_rows"],
                "input_tokens": entry["ledger"]["field_counts"].get("input_ids"),
            })
            cache["versions"].append([version, name])
    return caches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    v10_root = ROOT / RELEASES["v10"][0] / RELEASES["v10"][1]
    v10 = read(v10_root / "manifest.json")
    results = {}
    for name in ("data.json", "cache_catalog.json"):
        raw = v10["artifacts"][name]
        path = resolve(v10_root, raw)
        if path is None or not path.exists():
            results[name] = {"artifact": layout(raw), "available": False}
            continue
        data = read(path)
        components = data.get("components", {}) if isinstance(data, dict) else {}
        samples = Counter(
            ",".join(sorted(item)) if isinstance(item, dict) else type(item).__name__
            for item in components.values()
        ) if isinstance(components, dict) else {}
        results[name] = {"artifact": str(path), "shape": layout(data), "component_fields": dict(samples)}
        if name == "data.json":
            results[name].update(cache_formats(data))
        else:
            results[name]["splits"] = cache_ledger_layout(data)
    prompt_root = ROOT / RELEASES["v9"][0] / "rl-prompts-v1"
    prompt_manifest = read(prompt_root / "manifest.json")
    sources = prompt_manifest["sources"]
    entries = sources.values() if isinstance(sources, dict) else sources
    results["v9_prompt_source_layout"] = layout(sources)
    results["v9_prompt_sources"] = [
        {
            "uri": str(path) if (path := resolve(prompt_root, item)) is not None else None,
            "fields": sorted(item) if isinstance(item, dict) else [],
            "rows": item.get("rows") if isinstance(item, dict) else None,
        }
        for item in entries
    ]
    caches = sft_cache_coverage()
    results["sft_cache_coverage"] = caches
    args.output.write_text(json.dumps(results, sort_keys=True))
    for name, item in results.items():
        if name != "sft_cache_coverage":
            print("P1_SFT_CATALOG_LAYOUT", name, json.dumps(item, sort_keys=True), flush=True)
    coverage = Counter()
    for cache in caches.values():
        bucket = urlsplit(cache["cache_dir"]).netloc
        coverage[bucket, "caches"] += 1
        coverage[bucket, "rows"] += cache["ledger_rows"]
        coverage[bucket, "tokens"] += cache["input_tokens"] or 0
    print("P1_SFT_CACHE_COVERAGE", len(caches), json.dumps({
        f"{bucket}/{field}": value for (bucket, field), value in coverage.items()
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
