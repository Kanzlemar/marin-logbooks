"""Quick probe of #162 2026.12.23-r4 caches-r4 layout, tokenizer, and sample decoded docs."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from levanter.store.cache import TreeCache
from rigging.filesystem.factory import open_url
from transformers import AutoTokenizer

MANIFEST_URL = "s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/data-262k.json"


def main() -> None:
    with open_url(MANIFEST_URL, "r") as handle:
        manifest = json.loads(handle.read())

    tok_name = manifest.get("tokenizer")
    print("TOKENIZER:", tok_name)
    print("VOCAB_SIZE:", manifest.get("vocab_size"))

    by_group: dict[str, dict[str, str]] = defaultdict(dict)
    for name, comp in manifest["components"].items():
        child = comp.get("child", comp)
        cache_dir = child.get("cache_dir")
        tags = child.get("tags") or []
        group = next((t for t in tags if t.startswith("lce:")), "other")
        if cache_dir:
            by_group[group][name] = cache_dir

    for group in sorted(by_group):
        unique_dirs = sorted(set(by_group[group].values()))
        print(f"\n=== GROUP {group} ({len(by_group[group])} components, {len(unique_dirs)} unique cache_dirs) ===")
        for name, cdir in sorted(by_group[group].items())[:25]:
            print(f"  {name}: {cdir}")

    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    exemplar = {"input_ids": np.array([0], dtype=np.int32)}

    # Pick representative caches across A (prose), B1 (code), B2 (crossrepo)
    samples = []
    for want in (
        "cp_project_gutenberg__32k",
        "cp_caselaw__32k",
        "dolma4pdfs__32k",
        "starcoder2_ir_python__32k",
        "starcoder2_ir_python__64k",
        "starcoder2_ir_cpp__32k",
        "crossrepo_band_topup__32k",
        "crossrepo_prod_v1_topup__32k",
    ):
        for grp in by_group.values():
            if want in grp:
                samples.append((want, grp[want]))
                break

    for name, cdir in samples:
        print(f"\n--- PROBE {name} ({cdir}) ---")
        try:
            cache = TreeCache.load(cdir, exemplar)
            n_rows = len(cache)
            idxs = list(range(min(10, n_rows)))
            batch = cache.get_batch_sync(idxs)
            lens = [len(row["input_ids"]) for row in batch]
            print(f"  total_rows={n_rows} first_{len(lens)}_tok_lens={lens}")
            text0 = tokenizer.decode(batch[0]["input_ids"][:400], skip_special_tokens=True)
            print(f"  doc0_head={text0[:500]!r}")
        except Exception as exc:
            print(f"  ERROR: {exc}")


if __name__ == "__main__":
    main()
