# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A two-step binding control outside the parent's 65K window plus the original 262K MRCR panel."""

import argparse
import random
from dataclasses import replace
from importlib import import_module
from pathlib import Path

from transformers import PreTrainedTokenizerFast

from experiments.marin_tokenizer import marin_tokenizer

from .controlled import Example, measure, write_panel

corpus = import_module("logbooks.169-mochiko-context.corpus")
ORACLE = "2c9f33d52985843faa7e21074193ab43f4ba723f398844c9b79835fdc344115c"
BOOKS = "3158ebe194af4ba16790dc09a3c496bd8083c817577f1e3131183657278eb6a3"
COUNT = 32


def chain(uid: str, filler: str, index: int) -> Example:
    """Randomize both tables independently. Change only the distant table under each intervention."""
    rng = random.Random(f"lp182-warehouse-{uid}")
    ids = rng.sample(range(10000, 100000), 8)
    while any(str(k) in filler for k in ids):
        ids = rng.sample(range(10000, 100000), 8)
    parcels, stores = ids[:4], ids[4:]
    values = rng.sample(range(10**11, 10**12), 5)
    query = index % 4
    other = [i for i in range(4) if i != query]
    rng.shuffle(other)
    order = rng.sample(range(4), 4)
    inventory = "\n".join(f"Warehouse {stores[i]} stores parcel {parcels[i]}." for i in order)
    suffix = f"\n\n{inventory}\nThe tracking number of the parcel stored at warehouse {stores[query]} is"

    def render(keys, numbers):
        table = "\n".join(f"Parcel {k} has tracking number {v}." for k, v in zip(keys, numbers, strict=True))
        return table + "\n\n" + filler + suffix

    def swap(i, j):
        keys = parcels.copy()
        keys[i], keys[j] = keys[j], keys[i]
        return render(keys, values[:4])

    displaced = values[:4]
    displaced[query] = values[4]
    views = {
        "full": render(parcels, values[:4]),
        "decoy": render(parcels, displaced),
        "swap": swap(query, other[0]),
        "placebo": swap(other[1], other[2]),
    }
    if any(str(v) in filler for v in [*values, *ids]):
        raise ValueError("Identifier collision in filler")
    return Example("lookup", uid, views, f" {values[query]}", needles=4)


def build(books: str, oracle: str, out: Path) -> str:
    """Keep the MRCR cases intact and draw the first 32 books in UID order."""
    digest, texts = measure.read_examples(books, 0, ["book"])
    original, rows = measure.read_examples(oracle, 0, ["mrcr"])
    if digest != BOOKS or original != ORACLE or len(rows) != 24:
        raise ValueError("Expected frozen 262K inputs")
    tok = PreTrainedTokenizerFast.from_pretrained(
        marin_tokenizer, revision=corpus.TOKENIZER_REVISION, local_files_only=True
    )
    for i, ex in enumerate(sorted(texts, key=lambda x: x.uid)[:COUNT]):
        filler = ex.prompts["128k"]
        case = chain(ex.uid, filler, i)
        text = case.prompts["full"]
        tail = text[text.index(case.target) + len(case.target) :]
        ids = corpus.encode(tok, tail)
        recent = corpus.suffix(tok, ids, corpus.SHORT)
        if not 65536 < len(ids) < 200000 or not all(t.endswith(recent) for t in case.prompts.values()):
            raise ValueError("Unexpected binding distance or unmatched suffix")
        rows.append(replace(case, distance=len(ids), prompts={**case.prompts, "4k": recent}))
    return write_panel(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.books, args.oracle, args.out))
