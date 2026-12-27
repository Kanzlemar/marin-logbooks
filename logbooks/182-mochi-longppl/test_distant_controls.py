# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re

from .distant_controls import chain


def test_distant_interventions_change_the_queried_relationship():
    for i in range(4):
        ex = chain(str(i), "book", i)
        for view, text in ex.prompts.items():
            parcels = dict(re.findall(r"Parcel (\d+) has tracking number (\d+)", text))
            stores = dict(re.findall(r"Warehouse (\d+) stores parcel (\d+)", text))
            warehouse = text.split()[-2]
            expected = parcels[stores[warehouse]]
            assert (expected == ex.target.strip()) == (view in {"full", "placebo"})
            assert (ex.target.strip() in text) == (view != "decoy")
            assert text.split("book")[1] == ex.prompts["full"].split("book")[1]
