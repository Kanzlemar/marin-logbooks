# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render only open, reviewed task originals for the writer check."""

import re

from allowlist import Source, prompt_text

# W0 samples benign workspace, data transformation, and software maintenance material.
RESTRICTED_TOPICS = re.compile(
    r"\b(exploit|CVE-\d+|credential theft|malware|ransomware|vulnerability|weapon|pathogen|cryptanalysis)\b", re.I
)


def original_allowed(source: Source, task: dict) -> bool:
    """Reject originals outside the W0 open training sample."""
    text = prompt_text(task)
    return source.trainable and source.data_restriction == "open" and bool(text) and not RESTRICTED_TOPICS.search(text)
