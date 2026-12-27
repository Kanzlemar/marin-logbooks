# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a pilot script with the job's CoreWeave storage identity."""

import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.s3_compat import configure_coreweave_s3


def main() -> None:
    if get_job_info() is None:
        raise RuntimeError("Run this entry point inside an Iris job")
    with TemporaryDirectory() as directory:
        config = Path(directory) / "aws_config"
        config.write_text("[default]\ncredential_process = iris auth cw-s3-creds\n")
        os.environ.update(
            AWS_CONFIG_FILE=str(config), AWS_PROFILE="default", MARIN_PREFIX="s3://marin-us-east-02a/marin"
        )
        configure_coreweave_s3()
        sys.argv = sys.argv[1:]
        sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
