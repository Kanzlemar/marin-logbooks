# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Per-node gang bootstrapper for F1/F2 token-level activation collection on 4x gb200-4x."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from pathlib import Path

from skyrl_train.io import io


def _node_rank() -> int:
    return int(os.environ.get("IRIS_TASK_ID", "0").rsplit("/", 1)[-1].split(":", 1)[0])


def _num_nodes() -> int:
    return int(os.environ.get("IRIS_NUM_TASKS", "1"))


def _own_ip() -> str:
    adv = os.environ.get("IRIS_ADVERTISE_HOST", "").strip()
    if adv and adv != "127.0.0.1":
        return adv
    return socket.gethostbyname(socket.gethostname())


def _iface_for_ip(ip: str) -> str | None:
    import fcntl
    import struct

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for _, name in socket.if_nameindex():
            try:
                packed = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", name[:15].encode()))
                if socket.inet_ntoa(packed[20:24]) == ip:
                    return name
            except OSError:
                continue
    finally:
        sock.close()
    return None


def _stage_hf_metadata(source_uri: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    base = source_uri.rstrip("/")
    for fname in (
        "config.json",
        "model.safetensors.index.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        uri = f"{base}/{fname}"
        if io.exists(uri):
            with io.open_file(uri, "rb") as src, open(local_dir / fname, "wb") as dst:
                dst.write(src.read())


def _attempt_id() -> str:
    if env_att := os.environ.get("IRIS_ATTEMPT_ID"):
        return env_att
    task_id = os.environ.get("IRIS_TASK_ID", "0")
    return task_id.rsplit(":", 1)[-1] if ":" in task_id else "0"


def _rendezvous_master_addr(rendezvous_uri: str, node_rank: int, own_ip: str, timeout_sec: int = 900) -> str:
    scoped_uri = f"{rendezvous_uri}.attempt-{_attempt_id()}"
    if node_rank == 0:
        with io.open_file(scoped_uri, "wb") as f:
            f.write(own_ip.encode("utf-8"))
        return own_ip
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if io.exists(scoped_uri):
            with io.open_file(scoped_uri, "rb") as f:
                ip = f.read().decode("utf-8").strip()
            if ip:
                return ip
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {scoped_uri}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-s3", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--rendezvous-uri", required=True)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--max-traces", type=int, default=0)
    args = parser.parse_args()

    node_rank = _node_rank()
    nnodes = _num_nodes()
    own_ip = _own_ip()
    iface = _iface_for_ip(own_ip)
    if iface and not os.environ.get("GLOO_SOCKET_IFNAME"):
        os.environ["GLOO_SOCKET_IFNAME"] = iface

    meta_dir = Path("/tmp/mochi_sft2_meta")
    _stage_hf_metadata(args.model_source_uri, meta_dir)
    master_addr = _rendezvous_master_addr(args.rendezvous_uri, node_rank, own_ip)
    torchrun = str(Path(sys.executable).parent / "torchrun")
    script = "/app/logbooks/203-mochi-loop-v2/scripts/f1_collect_token_activations.py"
    cmd = [
        torchrun,
        f"--nnodes={nnodes}",
        f"--nproc_per_node={args.gpus_per_node}",
        f"--node_rank={node_rank}",
        f"--master_addr={master_addr}",
        f"--master_port={args.master_port}",
        script,
        "--traces-s3",
        args.traces_s3,
        "--model-source-uri",
        args.model_source_uri,
        "--local-metadata-dir",
        str(meta_dir),
        "--out-prefix",
        args.out_prefix,
        "--max-traces",
        str(args.max_traces),
    ]
    os.execv(torchrun, cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
