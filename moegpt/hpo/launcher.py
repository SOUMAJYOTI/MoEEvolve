"""Render one Kraken job YAML per HPO cell + a manifest, and tear down safely.

Deliberately NOT a long-lived orchestrator: the prior flop_grid.py drove a
multi-hour python poller that died whenever Midway auth lapsed. Here we only
*generate* the per-cell YAMLs + a manifest and hand them to the user's normal
`kraken jobs create` fan-out; harvest.py reads results from shared FSX later.
The teardown helper is identity-gated (never a wildcard/bulk stop).

No cluster or torch dependency — pure string rendering + file IO, so it is
unit-testable offline.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Optional

from .grid import HPOCell

# The green B200 pod image + queue (the settled cluster target). Overridable so
# the module isn't hard-wired to one project.
DEFAULT_IMAGE = (
    "<YOUR_ECR_REGISTRY>/agi-training-toolkit-images-gpu-nv4-p6:"
    "agi-training-nv4-ebony-2026-02-03T03.40.50Z"
)
DEFAULT_QUEUE = "<YOUR_QUEUE>"
# B200 dense bf16 peak per GPU — set so MFU is meaningful (the default A10G
# figure inflates MFU ~72x). See CLAUDE.md.
B200_PEAK_FLOPS = "2.25e15"

_YAML_TMPL = """jobNamePrefix: &jobname {tag}
jobPriority: {priority}
restartConfig:
  maxRestarts: {max_restarts}
resourceConfig:
  queue: {queue}
  nodeCount: 1
workloadTaxonomyConfig:
  workloadType: training
  subtype: pretrain
  role: trainer
  runType: dev
containers:
  - imageUri: {image}
    environmentVariables:
      - name: NUM_NODES
        value: "1"
      - name: JOB_NAME
        value: *jobname
      - name: PERFGPT_OPTIMIZER
        value: "{optimizer}"
      - name: PERFGPT_METRICS_DIR
        value: "{metrics_dir}"
      - name: PERFORMANT_GPT_PEAK_FLOPS
        value: "{peak_flops}"
{extra_env}    command: /bin/sh
    args:
      - "-c"
      - >-
        cd {workdir} &&
        mkdir -p logs {metrics_dir} &&
        torchrun --standalone --nproc_per_node={world_size} train.py {cli}
        2>&1 | tee logs/{tag}.log
"""


@dataclass
class LauncherConfig:
    """Where cells run + how their YAMLs are shaped."""
    workdir: str                              # FSX dir holding train.py + moegpt
    metrics_dir: str                          # per-cell JSONL sink (PERFGPT_METRICS_DIR)
    out_dir: str                              # local dir to write the YAMLs + manifest
    optimizer: str = "muon"
    world_size: int = 8
    priority: str = "HIGH"
    max_restarts: int = 1
    image: str = DEFAULT_IMAGE
    queue: str = DEFAULT_QUEUE
    peak_flops: str = B200_PEAK_FLOPS
    extra_env: Optional[dict] = None          # extra container env vars (e.g. MOEEVOLVE_*)


def render_cell_yaml(cell: HPOCell, cfg: LauncherConfig) -> str:
    """Render the Kraken job YAML string for one cell."""
    env_lines = ""
    for k, v in (cfg.extra_env or {}).items():
        env_lines += f'      - name: {k}\n        value: "{v}"\n'
    return _YAML_TMPL.format(
        tag=cell.tag, priority=cfg.priority, max_restarts=cfg.max_restarts,
        queue=cfg.queue, image=cfg.image, optimizer=cfg.optimizer,
        metrics_dir=cfg.metrics_dir, peak_flops=cfg.peak_flops, extra_env=env_lines,
        workdir=cfg.workdir, world_size=cfg.world_size, cli=" ".join(cell.cli_args()),
    )


def write_grid(cells: list[HPOCell], cfg: LauncherConfig) -> str:
    """Write one YAML per cell + a MANIFEST.tsv into cfg.out_dir; return the
    manifest path. The manifest maps tag -> (lr, batch_size, weight_decay, tpp,
    max_steps, yaml) so results can be joined back to hyperparameters later."""
    os.makedirs(cfg.out_dir, exist_ok=True)
    manifest = os.path.join(cfg.out_dir, "MANIFEST.tsv")
    with open(manifest, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["tag", "lr", "batch_size", "weight_decay", "tpp", "max_steps", "yaml"])
        for cell in cells:
            path = os.path.join(cfg.out_dir, f"{cell.tag}.yaml")
            with open(path, "w") as yf:
                yf.write(render_cell_yaml(cell, cfg))
            w.writerow([cell.tag, f"{cell.lr:g}", cell.batch_size, f"{cell.weight_decay:g}",
                        "" if cell.tpp is None else f"{cell.tpp:.4f}",
                        "" if cell.max_steps is None else cell.max_steps, path])
    return manifest


def teardown_commands(tags: list[str], project: str = "green") -> list[str]:
    """Return the exact per-tag `kraken jobs stop` commands (one per tag).

    Identity-gated teardown is the CALLER's responsibility: confirm `whoami`
    equals the job requester before running these, and never pass a wildcard.
    We only ever emit explicit --job-name stops, one job at a time, so there is
    no bulk-stop path that could catch someone else's jobs.
    """
    return [f"kraken --project-name {project} jobs stop --job-name {t}" for t in tags]
