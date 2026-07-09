"""Bridge a Genome to the HPO launcher — the seam to the green cluster.

Turns an evolutionary Genome into an HPO cell + Kraken YAML (via moegpt.hpo), so
the EvolutionLoop's injected evaluator can fan candidates out as real jobs and
harvest their FSX metrics as fitness. Kept separate from the (torch-free,
cluster-free) loop so the search logic stays unit-testable; this module only
does the genome -> job rendering, reusing the launcher's identity-gated,
no-long-lived-poller design.

The gene names it reads for the lr/bs/wd sweep surface: "lr", "batch_size" (or
"bs"), "weight_decay" (or "wd"). Routing + the other genes below are passed
through as container env vars the trainer reads (PERFGPT_ROUTING + MOEEVOLVE_*),
so a genome FULLY specifies a run. _GENE_ENV is kept in lockstep with the env
vars train.py actually consumes — a gene that maps to an env the trainer ignores
would silently confound the search (evolving a knob with no causal effect).
"""

from __future__ import annotations

import os

from ..hpo.grid import fmt
from ..hpo.launcher import LauncherConfig, render_cell_yaml
from ..hpo.grid import HPOCell
from .genome import Genome

# gene name -> the env var the trainer reads (verified against train.py). Keep
# this to ONLY genes train.py honors, else the search evolves a no-op knob.
_GENE_ENV = {
    "topk": "MOEEVOLVE_TOPK",
    "n_shared": "MOEEVOLVE_N_SHARED",
    "expert_hidden": "MOEEVOLVE_EXPERT_HIDDEN",
    "aux_coeff": "MOEEVOLVE_AUX_COEFF",
    "cap_factor": "MOEEVOLVE_CAP_FACTOR",
    "bias_update_rate": "MOEEVOLVE_BIAS_UPDATE_RATE",
    "sinkhorn_iters": "MOEEVOLVE_SINKHORN_ITERS",
    "sinkhorn_eps": "MOEEVOLVE_SINKHORN_EPS",
}
_MAX_TAG = 54  # cluster job-name limit


def _num(genes: dict, *names, default):
    for n in names:
        if n in genes:
            return genes[n]
    return default


def _genome_tag(prefix: str, index: int, genome: Genome, lr: float) -> str:
    # Preserve the distinguishing suffix (index + routing + lr); truncate the
    # PREFIX only (same collision-hardened rule as hpo.grid._tag).
    suffix = f"-i{index}-{(genome.routing or 'baseline')}-lr{fmt(lr)}"
    room = _MAX_TAG - len(suffix)
    if room < 1:
        raise ValueError(f"genome suffix {suffix!r} exceeds the {_MAX_TAG}-char job-name limit")
    return f"{prefix[:room]}{suffix}"


def genome_to_cell(genome: Genome, *, prefix: str, index: int, max_steps: int) -> tuple:
    """Return (HPOCell, extra_env) for a genome.

    lr/batch_size/weight_decay go on the CLI (the sweep surface); routing + the
    remaining honored genes go into container env vars. A stable tag encodes the
    genome's index + routing + lr.
    """
    genes = genome.gene_dict()
    lr = float(_num(genes, "lr", default="8e-4"))
    bs = int(_num(genes, "batch_size", "bs", default=256))
    wd = float(_num(genes, "weight_decay", "wd", default=0.1))
    cell = HPOCell(lr=lr, batch_size=bs, weight_decay=wd,
                   tag=_genome_tag(prefix, index, genome, lr), max_steps=max_steps)

    extra_env = {}
    if genome.routing is not None:
        extra_env["PERFGPT_ROUTING"] = genome.routing
    for gene, env in _GENE_ENV.items():
        if gene in genes:
            extra_env[env] = genes[gene]
    return cell, extra_env


def render_generation(genomes: list, cfg: LauncherConfig, *, prefix: str,
                      max_steps: int) -> str:
    """Render one Kraken YAML per genome + a MANIFEST.tsv; return the manifest path.

    Each genome gets its own extra_env (heterogeneous routings/knobs), so we
    render cells individually. Fails loud on any tag collision (a collision would
    overwrite a YAML + share a JSONL -> misattributed fitness).
    """
    os.makedirs(cfg.out_dir, exist_ok=True)
    manifest = os.path.join(cfg.out_dir, "MANIFEST.tsv")
    rows = [(genome_to_cell(g, prefix=prefix, index=i, max_steps=max_steps), g)
            for i, g in enumerate(genomes)]
    tags = [cell.tag for (cell, _), _ in rows]
    if len(set(tags)) != len(tags):
        dupes = sorted({t for t in tags if tags.count(t) > 1})
        raise ValueError(f"duplicate genome tags: {dupes} (shorten the prefix)")

    lines = ["\t".join(["tag", "routing", "lr", "batch_size", "weight_decay", "max_steps", "yaml"])]
    for (cell, extra_env), g in rows:
        per_cfg = LauncherConfig(
            workdir=cfg.workdir, metrics_dir=cfg.metrics_dir, out_dir=cfg.out_dir,
            optimizer=cfg.optimizer, world_size=cfg.world_size, priority=cfg.priority,
            max_restarts=cfg.max_restarts, image=cfg.image, queue=cfg.queue,
            peak_flops=cfg.peak_flops, extra_env={**(cfg.extra_env or {}), **extra_env},
        )
        path = os.path.join(cfg.out_dir, f"{cell.tag}.yaml")
        with open(path, "w") as f:
            f.write(render_cell_yaml(cell, per_cfg))
        lines.append("\t".join([cell.tag, g.routing or "baseline", f"{cell.lr:g}",
                                str(cell.batch_size), f"{cell.weight_decay:g}",
                                str(cell.max_steps), path]))
    with open(manifest, "w") as f:
        f.write("\n".join(lines) + "\n")
    return manifest


__all__ = ["genome_to_cell", "render_generation"]
