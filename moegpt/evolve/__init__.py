"""AlphaEvolve-style evolutionary search over MoE routing + hyperparameters.

A small, torch-free, deterministic evolutionary algorithm:

  genome     Genome (routing choice + hparam genes) + GeneSpace (discrete search
             space with defaults + a routing pool).
  operators  crossover / mutate / select_elites / next_generation — pure
             functions over a seeded RNG.
  loop       EvolutionLoop — the generational driver. Evaluator-INJECTED: it takes
             evaluate(genomes)->{genome: fitness}, so the search logic is
             cluster-free and unit-testable; the real run injects an evaluator
             that renders per-genome Kraken jobs via moegpt.hpo, fans them out,
             and harvests FSX metrics.

Distilled from evolve/parallel_evolve.py (which fused the loop with kubectl/kraken
shelling into one un-testable script + a fragile long-lived poller). Only the
basic evolution primitives + tests live here for now.
"""

from __future__ import annotations

from .cluster import genome_to_cell, render_generation
from .genome import GeneSpace, Genome
from .loop import EvolutionLoop
from .operators import Individual, crossover, mutate, next_generation, select_elites

__all__ = [
    "Genome",
    "GeneSpace",
    "Individual",
    "crossover",
    "mutate",
    "select_elites",
    "next_generation",
    "EvolutionLoop",
    "genome_to_cell",
    "render_generation",
]
