"""Genome + gene-space for the routing/hparam evolutionary search.

A Genome is a routing strategy choice + a dict of hyperparameter genes. The
GeneSpace defines the discrete candidate values each gene can take. These are
pure data (no torch, no cluster) — the evolutionary operators (crossover,
mutate) and the loop consume them, and the HPO launcher (moegpt.hpo) turns an
accepted genome into a Kraken job.

This is the core of the AlphaEvolve-style search distilled from
evolve/parallel_evolve.py into first-class, unit-tested code — the loop itself
stays deterministic given a seeded RNG so runs are reproducible and testable.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Genome:
    """One candidate: a routing strategy + its hyperparameter genes.

    ``routing`` is a moegpt.routing strategy name (or None to mean the default).
    ``genes`` maps gene name -> chosen value (strings, matching the launcher env
    / CLI surface). Frozen + hashable so genomes can key dedup sets.
    """
    routing: Optional[str]
    genes: tuple  # sorted ((name, value), ...) — frozen/hashable view of the gene dict

    @staticmethod
    def of(routing: Optional[str], genes: dict) -> "Genome":
        return Genome(routing=routing, genes=tuple(sorted(genes.items())))

    def gene_dict(self) -> dict:
        return dict(self.genes)

    def get(self, name: str, default=None):
        return self.gene_dict().get(name, default)


@dataclass
class GeneSpace:
    """Discrete search space: each gene -> list of candidate values, + defaults.

    ``routings`` is the pool of routing strategy names the search may pick
    (crossover swaps between two parents' routings; the seed population covers
    them). ``defaults`` fills any gene a partial genome omits.
    """
    genes: dict           # name -> [candidate values]
    defaults: dict        # name -> default value
    routings: list = field(default_factory=list)

    def __post_init__(self):
        if not self.genes:
            raise ValueError("gene space must have at least one gene")
        for name in self.genes:
            if name not in self.defaults:
                raise ValueError(f"gene {name!r} has no default")
            if not self.genes[name]:
                raise ValueError(f"gene {name!r} has no candidate values")

    def random_genome(self, rng: random.Random, routing: Optional[str] = None) -> Genome:
        genes = {k: rng.choice(v) for k, v in self.genes.items()}
        return Genome.of(routing, genes)

    def default_genome(self, routing: Optional[str] = None) -> Genome:
        return Genome.of(routing, dict(self.defaults))

    def seed_population(self) -> list[Genome]:
        """One default-hparam genome per routing in the pool (the gen-0 seeds)."""
        pool = self.routings or [None]
        return [self.default_genome(r) for r in pool]
