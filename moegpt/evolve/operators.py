"""Evolutionary operators: uniform crossover + gene mutation + elite selection.

Pure functions over Genome / GeneSpace (deterministic given a seeded RNG), so
the whole search is reproducible and unit-testable without a cluster or torch.
Distilled from evolve/parallel_evolve.py crossover()/selection.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .genome import GeneSpace, Genome


def crossover(rng: random.Random, a: Genome, b: Genome, space: GeneSpace,
              mutate_prob: float = 0.2, routing_swap_prob: float = 0.3) -> Genome:
    """Uniform crossover of two parents + per-gene mutation.

    Each child gene is drawn from parent a or b (uniform); with prob
    ``mutate_prob`` it is instead resampled from the gene's candidate set. The
    routing strategy is inherited from the fitter parent ``a`` unless a
    ``routing_swap_prob`` coin flips to ``b`` (recombine a router onto other
    hparams). Missing genes fall back to the space defaults.
    """
    ad, bd = a.gene_dict(), b.gene_dict()
    child = {}
    for name in space.genes:
        pick = rng.choice([ad.get(name, space.defaults[name]),
                           bd.get(name, space.defaults[name])])
        if rng.random() < mutate_prob:
            pick = rng.choice(space.genes[name])
        child[name] = pick
    routing = a.routing if rng.random() >= routing_swap_prob else b.routing
    return Genome.of(routing, child)


def mutate(rng: random.Random, g: Genome, space: GeneSpace, n_genes: int = 1) -> Genome:
    """Resample ``n_genes`` randomly-chosen genes from their candidate sets."""
    d = g.gene_dict()
    for name in space.defaults:
        d.setdefault(name, space.defaults[name])
    names = list(space.genes)
    for name in rng.sample(names, min(n_genes, len(names))):
        d[name] = rng.choice(space.genes[name])
    return Genome.of(g.routing, d)


@dataclass
class Individual:
    """A genome + its evaluated fitness (lower is better)."""
    genome: Genome
    fitness: float
    meta: Optional[dict] = None


def select_elites(pool: list[Individual], k: int) -> list[Individual]:
    """Top-k individuals by fitness (ascending — lower is better), NaNs dropped.

    Ties break by genome content (routing, then genes) so the elite ordering —
    and hence loop.best — is deterministic regardless of the evaluator's result
    insertion order (a real cluster evaluator returns jobs in completion order).
    """
    valid = [p for p in pool if p.fitness == p.fitness]  # drop NaN
    return sorted(valid, key=lambda p: (p.fitness, p.genome.routing or "", p.genome.genes))[:k]


def next_generation(rng: random.Random, elites: list[Individual], space: GeneSpace,
                    pop_size: int, *, mutate_prob: float = 0.2,
                    routing_swap_prob: float = 0.3) -> list[Genome]:
    """Produce ``pop_size`` children by crossing over pairs of elites.

    Elites are sampled as parents (a = the fitter of the pair, so routing is
    inherited from the better parent). Requires a non-empty elite pool.
    """
    if not elites:
        raise ValueError("need at least one elite to breed the next generation")
    children = []
    while len(children) < pop_size:
        if len(elites) >= 2:
            p, q = rng.sample(elites, 2)
        else:
            p = q = elites[0]
        # a = fitter parent (lower fitness) so its routing is the default inheritance
        a, b = (p, q) if p.fitness <= q.fitness else (q, p)
        children.append(crossover(rng, a.genome, b.genome, space,
                                   mutate_prob=mutate_prob, routing_swap_prob=routing_swap_prob))
    return children
