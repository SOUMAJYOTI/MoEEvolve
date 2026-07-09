"""EvolutionLoop: the generational search driver (evaluator-injected).

The loop is EVALUATOR-AGNOSTIC: it takes a callable ``evaluate(list[Genome]) ->
dict[Genome, float]`` (lower fitness = better). That keeps the search logic
torch-free and unit-testable with a stub evaluator, while the real run injects a
cluster evaluator that renders per-genome Kraken YAMLs (via moegpt.hpo), fans
them out, harvests the FSX metrics, and returns fitness. The old
parallel_evolve.py fused the loop with kubectl/kraken shelling into one
un-testable script and a fragile long-lived poller; this separates concerns.

Deterministic given a seeded RNG. State (elites + history) is a plain dict so a
run is serializable/resumable by the caller.
"""

from __future__ import annotations

import random
from typing import Callable

from .genome import GeneSpace, Genome
from .operators import Individual, next_generation, select_elites

# evaluate: given a batch of genomes, return {genome: fitness} (lower better).
# Genomes with no result (crashed / dropped) may be omitted from the dict.
Evaluator = Callable[[list], dict]


class EvolutionLoop:
    def __init__(self, space: GeneSpace, evaluate: Evaluator, *, pop_size: int = 15,
                 n_elites: int = 6, mutate_prob: float = 0.2, routing_swap_prob: float = 0.3,
                 seed: int = 0):
        if pop_size < 1:
            raise ValueError("pop_size must be >= 1")
        if n_elites < 1:
            raise ValueError("n_elites must be >= 1")
        self.space = space
        self.evaluate = evaluate
        self.pop_size = pop_size
        self.n_elites = n_elites
        self.mutate_prob = mutate_prob
        self.routing_swap_prob = routing_swap_prob
        self.rng = random.Random(seed)
        self.elites: list[Individual] = []
        self.history: list[dict] = []
        self.gen = 0

    def _propose(self) -> list[Genome]:
        """Gen 0 = the seed population (one per routing at default hparams);
        later gens = crossover children of the elite pool."""
        if self.gen == 0 or not self.elites:
            seeds = self.space.seed_population()
            if self.pop_size < len(seeds):
                # Truncating drops routings from gen 0 — those strategies are then
                # never seeded, biasing the search against them. Warn loudly.
                import warnings
                warnings.warn(
                    f"pop_size={self.pop_size} < {len(seeds)} seed routings; "
                    f"{len(seeds) - self.pop_size} routing(s) will not be seeded",
                    stacklevel=2,
                )
            # pad to pop_size (extra slots get random genomes for diversity)
            while len(seeds) < self.pop_size:
                seeds.append(self.space.random_genome(self.rng, self.rng.choice(self.space.routings or [None])))
            return seeds[:self.pop_size]
        return next_generation(self.rng, self.elites, self.space, self.pop_size,
                               mutate_prob=self.mutate_prob, routing_swap_prob=self.routing_swap_prob)

    def step(self) -> list[Individual]:
        """Run one generation: propose -> evaluate -> merge into the elite pool.
        Returns the updated elite list."""
        genomes = self._propose()
        results = self.evaluate(genomes)                       # {genome: fitness}
        newcomers = [Individual(genome=g, fitness=f) for g, f in results.items()]
        # merge with existing elites (carry their fitness, no re-eval) and keep top-k
        self.elites = select_elites(self.elites + newcomers, self.n_elites)
        for ind in newcomers:
            self.history.append({"gen": self.gen, "routing": ind.genome.routing,
                                 "genes": ind.genome.gene_dict(), "fitness": ind.fitness})
        self.gen += 1
        return self.elites

    def run(self, n_generations: int) -> Individual:
        """Run n generations; return the best individual found (lowest fitness)."""
        for _ in range(n_generations):
            self.step()
        if not self.elites:
            raise RuntimeError("no individuals survived evaluation")
        return self.elites[0]

    @property
    def best(self) -> Individual:
        return self.elites[0] if self.elites else None
