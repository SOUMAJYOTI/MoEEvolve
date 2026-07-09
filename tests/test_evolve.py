"""Basic evolution tests for moegpt.evolve — all torch-free, run anywhere.

Covers the core EA primitives (genome/genespace, crossover, mutate, elite
selection) and a full EvolutionLoop with a stub evaluator that proves the search
is deterministic and converges toward the best genome. No cluster / torch.
"""

from __future__ import annotations

import random

import pytest

from moegpt.evolve import (
    EvolutionLoop,
    GeneSpace,
    Genome,
    Individual,
    crossover,
    mutate,
    next_generation,
    select_elites,
)


def _space():
    return GeneSpace(
        genes={"lr": ["6e-4", "8e-4", "1e-3"], "topk": ["4", "8"], "wd": ["0.1", "0.2"]},
        defaults={"lr": "8e-4", "topk": "8", "wd": "0.1"},
        routings=["baseline", "sigmoid_auxfree", "sinkhorn_bal"],
    )


# --------------------------------------------------------------------------- #
# genome / gene space
# --------------------------------------------------------------------------- #

def test_genome_hashable_and_roundtrip():
    g = Genome.of("baseline", {"lr": "8e-4", "topk": "8"})
    assert g.gene_dict() == {"lr": "8e-4", "topk": "8"}
    assert g.get("lr") == "8e-4" and g.get("missing", "d") == "d"
    # frozen + hashable (can key a dedup set)
    assert len({g, Genome.of("baseline", {"topk": "8", "lr": "8e-4"})}) == 1  # order-independent


def test_genespace_validation():
    with pytest.raises(ValueError, match="at least one gene"):
        GeneSpace(genes={}, defaults={})
    with pytest.raises(ValueError, match="no default"):
        GeneSpace(genes={"lr": ["1"]}, defaults={})
    with pytest.raises(ValueError, match="no candidate"):
        GeneSpace(genes={"lr": []}, defaults={"lr": "1"})


def test_seed_population_one_per_routing():
    space = _space()
    seeds = space.seed_population()
    assert len(seeds) == 3
    assert {s.routing for s in seeds} == {"baseline", "sigmoid_auxfree", "sinkhorn_bal"}
    # all at default hparams
    for s in seeds:
        assert s.gene_dict() == space.defaults


# --------------------------------------------------------------------------- #
# operators
# --------------------------------------------------------------------------- #

def test_crossover_deterministic_and_gene_provenance():
    space = _space()
    a = Genome.of("baseline", {"lr": "6e-4", "topk": "4", "wd": "0.1"})
    b = Genome.of("sinkhorn_bal", {"lr": "1e-3", "topk": "8", "wd": "0.2"})
    # deterministic given the same seed
    c1 = crossover(random.Random(1), a, b, space, mutate_prob=0.0)
    c2 = crossover(random.Random(1), a, b, space, mutate_prob=0.0)
    assert c1 == c2
    # with mutation off, every child gene comes from one of the two parents
    for name, val in c1.gene_dict().items():
        assert val in (a.get(name), b.get(name))
    # routing is one of the two parents' routings
    assert c1.routing in ("baseline", "sinkhorn_bal")


def test_crossover_routing_inherits_from_a_when_no_swap():
    space = _space()
    a = Genome.of("baseline", dict(space.defaults))
    b = Genome.of("sinkhorn_bal", dict(space.defaults))
    # routing_swap_prob=0 -> always inherit a's routing
    for seed in range(20):
        c = crossover(random.Random(seed), a, b, space, mutate_prob=0.0, routing_swap_prob=0.0)
        assert c.routing == "baseline"


def test_mutate_changes_only_requested_gene_count():
    space = _space()
    g = space.default_genome("baseline")
    m = mutate(random.Random(0), g, space, n_genes=1)
    diffs = [k for k in space.genes if m.get(k) != g.get(k)]
    assert len(diffs) <= 1  # at most one gene changed (resample may pick the same value)
    assert m.routing == "baseline"


def test_select_elites_orders_and_drops_nan():
    pool = [
        Individual(Genome.of("a", {}), 3.0),
        Individual(Genome.of("b", {}), 1.0),
        Individual(Genome.of("c", {}), float("nan")),
        Individual(Genome.of("d", {}), 2.0),
    ]
    top2 = select_elites(pool, 2)
    assert [i.fitness for i in top2] == [1.0, 2.0]   # ascending, NaN dropped
    assert all(i.fitness == i.fitness for i in top2)


def test_next_generation_size_and_needs_elites():
    space = _space()
    with pytest.raises(ValueError, match="at least one elite"):
        next_generation(random.Random(0), [], space, 5)
    elites = [Individual(space.default_genome("baseline"), 1.0),
              Individual(space.default_genome("sinkhorn_bal"), 2.0)]
    kids = next_generation(random.Random(0), elites, space, 10)
    assert len(kids) == 10
    assert all(isinstance(k, Genome) for k in kids)


# --------------------------------------------------------------------------- #
# the loop (stub evaluator)
# --------------------------------------------------------------------------- #

def _target_fitness(target: Genome):
    """A stub evaluator: fitness = number of genes differing from a target genome
    (+ a routing penalty). Lower is better; the target scores 0. Deterministic."""
    td = target.gene_dict()

    def evaluate(genomes):
        out = {}
        for g in genomes:
            gd = g.gene_dict()
            dist = sum(1 for k in td if gd.get(k) != td[k])
            dist += 0 if g.routing == target.routing else 1
            out[g] = float(dist)
        return out

    return evaluate


def test_loop_is_deterministic():
    space = _space()
    target = Genome.of("sinkhorn_bal", {"lr": "6e-4", "topk": "4", "wd": "0.2"})
    ev = _target_fitness(target)
    a = EvolutionLoop(space, ev, pop_size=8, n_elites=4, seed=42).run(4)
    b = EvolutionLoop(space, ev, pop_size=8, n_elites=4, seed=42).run(4)
    assert a.genome == b.genome and a.fitness == b.fitness


def test_loop_improves_toward_target():
    space = _space()
    target = Genome.of("sinkhorn_bal", {"lr": "6e-4", "topk": "4", "wd": "0.2"})
    loop = EvolutionLoop(space, _target_fitness(target), pop_size=12, n_elites=5, seed=7)
    # best after gen 0 (seeds only)
    loop.step()
    gen0_best = loop.best.fitness
    # run several more generations; the elite best must not get worse and should improve
    loop.run(6)
    assert loop.best.fitness <= gen0_best
    # with a reachable target and enough generations it should find it exactly (fitness 0)
    assert loop.best.fitness == 0.0
    assert loop.best.genome == target


def test_loop_carries_elites_no_regression():
    """Elites persist across generations — the best fitness is monotone non-increasing."""
    space = _space()
    target = Genome.of("baseline", {"lr": "1e-3", "topk": "8", "wd": "0.1"})
    loop = EvolutionLoop(space, _target_fitness(target), pop_size=10, n_elites=4, seed=3)
    bests = []
    for _ in range(5):
        loop.step()
        bests.append(loop.best.fitness)
    assert all(bests[i + 1] <= bests[i] for i in range(len(bests) - 1))


def test_loop_handles_dropped_evaluations():
    """Evaluator omitting some genomes (crashed jobs) must not break the loop."""
    space = _space()
    target = Genome.of("baseline", dict(space.defaults))
    base = _target_fitness(target)

    def flaky(genomes):
        res = base(genomes)
        # drop every other genome (simulate crashed/dropped jobs)
        return {g: f for i, (g, f) in enumerate(res.items()) if i % 2 == 0}

    loop = EvolutionLoop(space, flaky, pop_size=8, n_elites=3, seed=1)
    best = loop.run(3)
    assert best is not None and best.fitness == best.fitness  # not NaN


# --------------------------------------------------------------------------- #
# cluster bridge (genome -> HPO Kraken YAML)
# --------------------------------------------------------------------------- #

def test_genome_to_cell_maps_sweep_and_env():
    from moegpt.evolve import genome_to_cell

    g = Genome.of("sigmoid_auxfree", {"lr": "6e-4", "bs": "512", "wd": "0.2",
                                      "topk": "8", "bias_update_rate": "1e-3"})
    cell, env = genome_to_cell(g, prefix="soumajs-evo", index=3, max_steps=260)
    assert cell.lr == 6e-4 and cell.batch_size == 512 and cell.weight_decay == 0.2
    assert cell.max_steps == 260
    # routing + non-sweep genes become container env vars
    assert env["PERFGPT_ROUTING"] == "sigmoid_auxfree"
    assert env["MOEEVOLVE_TOPK"] == "8"
    assert env["MOEEVOLVE_BIAS_UPDATE_RATE"] == "1e-3"
    assert len(cell.tag) <= 54


def test_render_generation_writes_launchable_yamls(tmp_path):
    from moegpt.evolve import render_generation
    from moegpt.hpo import LauncherConfig

    space = _space()
    genomes = [space.default_genome("baseline"),
               space.default_genome("sinkhorn_bal"),
               Genome.of("sigmoid_auxfree", {"lr": "6e-4", "bs": "256", "wd": "0.1",
                                             "bias_update_rate": "1e-3"})]
    cfg = LauncherConfig(workdir="/path/to/data/evo_run",
                         metrics_dir="/path/to/data/evo_run/metrics",
                         out_dir=str(tmp_path / "yamls"))
    manifest = render_generation(genomes, cfg, prefix="soumajs-evo", max_steps=260)
    import os

    assert os.path.isfile(manifest)
    # one YAML per genome, each with the right routing env
    with open(manifest) as f:
        rows = f.read().splitlines()
    assert len(rows) == 1 + 3  # header + 3 genomes
    auxfree_yaml = [line.split("\t")[-1] for line in rows[1:] if "sigmoid_auxfree" in line][0]
    y = open(auxfree_yaml).read()
    assert 'PERFGPT_ROUTING' in y and '"sigmoid_auxfree"' in y
    assert 'MOEEVOLVE_BIAS_UPDATE_RATE' in y and '"1e-3"' in y
    assert "--lr 0.0006" in y and "--max-steps 260" in y
    # the baseline genome's YAML should NOT force a routing env (uses default)
    base_yaml = [line.split("\t")[-1] for line in rows[1:] if "\tbaseline\t" in line][0]
    yb = open(base_yaml).read()
    assert "PERFGPT_ROUTING" in yb and '"baseline"' in yb


def test_render_generation_long_prefix_stays_unique(tmp_path):
    """A long prefix must NOT collapse distinct genomes: the suffix (index +
    routing + lr) is preserved and the prefix is truncated, so tags stay unique
    and render_generation succeeds (vs the tail-truncation collision bug)."""
    from moegpt.evolve import render_generation
    from moegpt.hpo import LauncherConfig

    space = _space()
    genomes = [space.default_genome("baseline"),
               space.default_genome("sinkhorn_bal"),
               space.default_genome("sigmoid_auxfree")]
    cfg = LauncherConfig(workdir="/w", metrics_dir="/w/m", out_dir=str(tmp_path / "y"))
    manifest = render_generation(genomes, cfg,
                                 prefix="soumajs-very-long-evo-run-prefix-phase-2", max_steps=50)
    with open(manifest) as f:
        tags = [line.split("\t")[0] for line in f.read().splitlines()[1:]]
    assert len(set(tags)) == len(tags)              # no collision
    assert all(len(t) <= 54 for t in tags)


def test_genome_to_cell_raises_when_suffix_alone_too_long():
    """If even the distinguishing suffix exceeds the job-name limit, fail loud."""
    from moegpt.evolve import genome_to_cell

    g = Genome.of("a-routing-name-so-absurdly-long-it-alone-blows-the-54-char-limit", {"lr": "6e-4"})
    with pytest.raises(ValueError, match="exceeds"):
        genome_to_cell(g, prefix="p", index=0, max_steps=50)


def test_bridge_gene_env_only_maps_honored_genes():
    """Every gene in the bridge's _GENE_ENV must map to an env var the trainer
    reads — guards against evolving a no-op knob (silent confound)."""
    from moegpt.evolve.cluster import _GENE_ENV

    # These are the MOEEVOLVE_* env vars train.py consumes for MoE geometry/loss
    # + routing knobs (kept in sync with train.py).
    honored = {
        "MOEEVOLVE_TOPK", "MOEEVOLVE_N_SHARED", "MOEEVOLVE_EXPERT_HIDDEN",
        "MOEEVOLVE_AUX_COEFF", "MOEEVOLVE_CAP_FACTOR", "MOEEVOLVE_BIAS_UPDATE_RATE",
        "MOEEVOLVE_SINKHORN_ITERS", "MOEEVOLVE_SINKHORN_EPS",
    }
    assert set(_GENE_ENV.values()) <= honored
