import json
import random

import pytest

from conftest import (
    brute_force_models,
    extendable_values,
    feasible_sets_agree,
    random_constraint_set,
)

from pishield.categorical_requirements.constraints import Constraints
from pishield.categorical_requirements.resolution import (
    Unsatisfiable,
    _dedup_by_subsumption,
    _is_tautology,
    _subsumes,
    compile_constraints,
    enumerate_models,
    from_json,
    to_dsl,
    to_json,
)
from pishield.categorical_requirements.signed_clauses import (
    SignedClause,
    SignedLiteral,
    parse_constraints,
)


def _compile(cs, **kwargs):
    return Constraints.from_compiled(compile_constraints(cs, **kwargs))


# --------------------------------------------------------------------------
# The central property: compiled feasible sets == brute-force extendable sets
# --------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(25))
def test_feasible_sets_match_brute_force(seed):
    """S_i(a_<i) must be exactly the values extendable to a full model.

    Soundness alone (never admitting a dead end) would let the compiler be
    needlessly restrictive; completeness alone would let it admit violations.
    Asserting equality pins both at once, and is what makes the layer's
    guarantee hold without over-correcting.
    """
    rng = random.Random(seed)
    cs = random_constraint_set(rng)
    models = brute_force_models(cs)

    if not models:
        with pytest.raises(Unsatisfiable):
            compile_constraints(cs)
        return

    constraints = _compile(cs)

    # Walk the prefixes INFER can actually reach: those agreeing with a model.
    for model in models:
        for step, var in enumerate(cs.ordering):
            prior = {
                cs.ordering[i]: model[cs.ordering[i]] for i in range(step)
            }
            assert constraints.feasible_set(step, prior) == extendable_values(
                models, var, prior
            )


@pytest.mark.parametrize('seed', range(25))
def test_unsatisfiable_raised_exactly_when_no_model_exists(seed):
    rng = random.Random(1000 + seed)
    cs = random_constraint_set(rng)
    has_model = bool(brute_force_models(cs))
    try:
        compile_constraints(cs)
    except Unsatisfiable:
        assert not has_model
    else:
        assert has_model


def test_directly_contradictory_set_is_unsatisfiable():
    cs = parse_constraints('var a 2\n[0]:a\n[1]:a\n')
    with pytest.raises(Unsatisfiable):
        compile_constraints(cs)


def test_greedy_walk_never_hits_an_empty_feasible_set():
    # INFER only ever extends a feasible prefix, so it must never dead-end.
    rng = random.Random(7)
    for _ in range(20):
        cs = random_constraint_set(rng)
        if not brute_force_models(cs):
            continue
        constraints = _compile(cs)
        prior = {}
        for step, var in enumerate(cs.ordering):
            feasible = constraints.feasible_set(step, prior)
            assert feasible, f'dead end at step {step}'
            prior[var] = min(feasible)


# --------------------------------------------------------------------------
# Equivalences: different compile paths must agree
# --------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(10))
def test_legacy_and_grouped_enumeration_agree(seed):
    rng = random.Random(200 + seed)
    cs = random_constraint_set(rng)
    if not brute_force_models(cs):
        return
    grouped = _compile(cs)
    legacy = _compile(cs, legacy_enum=True)
    assert feasible_sets_agree(
        grouped, legacy, len(cs.ordering), cs.ordering, cs.var_domains,
        random.Random(seed),
    )


def test_functional_fastpath_agrees_with_general_resolution(monkeypatch, mnist_add_n1):
    # The fast path proves a deterministic-function bucket needs no resolvents.
    # Disabling it must not change a single feasible set.
    cs = parse_constraints(open(mnist_add_n1).read())
    with_fastpath = _compile(cs)
    monkeypatch.setenv('SAT_FUNCTIONAL_FASTPATH', '0')
    without_fastpath = _compile(parse_constraints(open(mnist_add_n1).read()))
    assert feasible_sets_agree(
        with_fastpath, without_fastpath, len(cs.ordering), cs.ordering,
        cs.var_domains, random.Random(0),
    )


@pytest.mark.parametrize('seed', range(8))
def test_smaller_cap_is_a_permissive_relaxation(seed):
    """A capped compile is sound but incomplete: feasible sets only grow.

    The documented trade-off is that a small `cap` never wrongly rejects a
    valid value, but may admit a violating one -- i.e. supersets, never
    subsets.
    """
    rng = random.Random(300 + seed)
    cs = random_constraint_set(rng, n_vars=4, max_domain=3, n_clauses=7)
    if not brute_force_models(cs):
        return
    full = _compile(cs)
    capped = _compile(cs, cap=2)
    probe = random.Random(seed)
    for step in range(len(cs.ordering)):
        for _ in range(8):
            prior = {
                cs.ordering[i]: probe.randrange(cs.var_domains[cs.ordering[i]])
                for i in range(step)
            }
            assert capped.feasible_set(step, prior) >= full.feasible_set(step, prior)


# --------------------------------------------------------------------------
# Clause-level helpers
# --------------------------------------------------------------------------

def test_is_tautology():
    domains = [3, 3]
    full = SignedClause.from_literals([SignedLiteral(0, frozenset({0, 1, 2}))])
    partial = SignedClause.from_literals([SignedLiteral(0, frozenset({0, 1}))])
    assert _is_tautology(full, domains)
    assert not _is_tautology(partial, domains)


def test_subsumes():
    # c1 subsumes c2 when every literal of c1 is implied by one of c2's.
    narrow = SignedClause.from_literals([SignedLiteral(0, frozenset({0}))])
    wide = SignedClause.from_literals([
        SignedLiteral(0, frozenset({0, 1})),
        SignedLiteral(1, frozenset({0})),
    ])
    assert _subsumes(narrow, wide)
    assert not _subsumes(wide, narrow)


def test_dedup_by_subsumption_keeps_only_strongest():
    narrow = SignedClause.from_literals([SignedLiteral(0, frozenset({0}))])
    wide = SignedClause.from_literals([
        SignedLiteral(0, frozenset({0, 1})),
        SignedLiteral(1, frozenset({0})),
    ])
    kept = _dedup_by_subsumption([wide, narrow])
    assert kept == [narrow]


def test_dedup_removes_exact_duplicates():
    clause = SignedClause.from_literals([SignedLiteral(0, frozenset({0}))])
    assert _dedup_by_subsumption([clause, clause]) == [clause]


def test_enumerate_models_matches_brute_force():
    cs = parse_constraints('var a 2\nvar b 2\n[0]:a or [0]:b\n')
    models = enumerate_models(cs.clauses, cs.var_domains)
    assert set(models) == {(0, 0), (0, 1), (1, 0)}


# --------------------------------------------------------------------------
# Serialisation round-trips
# --------------------------------------------------------------------------

def test_json_round_trip(mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    compiled = compile_constraints(cs)
    restored = from_json(json.loads(json.dumps(to_json(compiled))))

    assert restored.var_names == compiled.var_names
    assert restored.var_domains == compiled.var_domains
    assert restored.ordering == compiled.ordering
    assert restored.value_base == compiled.value_base
    assert restored.per_var_clauses == compiled.per_var_clauses


def test_dsl_round_trip_preserves_feasible_sets(mnist_add_n1, tmp_path):
    cs = parse_constraints(open(mnist_add_n1).read())
    compiled = compile_constraints(cs)

    artifact = tmp_path / 'compiled.txt'
    artifact.write_text(to_dsl(compiled))

    original = Constraints.from_compiled(compiled)
    reloaded = Constraints.from_compiled_dsl(artifact)
    assert feasible_sets_agree(
        original, reloaded, len(cs.ordering), cs.ordering, cs.var_domains,
        random.Random(0),
    )


def test_to_dsl_emits_no_comments(mnist_add_n1):
    # The DSL has no comment syntax, so a rendered artifact must not use one.
    compiled = compile_constraints(parse_constraints(open(mnist_add_n1).read()))
    assert '#' not in to_dsl(compiled)


def test_json_round_trip_via_file(mnist_add_n1, tmp_path):
    compiled = compile_constraints(parse_constraints(open(mnist_add_n1).read()))
    path = tmp_path / 'compiled.json'
    path.write_text(json.dumps(to_json(compiled)))

    loaded = Constraints.from_file(path)
    assert loaded.var_domains == compiled.var_domains
    assert loaded.ordering == compiled.ordering


# --------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------

def test_stream_to_writes_a_reparseable_artifact(mnist_add_n1, tmp_path):
    cs = parse_constraints(open(mnist_add_n1).read())
    streamed = tmp_path / 'streamed.txt'
    compiled = compile_constraints(cs, stream_to=streamed)

    text = streamed.read_text()
    assert '#' not in text, 'streamed artifact must stay parseable'

    original = Constraints.from_compiled(compiled)
    reloaded = Constraints.from_compiled_dsl(streamed)
    assert feasible_sets_agree(
        original, reloaded, len(cs.ordering), cs.ordering, cs.var_domains,
        random.Random(0),
    )


def test_stream_to_preserves_value_base(tmp_path):
    cs = parse_constraints('var a 3\nvar b 3\nvalue-base 1\n[1,2]:a or [3]:b\n')
    streamed = tmp_path / 'streamed.txt'
    compile_constraints(cs, stream_to=streamed)
    assert 'value-base 1' in streamed.read_text()


# --------------------------------------------------------------------------
# Compiled structure
# --------------------------------------------------------------------------

def test_compiled_residual_mentions_no_ordered_variables(mnist_add_n1):
    # Every clause must be consumed by the step of its last-ordered variable.
    cs = parse_constraints(open(mnist_add_n1).read())
    compiled = compile_constraints(cs)
    step_of = {v: i for i, v in enumerate(compiled.ordering)}
    for step, bucket in enumerate(compiled.per_var_clauses):
        for clause in bucket:
            assert max(step_of[v] for v in clause.variables) == step


def test_compile_preserves_declarations(mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    compiled = compile_constraints(cs)
    assert compiled.var_names == cs.var_names
    assert compiled.var_domains == cs.var_domains
    assert compiled.ordering == cs.ordering


def test_empty_constraint_set_compiles_to_full_domains():
    cs = parse_constraints('var a 3\nvar b 2\n')
    constraints = _compile(cs)
    assert constraints.feasible_set(0, {}) == frozenset({0, 1, 2})
    assert constraints.feasible_set(1, {0: 0}) == frozenset({0, 1})
