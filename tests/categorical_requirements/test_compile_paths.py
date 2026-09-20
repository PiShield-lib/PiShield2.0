"""Tests for the alternative compile paths in `resolution.py`.

The default `compile_constraints` call exercises the serial, file-ordered
route. These cover the paths reached only through environment variables
(parallel workers), the CLI, and the value-symmetry helpers -- all of which
must land on the same constraint semantics as the default route.
"""

import random
import subprocess
import sys

import pytest

from conftest import (
    brute_force_models,
    extendable_values,
    feasible_sets_agree,
    random_constraint_set,
)

from pishield.categorical_requirements.constraints import Constraints
from pishield.categorical_requirements.resolution import (
    _heuristic_elimination_ordering,
    _primal_adjacency,
    compile_constraints,
    permute_clause_values,
    value_generators,
)
from pishield.categorical_requirements.signed_clauses import (
    SignedClause,
    SignedLiteral,
    constraints_satisfied,
    parse_constraints,
)


# --------------------------------------------------------------------------
# Parallel workers
# --------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(6))
def test_parallel_compile_matches_brute_force(monkeypatch, seed):
    """Fanning elimination across workers must not change the result."""
    monkeypatch.setenv('SAT_WORKERS', '4')
    monkeypatch.setenv('SAT_ENUM_PARALLEL_MIN', '1')

    rng = random.Random(900 + seed)
    cs = random_constraint_set(rng)
    models = brute_force_models(cs)
    if not models:
        return

    constraints = Constraints.from_compiled(compile_constraints(cs))
    for model in models:
        for step, var in enumerate(cs.ordering):
            prior = {cs.ordering[i]: model[cs.ordering[i]] for i in range(step)}
            assert constraints.feasible_set(step, prior) == extendable_values(
                models, var, prior
            )


@pytest.mark.parametrize('seed', range(6))
def test_parallel_and_serial_compiles_agree(monkeypatch, seed):
    rng = random.Random(950 + seed)
    cs = random_constraint_set(rng)
    if not brute_force_models(cs):
        return

    serial = Constraints.from_compiled(compile_constraints(cs))
    monkeypatch.setenv('SAT_WORKERS', '4')
    monkeypatch.setenv('SAT_ENUM_PARALLEL_MIN', '1')
    parallel = Constraints.from_compiled(compile_constraints(cs))

    assert feasible_sets_agree(
        serial, parallel, len(cs.ordering), cs.ordering, cs.var_domains,
        random.Random(seed),
    )


# --------------------------------------------------------------------------
# Elimination-ordering heuristics
# --------------------------------------------------------------------------

def test_primal_adjacency_links_co_occurring_variables():
    cs = parse_constraints(
        'var a 2\nvar b 2\nvar c 2\n[0]:a or [0]:b\n[1]:b or [1]:c\n'
    )
    adjacency = _primal_adjacency(cs)
    assert adjacency[0] == {1}
    assert adjacency[1] == {0, 2}
    assert adjacency[2] == {1}


@pytest.mark.parametrize('heuristic', ['min-degree', 'min-fill'])
def test_heuristic_ordering_is_a_permutation(heuristic, mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    ordering = _heuristic_elimination_ordering(cs, heuristic)
    assert sorted(ordering) == list(range(len(cs.var_names)))


@pytest.mark.parametrize('heuristic', ['min-degree', 'min-fill'])
def test_heuristic_ordering_still_satisfies_the_requirements(heuristic):
    """A different elimination order changes the compiled artifact but must
    not change which assignments are admissible."""
    cs = parse_constraints(
        'var a 3\nvar b 3\nvar c 3\n'
        '[0,1]:a or [0]:b\n[1]:b or [2]:c\n[0]:a or [2]:c\n'
    )
    reordered = parse_constraints(
        'var a 3\nvar b 3\nvar c 3\n'
        '[0,1]:a or [0]:b\n[1]:b or [2]:c\n[0]:a or [2]:c\n'
    )
    reordered.ordering = _heuristic_elimination_ordering(reordered, heuristic)

    constraints = Constraints.from_compiled(compile_constraints(reordered))
    models = brute_force_models(cs)
    assert models

    for model in models:
        for step, var in enumerate(reordered.ordering):
            prior = {
                reordered.ordering[i]: model[reordered.ordering[i]]
                for i in range(step)
            }
            assert constraints.feasible_set(step, prior) == extendable_values(
                models, var, prior
            )


def test_unknown_heuristic_is_rejected(mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    with pytest.raises(ValueError, match='unknown heuristic'):
        _heuristic_elimination_ordering(cs, 'min-something')


# --------------------------------------------------------------------------
# Value-symmetry helpers
# --------------------------------------------------------------------------

def test_value_generators_are_permutations():
    for perm in value_generators(4):
        assert sorted(perm) == [0, 1, 2, 3]


def test_permute_clause_values_relabels_every_literal():
    clause = SignedClause.from_literals([
        SignedLiteral(0, frozenset({0, 1})),
        SignedLiteral(1, frozenset({2})),
    ])
    swapped = permute_clause_values(clause, (1, 0, 2))
    assert swapped.get(0) == frozenset({0, 1})   # {0,1} is closed under a swap
    assert swapped.get(1) == frozenset({2})


def test_permute_clause_values_is_invertible():
    clause = SignedClause.from_literals([SignedLiteral(0, frozenset({0, 2}))])
    perm = (2, 0, 1)
    inverse = tuple(perm.index(i) for i in range(len(perm)))
    assert permute_clause_values(
        permute_clause_values(clause, perm), inverse
    ) == clause


# --------------------------------------------------------------------------
# Command-line interface
# --------------------------------------------------------------------------

def _run_cli(*args):
    return subprocess.run(
        [sys.executable, '-m',
         'pishield.categorical_requirements.resolution', *args],
        capture_output=True, text=True,
    )


def test_cli_compiles_to_dsl(mnist_add_n1, tmp_path):
    out = tmp_path / 'compiled.txt'
    result = _run_cli(mnist_add_n1, str(out), '--quiet')

    assert result.returncode == 0, result.stderr
    assert out.exists()
    assert 'Compiled' in result.stdout

    cs = parse_constraints(open(mnist_add_n1).read())
    original = Constraints.from_compiled(compile_constraints(cs))
    reloaded = Constraints.from_compiled_dsl(out)
    assert feasible_sets_agree(
        original, reloaded, len(cs.ordering), cs.ordering, cs.var_domains,
        random.Random(0),
    )


def test_cli_compiles_to_json(mnist_add_n1, tmp_path):
    out = tmp_path / 'compiled.json'
    result = _run_cli(mnist_add_n1, str(out), '--quiet')

    assert result.returncode == 0, result.stderr
    loaded = Constraints.from_file(out)
    assert loaded.var_domains == [10, 10, 10, 10]


def test_cli_print_ordering(mnist_add_n1, tmp_path):
    result = _run_cli(mnist_add_n1, str(tmp_path / 'unused.txt'),
                      '--print-ordering', '--quiet')
    assert result.returncode == 0, result.stderr
    # Printed first-eliminated to last, i.e. the reverse of the file ordering
    # `a_1 b_1 s_1 s_0`.
    assert result.stdout.split() == ['s_0', 's_1', 'b_1', 'a_1']


@pytest.mark.parametrize('heuristic', ['min-degree', 'min-fill'])
def test_cli_heuristic_ordering(mnist_add_n1, tmp_path, heuristic):
    result = _run_cli(mnist_add_n1, str(tmp_path / 'unused.txt'),
                      '--ordering', heuristic, '--print-ordering', '--quiet')
    assert result.returncode == 0, result.stderr
    assert sorted(result.stdout.split()) == ['a_1', 'b_1', 's_0', 's_1']


def test_cli_reports_unsatisfiable(tmp_path):
    source = tmp_path / 'unsat.txt'
    source.write_text('var a 2\n[0]:a\n[1]:a\n')
    result = _run_cli(str(source), str(tmp_path / 'out.txt'), '--quiet')

    assert result.returncode == 1
    assert 'UNSAT' in result.stdout


def test_cli_legacy_enum_matches_default(tmp_path):
    source = tmp_path / 'req.txt'
    source.write_text(
        'var a 3\nvar b 3\nvar c 3\n'
        '[0,1]:a or [0]:b\n[1]:b or [2]:c\n[0]:a or [2]:c\n'
    )
    default_out = tmp_path / 'default.txt'
    legacy_out = tmp_path / 'legacy.txt'
    assert _run_cli(str(source), str(default_out), '--quiet').returncode == 0
    assert _run_cli(str(source), str(legacy_out), '--quiet',
                    '--legacy-enum').returncode == 0

    cs = parse_constraints(source.read_text())
    assert feasible_sets_agree(
        Constraints.from_compiled_dsl(default_out),
        Constraints.from_compiled_dsl(legacy_out),
        len(cs.ordering), cs.ordering, cs.var_domains, random.Random(0),
    )


def test_cli_verbose_diagnostics_go_to_stdout(mnist_add_n1, tmp_path):
    result = _run_cli(mnist_add_n1, str(tmp_path / 'compiled.txt'))
    assert result.returncode == 0, result.stderr
    assert '# compile:' in result.stdout


def test_cli_output_artifact_carries_no_comments(mnist_add_n1, tmp_path):
    # Diagnostics are '#'-prefixed on stdout; none of that may reach the
    # artifact, which has to stay parseable.
    out = tmp_path / 'compiled.txt'
    assert _run_cli(mnist_add_n1, str(out)).returncode == 0
    assert '#' not in out.read_text()


def test_cli_capped_compile_is_permissive(tmp_path):
    source = tmp_path / 'req.txt'
    source.write_text(
        'var a 3\nvar b 3\nvar c 3\n'
        '[0,1]:a or [0]:b\n[1]:b or [2]:c\n[0]:a or [2]:c\n'
    )
    full_out = tmp_path / 'full.txt'
    capped_out = tmp_path / 'capped.txt'
    assert _run_cli(str(source), str(full_out), '--quiet').returncode == 0
    assert _run_cli(str(source), str(capped_out), '--quiet',
                    '--cap', '2').returncode == 0

    cs = parse_constraints(source.read_text())
    full = Constraints.from_compiled_dsl(full_out)
    capped = Constraints.from_compiled_dsl(capped_out)
    probe = random.Random(0)
    for step in range(len(cs.ordering)):
        for _ in range(8):
            prior = {
                cs.ordering[i]: probe.randrange(cs.var_domains[cs.ordering[i]])
                for i in range(step)
            }
            assert capped.feasible_set(step, prior) >= full.feasible_set(step, prior)
