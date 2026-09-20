import json
import random

import pytest

from conftest import feasible_sets_agree

from pishield.categorical_requirements.constraints import (
    Constraints,
    compute_levels,
)
from pishield.categorical_requirements.resolution import (
    compile_constraints,
    to_dsl,
    to_json,
)
from pishield.categorical_requirements.signed_clauses import parse_constraints

SIMPLE = 'var a 2\nvar b 3\nvar c 2\n[0]:a or [1,2]:b\n[1]:b or [0]:c\n'


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------

def test_bare_constructor_is_rejected():
    with pytest.raises(TypeError, match='from_file'):
        Constraints()


def test_from_text():
    constraints = Constraints.from_text(SIMPLE)
    assert constraints.var_domains == [2, 3, 2]
    assert constraints.ordering == [0, 1, 2]


def test_from_file_txt(tmp_path):
    path = tmp_path / 'requirements.txt'
    path.write_text(SIMPLE)
    assert Constraints.from_file(path).var_domains == [2, 3, 2]


def test_from_file_json(tmp_path):
    compiled = compile_constraints(parse_constraints(SIMPLE))
    path = tmp_path / 'compiled.json'
    path.write_text(json.dumps(to_json(compiled)))
    assert Constraints.from_file(path).var_domains == [2, 3, 2]


def test_from_file_accepts_str_and_path(tmp_path):
    path = tmp_path / 'requirements.txt'
    path.write_text(SIMPLE)
    assert (Constraints.from_file(str(path)).var_domains
            == Constraints.from_file(path).var_domains)


def test_from_text_and_from_compiled_agree():
    cs = parse_constraints(SIMPLE)
    a = Constraints.from_text(SIMPLE)
    b = Constraints.from_compiled(compile_constraints(cs))
    assert feasible_sets_agree(
        a, b, len(cs.ordering), cs.ordering, cs.var_domains, random.Random(0)
    )


def test_from_compiled_dsl_skips_re_elimination(tmp_path):
    """Loading a compiled artifact must reproduce it without recompiling.

    `from_compiled_dsl` re-buckets clauses by their last-ordered variable
    instead of running elimination again, so it has to land on the same
    feasible sets as the compile it came from.
    """
    cs = parse_constraints(SIMPLE)
    compiled = compile_constraints(cs)
    path = tmp_path / 'compiled.txt'
    path.write_text(to_dsl(compiled))

    assert feasible_sets_agree(
        Constraints.from_compiled(compiled),
        Constraints.from_compiled_dsl(path),
        len(cs.ordering), cs.ordering, cs.var_domains, random.Random(0),
    )


# --------------------------------------------------------------------------
# from_function
# --------------------------------------------------------------------------

def test_from_function_calls_the_callable():
    seen = []

    def fn(step, prior, domain):
        seen.append((step, dict(prior), domain))
        return range(domain)

    constraints = Constraints.from_function(fn, var_domains=[2, 3])
    assert constraints.feasible_set(1, {0: 1}) == frozenset({0, 1, 2})
    assert seen == [(1, {0: 1}, 3)]


def test_from_function_enforces_a_dependency():
    # b must equal a: a one-line feasibility function instead of clauses.
    constraints = Constraints.from_function(
        lambda step, prior, domain: [prior[0]] if step == 1 else range(domain),
        var_domains=[3, 3],
    )
    assert constraints.feasible_set(1, {0: 2}) == frozenset({2})


def test_from_function_defaults_to_declaration_ordering():
    constraints = Constraints.from_function(
        lambda step, prior, domain: range(domain), var_domains=[2, 2, 2]
    )
    assert constraints.ordering == [0, 1, 2]


def test_from_function_honours_explicit_ordering():
    constraints = Constraints.from_function(
        lambda step, prior, domain: range(domain),
        var_domains=[2, 2, 2],
        ordering=[2, 0, 1],
    )
    assert constraints.ordering == [2, 0, 1]


def test_from_function_without_neighbours_is_fully_sequential():
    # Unknown dependencies must be treated as the worst case: every variable
    # depends on every earlier one, so no two can share a level.
    constraints = Constraints.from_function(
        lambda step, prior, domain: range(domain), var_domains=[2, 2, 2]
    )
    assert constraints.neighbours[2] == frozenset({0, 1})
    assert constraints.ordering_levels == [[0], [1], [2]]


def test_from_function_with_neighbours_allows_parallel_levels():
    constraints = Constraints.from_function(
        lambda step, prior, domain: range(domain),
        var_domains=[2, 2, 2],
        neighbours={0: [], 1: [], 2: [0]},
    )
    assert constraints.ordering_levels == [[0, 1], [2]]


# --------------------------------------------------------------------------
# neighbours / levelisation
# --------------------------------------------------------------------------

def test_neighbours_are_symmetric():
    constraints = Constraints.from_text(SIMPLE)
    for var, nbrs in constraints.neighbours.items():
        for other in nbrs:
            assert var in constraints.neighbours[other]


def test_neighbours_excludes_unconstrained_pairs():
    # a and c never share a clause, so neither is the other's neighbour.
    constraints = Constraints.from_text(
        'var a 2\nvar b 2\nvar c 2\n[0]:a or [0]:b\n[1]:b or [1]:c\n'
    )
    assert 2 not in constraints.neighbours[0]
    assert 0 not in constraints.neighbours[2]


def test_compute_levels_groups_independent_variables():
    # Two disjoint pairs: {0,1} and {2,3}. Each pair must be split across
    # levels, but the pairs can be processed side by side.
    neighbours = {0: [1], 1: [0], 2: [3], 3: [2]}
    assert compute_levels([0, 1, 2, 3], neighbours) == [[0, 2], [1, 3]]


def test_compute_levels_is_sequential_for_a_chain():
    neighbours = {0: [1], 1: [0, 2], 2: [1]}
    assert compute_levels([0, 1, 2], neighbours) == [[0], [1], [2]]


def test_compute_levels_puts_unconstrained_variables_in_one_level():
    assert compute_levels([0, 1, 2], {0: [], 1: [], 2: []}) == [[0, 1, 2]]


def test_levels_are_a_partition_of_the_ordering():
    constraints = Constraints.from_text(SIMPLE)
    flattened = [v for level in constraints.ordering_levels for v in level]
    assert sorted(flattened) == sorted(constraints.ordering)


def test_every_variable_follows_its_earlier_neighbours():
    """The levelisation must not let a variable be projected before a
    neighbour it depends on -- that would break INFER's invariant that a
    correction only ever reads already-corrected variables."""
    constraints = Constraints.from_text(SIMPLE)
    level_of = {
        var: i
        for i, level in enumerate(constraints.ordering_levels)
        for var in level
    }
    position = {v: i for i, v in enumerate(constraints.ordering)}
    for var, nbrs in constraints.neighbours.items():
        for other in nbrs:
            if position[other] < position[var]:
                assert level_of[other] < level_of[var]
