"""Shared helpers for the categorical requirements tests.

The suite leans on brute force as its oracle: `brute_force_models` enumerates
every total assignment satisfying a constraint set, and the compiled feasible
sets are checked against it. That keeps the tests independent of how
`resolution.py` derives its per-variable clauses.
"""

import itertools
import os
import random

import pytest

from pishield.categorical_requirements.signed_clauses import (
    ConstraintSet,
    SignedClause,
    SignedLiteral,
    clause_satisfied,
)

DATA_DIR = os.path.join(
    os.path.dirname(__file__), '..', '..', 'data', 'categorical_requirements'
)

MNIST_ADD_N1 = os.path.join(DATA_DIR, 'mnist_add_n1.txt')


@pytest.fixture
def mnist_add_n1():
    """Path to the MNIST-Add N=1 example requirements file."""
    return MNIST_ADD_N1


def random_constraint_set(
    rng: random.Random,
    n_vars: int = 4,
    max_domain: int = 3,
    n_clauses: int = 6,
    max_arity: int = 3,
) -> ConstraintSet:
    """Build a random signed-clause constraint set.

    Every literal gets a proper non-empty subset of its variable's domain, so
    no clause is trivially tautological. The ordering is a random permutation,
    which exercises elimination orders other than declaration order.
    """
    domains = [rng.randint(2, max_domain) for _ in range(n_vars)]
    clauses = []
    for _ in range(n_clauses):
        arity = rng.randint(1, min(max_arity, n_vars))
        literals = []
        for var in rng.sample(range(n_vars), arity):
            n_values = rng.randint(1, domains[var] - 1)
            values = frozenset(rng.sample(range(domains[var]), n_values))
            literals.append(SignedLiteral(var, values))
        clauses.append(SignedClause.from_literals(literals))
    ordering = list(range(n_vars))
    rng.shuffle(ordering)
    return ConstraintSet(
        var_names=[f'v{i}' for i in range(n_vars)],
        var_domains=domains,
        clauses=clauses,
        ordering=ordering,
    )


def brute_force_models(cs: ConstraintSet) -> list[dict[int, int]]:
    """Every total assignment satisfying every clause of `cs`."""
    n = len(cs.var_domains)
    models = []
    for values in itertools.product(*(range(d) for d in cs.var_domains)):
        assignment = {i: values[i] for i in range(n)}
        if all(clause_satisfied(c, assignment) for c in cs.clauses):
            models.append(assignment)
    return models


def extendable_values(
    models: list[dict[int, int]], var: int, prior: dict[int, int]
) -> set[int]:
    """Values of `var` that appear in some model agreeing with `prior`.

    This is the exact set the compiled feasible set should equal: a value is
    feasible iff the partial assignment can still be completed to a model.
    """
    return {
        m[var] for m in models
        if all(m[k] == v for k, v in prior.items())
    }


def feasible_sets_agree(a, b, n_steps: int, ordering, domains, rng, n_probes=8):
    """True iff two `Constraints` objects give identical feasible sets.

    Probes each step with random prior assignments over the already-ordered
    variables, which is what INFER actually queries.
    """
    for step in range(n_steps):
        for _ in range(n_probes):
            prior = {
                ordering[i]: rng.randrange(domains[ordering[i]])
                for i in range(step)
            }
            if a.feasible_set(step, prior) != b.feasible_set(step, prior):
                return False
    return True
