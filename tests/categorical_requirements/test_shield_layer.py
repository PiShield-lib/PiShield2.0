import random

import pytest
import torch

from conftest import brute_force_models, random_constraint_set

from pishield.categorical_requirements.casper_layer import CasperLayer
from pishield.categorical_requirements.compiled_layer import (
    CompiledConstraintLayer,
)
from pishield.categorical_requirements.constraints import Constraints
from pishield.categorical_requirements.functional_compiled_layer import (
    FunctionalCompiledConstraintLayer,
)
from pishield.categorical_requirements.functional_dag_compile import (
    NotFunctionalDAG,
    compile_functional_dag,
)
from pishield.categorical_requirements.resolution import compile_constraints
from pishield.categorical_requirements.shield_layer import ShieldLayer
from pishield.categorical_requirements.signed_clauses import (
    constraints_satisfied,
    parse_constraints,
)

MNIST_DOMAINS = [10, 10, 10, 10]
MNIST_TOTAL = sum(MNIST_DOMAINS)


def var_starts(domains):
    starts = [0]
    for domain in domains[:-1]:
        starts.append(starts[-1] + domain)
    return starts


def decode(tensor, domains):
    """Per-variable argmax of a concatenated (B, sum(domains)) tensor."""
    starts = var_starts(domains)
    return torch.stack(
        [
            tensor[:, starts[v]: starts[v] + domains[v]].argmax(dim=1)
            for v in range(len(domains))
        ],
        dim=1,
    )


def random_probs(batch, domains, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.softmax(
        torch.randn(batch, sum(domains), generator=generator), dim=1
    )


def one_hot(values, domains):
    probs = torch.zeros(len(values), sum(domains))
    starts = var_starts(domains)
    for row, assignment in enumerate(values):
        for var, value in enumerate(assignment):
            probs[row, starts[var] + value] = 1.0
    return probs


# --------------------------------------------------------------------------
# The guarantee: corrected output always satisfies the requirements
# --------------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(15))
def test_output_satisfies_the_requirements(seed):
    """The whole point of the layer: whatever the network predicts, every
    output row satisfies every requirement."""
    rng = random.Random(500 + seed)
    cs = random_constraint_set(rng, n_vars=4, max_domain=3, n_clauses=6)
    if not brute_force_models(cs):
        return

    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))
    probs = random_probs(32, cs.var_domains, seed=seed)
    adjusted, _ = layer(probs)

    predictions = decode(adjusted, cs.var_domains)
    for row in range(predictions.shape[0]):
        assignment = {v: int(predictions[row, v]) for v in range(len(cs.var_domains))}
        assert constraints_satisfied(cs.clauses, assignment)


@pytest.mark.parametrize('seed', range(10))
def test_reported_assignments_match_the_output_argmax(seed):
    rng = random.Random(700 + seed)
    cs = random_constraint_set(rng, n_vars=4, max_domain=3, n_clauses=6)
    if not brute_force_models(cs):
        return

    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))
    adjusted, info = layer(random_probs(16, cs.var_domains, seed=seed))

    predictions = decode(adjusted, cs.var_domains)
    for row, assignment in enumerate(info['final_assignments']):
        for var, value in assignment.items():
            assert int(predictions[row, var]) == value


def test_feasible_predictions_are_left_untouched():
    """A prediction that already satisfies the requirements must pass through
    bit-identically -- the layer corrects, it does not perturb."""
    cs = parse_constraints('var a 2\nvar b 2\n[0]:a or [0]:b\n')
    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))

    # (0, 0), (0, 1) and (1, 0) all satisfy the clause.
    probs = one_hot([(0, 0), (0, 1), (1, 0)], cs.var_domains)
    adjusted, info = layer(probs)

    assert torch.equal(adjusted, probs)
    assert info['total_constraints_applied'] == 0
    assert info['total_l2_distance'] == pytest.approx(0.0)


def test_infeasible_prediction_is_corrected():
    cs = parse_constraints('var a 2\nvar b 2\n[0]:a or [0]:b\n')
    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))

    probs = one_hot([(1, 1)], cs.var_domains)  # violates the clause
    adjusted, info = layer(probs)

    predictions = decode(adjusted, cs.var_domains)
    assert constraints_satisfied(
        cs.clauses, {0: int(predictions[0, 0]), 1: int(predictions[0, 1])}
    )
    assert info['total_constraints_applied'] > 0
    assert info['total_l2_distance'] > 0


# --------------------------------------------------------------------------
# MNIST-Add: the end-to-end semantic check
# --------------------------------------------------------------------------

def test_mnist_add_produces_the_correct_sum(mnist_add_n1):
    """The requirements encode a + b == 10 * s_0 + s_1, so the corrected
    digits must actually add up."""
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    adjusted = layer(random_probs(64, MNIST_DOMAINS, seed=11))

    # Declaration order is a_1, b_1, s_0, s_1.
    predictions = decode(adjusted, MNIST_DOMAINS)
    for row in range(predictions.shape[0]):
        a, b, tens, units = (int(x) for x in predictions[row])
        assert a + b == 10 * tens + units


def test_mnist_add_leaves_the_input_digits_alone(mnist_add_n1):
    # a_1 and b_1 come first in the ordering and are unconstrained by
    # anything earlier, so the layer must never move them.
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    probs = random_probs(32, MNIST_DOMAINS, seed=12)
    adjusted = layer(probs)
    assert torch.equal(adjusted[:, :20], probs[:, :20])


def test_mnist_add_output_satisfies_the_raw_clauses(mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    predictions = decode(layer(random_probs(32, MNIST_DOMAINS, seed=13)),
                         MNIST_DOMAINS)
    for row in range(predictions.shape[0]):
        assignment = {v: int(predictions[row, v]) for v in range(4)}
        assert constraints_satisfied(cs.clauses, assignment)


# --------------------------------------------------------------------------
# ShieldLayer construction
# --------------------------------------------------------------------------

def test_num_variables_counts_columns_not_variables(mnist_add_n1):
    # 4 categorical variables, but 40 columns -- passing 4 must fail loudly.
    with pytest.raises(Exception, match='does not match the requirements file'):
        ShieldLayer(num_variables=4, requirements_filepath=mnist_add_n1)


def test_unknown_ordering_choice_is_rejected(mnist_add_n1):
    with pytest.raises(Exception, match='Unknown ordering_choice'):
        ShieldLayer(num_variables=MNIST_TOTAL,
                    requirements_filepath=mnist_add_n1,
                    ordering_choice='shuffled')


def test_given_ordering_is_taken_from_the_file(mnist_add_n1):
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    # The file declares `ordering a_1 b_1 s_1 s_0`; declaration order differs.
    assert layer.ordering == [0, 1, 3, 2]


def test_random_ordering_still_satisfies_the_requirements(mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    random.seed(5)
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1,
                        ordering_choice='random')
    predictions = decode(layer(random_probs(16, MNIST_DOMAINS, seed=14)),
                         MNIST_DOMAINS)
    for row in range(predictions.shape[0]):
        assignment = {v: int(predictions[row, v]) for v in range(4)}
        assert constraints_satisfied(cs.clauses, assignment)


def test_shield_layer_exposes_last_info(mnist_add_n1):
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    assert layer.last_info is None
    layer(random_probs(4, MNIST_DOMAINS, seed=15))
    assert layer.last_info is not None
    assert 'projection_loss' in layer.last_info


# --------------------------------------------------------------------------
# Tensor contract
# --------------------------------------------------------------------------

def test_output_shape_matches_input(mnist_add_n1):
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    probs = random_probs(7, MNIST_DOMAINS, seed=16)
    assert layer(probs).shape == probs.shape


def test_wrong_column_count_is_rejected():
    cs = parse_constraints('var a 2\nvar b 2\n[0]:a or [0]:b\n')
    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))
    with pytest.raises(AssertionError, match='columns'):
        layer(torch.rand(3, 5))


def test_empty_batch():
    cs = parse_constraints('var a 2\nvar b 2\n[0]:a or [0]:b\n')
    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))
    adjusted, info = layer(torch.zeros(0, 4))
    assert adjusted.shape == (0, 4)
    assert info['final_assignments'] == []
    assert info['total_constraints_applied'] == 0


def test_dtype_is_preserved():
    cs = parse_constraints('var a 2\nvar b 2\n[0]:a or [0]:b\n')
    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))
    adjusted, _ = layer(one_hot([(1, 1)], cs.var_domains).double())
    assert adjusted.dtype == torch.float64


def test_unconstrained_variables_pass_through():
    cs = parse_constraints('var a 2\nvar b 2\n')
    layer = CasperLayer(Constraints.from_compiled(compile_constraints(cs)))
    probs = random_probs(4, [2, 2], seed=17)
    adjusted, info = layer(probs)
    assert torch.equal(adjusted, probs)
    assert info['total_constraints_applied'] == 0


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

def test_info_counters_are_internally_consistent(mnist_add_n1):
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    layer(random_probs(24, MNIST_DOMAINS, seed=18))
    info = layer.last_info

    assert sum(info['n_projected_per_var']) == info['total_constraints_applied']
    assert info['l2_per_var'].shape == (24, 4)
    assert info['total_l2_distance'] == pytest.approx(
        float(info['l2_per_var'].sum()), rel=1e-5
    )
    assert info['avg_l2_per_sample'] == pytest.approx(
        info['total_l2_distance'] / 24, rel=1e-5
    )
    assert len(info['final_assignments']) == 24


# --------------------------------------------------------------------------
# Autograd
# --------------------------------------------------------------------------

def test_gradients_reach_the_input(mnist_add_n1):
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    probs = random_probs(8, MNIST_DOMAINS, seed=19).requires_grad_(True)
    layer(probs)
    loss = layer.last_info['projection_loss']

    assert loss.requires_grad
    loss.backward()
    assert probs.grad is not None
    assert torch.isfinite(probs.grad).all()
    assert probs.grad.abs().sum() > 0


def test_gradients_flow_through_the_corrected_output(mnist_add_n1):
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1)
    probs = random_probs(8, MNIST_DOMAINS, seed=20).requires_grad_(True)
    layer(probs).sum().backward()
    assert probs.grad is not None
    assert torch.isfinite(probs.grad).all()


# --------------------------------------------------------------------------
# CUDA mirrors
# --------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_output_satisfies_the_requirements_cuda(mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1).to('cuda')
    probs = random_probs(16, MNIST_DOMAINS, seed=21).to('cuda')
    predictions = decode(layer(probs).cpu(), MNIST_DOMAINS)
    for row in range(predictions.shape[0]):
        assignment = {v: int(predictions[row, v]) for v in range(4)}
        assert constraints_satisfied(cs.clauses, assignment)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_gradients_reach_the_input_cuda(mnist_add_n1):
    layer = ShieldLayer(num_variables=MNIST_TOTAL,
                        requirements_filepath=mnist_add_n1).to('cuda')
    probs = random_probs(4, MNIST_DOMAINS, seed=22).to('cuda').requires_grad_(True)
    layer(probs)
    layer.last_info['projection_loss'].backward()
    assert probs.grad is not None


# --------------------------------------------------------------------------
# CompiledConstraintLayer: auxiliary variables
# --------------------------------------------------------------------------

def test_compiled_layer_drives_auxiliary_variables(mnist_add_n1):
    """Variables past `variable_ranges` have no neural head. The layer feeds
    them uniform priors and INFER forces them to their derived values -- here,
    the two sum digits derived from a and b."""
    layer = CompiledConstraintLayer(mnist_add_n1, variable_ranges=[10, 10])

    probs = one_hot([(7, 8), (3, 4), (9, 9)], [10, 10])
    adjusted, info = layer(probs)

    assert adjusted.shape == (3, 20)
    for row, (a, b) in enumerate([(7, 8), (3, 4), (9, 9)]):
        assignment = info['final_assignments'][row]
        # Declaration order: a_1, b_1, s_0 (tens), s_1 (units).
        assert a + b == 10 * assignment[2] + assignment[3]


def test_compiled_layer_excludes_auxiliary_edits_from_metrics(mnist_add_n1):
    # a and b are never corrected, so all the edit mass is auxiliary and the
    # reported (real-variable) distance must be zero.
    layer = CompiledConstraintLayer(mnist_add_n1, variable_ranges=[10, 10])
    _, info = layer(one_hot([(7, 8)], [10, 10]))
    assert info['total_l2_distance'] == pytest.approx(0.0)
    assert info['total_constraints_applied'] == 0


def test_compiled_layer_rejects_mismatched_variable_ranges(mnist_add_n1):
    with pytest.raises(ValueError, match='leading domains'):
        CompiledConstraintLayer(mnist_add_n1, variable_ranges=[10, 5])


def test_compiled_layer_rejects_wrong_column_count(mnist_add_n1):
    layer = CompiledConstraintLayer(mnist_add_n1, variable_ranges=[10, 10])
    with pytest.raises(AssertionError, match='columns'):
        layer(torch.rand(2, 40))


# --------------------------------------------------------------------------
# FunctionalCompiledConstraintLayer
# --------------------------------------------------------------------------

def test_functional_layer_agrees_with_casper(mnist_add_n1):
    """The lookup-table fast path must be a pure optimisation: same artifact,
    same corrections."""
    functional = FunctionalCompiledConstraintLayer(
        mnist_add_n1, variable_ranges=MNIST_DOMAINS
    )
    casper = CompiledConstraintLayer(
        mnist_add_n1, variable_ranges=MNIST_DOMAINS
    )

    probs = random_probs(32, MNIST_DOMAINS, seed=23)
    functional_out, _ = functional(probs)
    casper_out, _ = casper(probs)

    assert torch.equal(
        decode(functional_out, MNIST_DOMAINS), decode(casper_out, MNIST_DOMAINS)
    )


def test_functional_layer_rejects_mismatched_variable_ranges(mnist_add_n1):
    with pytest.raises(ValueError, match='leading domains'):
        FunctionalCompiledConstraintLayer(
            mnist_add_n1, variable_ranges=[10, 5, 10, 10]
        )


def test_functional_layer_rejects_wrong_column_count(mnist_add_n1):
    layer = FunctionalCompiledConstraintLayer(
        mnist_add_n1, variable_ranges=MNIST_DOMAINS
    )
    with pytest.raises(ValueError, match='probability columns'):
        layer(torch.rand(2, 39))


def test_functional_layer_refuses_an_oversized_table(mnist_add_n1):
    with pytest.raises(ValueError, match='lookup table'):
        FunctionalCompiledConstraintLayer(
            mnist_add_n1, variable_ranges=MNIST_DOMAINS, max_table_entries=10
        )


# --------------------------------------------------------------------------
# functional_dag_compile
# --------------------------------------------------------------------------

def test_functional_dag_accepts_the_mnist_encoding(mnist_add_n1):
    cs = parse_constraints(open(mnist_add_n1).read())
    compiled = compile_functional_dag(cs)
    assert compiled.var_names == cs.var_names
    assert compiled.ordering == cs.ordering


def test_functional_dag_rejects_a_non_functional_set():
    # A plain disjunction is not a deterministic function of its parents.
    cs = parse_constraints('var a 2\nvar b 2\n[0]:a or [0]:b\n')
    with pytest.raises(NotFunctionalDAG):
        compile_functional_dag(cs)


def test_functional_dag_rejects_a_partial_function():
    # Only one of the two possible values of `a` gets an output for `b`.
    cs = parse_constraints('var a 2\nvar b 2\nordering a b\n[1]:a or [0]:b\n')
    with pytest.raises(NotFunctionalDAG, match='not total'):
        compile_functional_dag(cs)


# --------------------------------------------------------------------------
# Defensive error paths
# --------------------------------------------------------------------------

def test_empty_feasible_set_is_reported_not_silently_accepted():
    """If a feasibility source ever dead-ends, INFER must say so loudly rather
    than emit a violating assignment. A `from_function` source makes the
    situation reachable; a full compile should never produce it."""
    constraints = Constraints.from_function(
        lambda step, prior, domain: [] if step == 1 else range(domain),
        var_domains=[2, 2],
    )
    layer = CasperLayer(constraints)
    with pytest.raises(RuntimeError, match='empty feasible set'):
        layer(torch.rand(1, 4))


def test_from_function_drives_the_layer():
    # b is forced to equal a, expressed as a callable rather than clauses.
    constraints = Constraints.from_function(
        lambda step, prior, domain: [prior[0]] if step == 1 else range(domain),
        var_domains=[3, 3],
        neighbours={0: [], 1: [0]},
    )
    layer = CasperLayer(constraints)
    adjusted, _ = layer(one_hot([(2, 0), (1, 1), (0, 2)], [3, 3]))
    predictions = decode(adjusted, [3, 3])
    assert (predictions[:, 0] == predictions[:, 1]).all()


def test_functional_layer_rejects_a_non_total_bucket(tmp_path):
    # `b` is pinned only when a == 1, so its lookup table cannot be built.
    source = tmp_path / 'partial.txt'
    source.write_text('var a 2\nvar b 2\nordering a b\n[1]:a or [0]:b\n')
    with pytest.raises(ValueError, match='not a total function'):
        FunctionalCompiledConstraintLayer(source, variable_ranges=[2, 2])


def test_compiled_dsl_skips_empty_clauses(tmp_path):
    # A blank-bodied artifact must load rather than crash on the empty clause.
    source = tmp_path / 'req.txt'
    source.write_text('var a 2\nvar b 2\nordering a b\n')
    constraints = Constraints.from_compiled_dsl(source)
    assert constraints.feasible_set(0, {}) == frozenset({0, 1})


# --------------------------------------------------------------------------
# functional_dag_compile: rejection reasons
# --------------------------------------------------------------------------

def test_functional_dag_rejects_a_non_singleton_output():
    cs = parse_constraints(
        'var a 2\nvar b 2\nordering a b\n[0]:a or [0,1]:b\n'
    )
    with pytest.raises(NotFunctionalDAG, match='non-singleton output'):
        compile_functional_dag(cs)


def test_functional_dag_rejects_inconsistent_parents():
    cs = parse_constraints(
        'var a 2\nvar b 2\nvar c 2\nordering a b c\n'
        '[0]:a or [0]:c\n[0]:a or [0]:b or [1]:c\n'
    )
    with pytest.raises(NotFunctionalDAG, match='inconsistent parents'):
        compile_functional_dag(cs)


def test_functional_dag_rejects_a_non_trigger_literal():
    # A trigger literal must exclude exactly one parent value; [0] of a
    # 3-valued domain excludes two.
    cs = parse_constraints(
        'var a 3\nvar b 2\nordering a b\n[0]:a or [0]:b\n'
    )
    with pytest.raises(NotFunctionalDAG, match='non-trigger literal'):
        compile_functional_dag(cs)


def test_functional_dag_rejects_a_non_deterministic_bucket():
    # The same trigger (a == 1) demands two different values of b.
    cs = parse_constraints(
        'var a 2\nvar b 2\nordering a b\n[0]:a or [0]:b\n[0]:a or [1]:b\n'
    )
    with pytest.raises(NotFunctionalDAG, match='not deterministic'):
        compile_functional_dag(cs)


@pytest.mark.parametrize('eps', [0.0, -0.5])
def test_shield_layer_rejects_a_non_positive_eps(mnist_add_n1, eps):
    with pytest.raises(ValueError, match='eps must be positive'):
        ShieldLayer(num_variables=MNIST_TOTAL,
                    requirements_filepath=mnist_add_n1, eps=eps)


def test_uncompiled_artifact_is_sound_but_may_dead_end(tmp_path):
    """`from_compiled_dsl` assumes its input is a compile fixpoint.

    Fed a raw requirements file it buckets clauses by last-ordered variable
    without eliminating, which leaves the feasible sets too permissive. That
    is still sound -- every original clause is checked at some step, so no
    violating assignment can be emitted -- but the greedy walk can commit to
    an unextendable prefix and dead-end. Compilation is exactly what removes
    that possibility.
    """
    source = tmp_path / 'raw.txt'
    source.write_text(
        'var a 2\nvar b 2\nvar c 2\nordering a b c\n'
        '[0]:a or [0]:b\n[1]:b or [0]:c\n[0]:a or [1]:c\n'
    )
    cs = parse_constraints(source.read_text())

    proper = Constraints.from_compiled(compile_constraints(cs))
    as_if_compiled = Constraints.from_compiled_dsl(source)

    # The uncompiled artifact admits a value the compile rules out.
    assert proper.feasible_set(0, {}) == frozenset({0})
    assert as_if_compiled.feasible_set(0, {}) == frozenset({0, 1})

    layer = CasperLayer(as_if_compiled)
    probs = one_hot([(1, 0, 0)], [2, 2, 2])
    with pytest.raises(RuntimeError, match='empty feasible set'):
        layer(probs)
