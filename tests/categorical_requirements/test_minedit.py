import pytest
import torch

from pishield.categorical_requirements.minedit import MinEditL2

EPS = 1e-3


def _probs(batch, n_categories, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.softmax(
        torch.randn(batch, n_categories, generator=generator), dim=1
    )


# --------------------------------------------------------------------------
# Positive head: force argmax == target
# --------------------------------------------------------------------------

@pytest.mark.parametrize('n_categories', [2, 3, 5, 10])
def test_positive_head_makes_target_the_argmax(n_categories):
    layer = MinEditL2(n_categories, eps=EPS)
    probs = _probs(64, n_categories, seed=n_categories)
    for target in range(n_categories):
        adjusted, _, _ = layer(probs, target_category=target, is_positive=True)
        assert (adjusted.argmax(dim=1) == target).all()


@pytest.mark.parametrize('n_categories', [2, 3, 5, 10])
def test_positive_head_enforces_the_eps_margin(n_categories):
    layer = MinEditL2(n_categories, eps=EPS)
    probs = _probs(64, n_categories, seed=n_categories)
    for target in range(n_categories):
        adjusted, _, _ = layer(probs, target_category=target, is_positive=True)
        others = torch.cat(
            [adjusted[:, :target], adjusted[:, target + 1:]], dim=1
        )
        margin = adjusted[:, target].unsqueeze(1) - others
        # Allow a float-precision slack below the requested margin.
        assert (margin >= EPS - 1e-6).all()


def test_positive_head_conserves_mass():
    layer = MinEditL2(5, eps=EPS)
    probs = _probs(32, 5, seed=1)
    adjusted, _, _ = layer(probs, target_category=2, is_positive=True)
    assert torch.allclose(adjusted.sum(dim=1), probs.sum(dim=1), atol=1e-6)


def test_positive_head_is_a_no_op_when_already_dominant():
    # Target already leads by more than eps: nothing should move.
    probs = torch.tensor([[0.1, 0.8, 0.1]])
    adjusted, l2, n_active = MinEditL2(3, eps=EPS)(
        probs, target_category=1, is_positive=True
    )
    assert torch.equal(adjusted, probs)
    assert l2.item() == pytest.approx(0.0)
    assert n_active.item() == 0


def test_positive_head_reports_the_l2_distance_it_moved():
    layer = MinEditL2(4, eps=EPS)
    probs = _probs(16, 4, seed=2)
    adjusted, l2, _ = layer(probs, target_category=0, is_positive=True)
    assert torch.allclose(l2, torch.linalg.vector_norm(adjusted - probs, dim=1),
                          atol=1e-6)


def test_positive_head_leaves_inactive_categories_untouched():
    # Categories already well below the target are outside the active set.
    probs = torch.tensor([[0.45, 0.5, 0.05]])
    adjusted, _, _ = MinEditL2(3, eps=EPS)(
        probs, target_category=0, is_positive=True
    )
    assert adjusted[0, 2].item() == pytest.approx(0.05)


def test_rows_are_projected_independently():
    layer = MinEditL2(4, eps=EPS)
    probs = _probs(8, 4, seed=3)
    together, _, _ = layer(probs, target_category=1, is_positive=True)
    for row in range(probs.shape[0]):
        alone, _, _ = layer(probs[row:row + 1], target_category=1,
                            is_positive=True)
        assert torch.allclose(together[row:row + 1], alone, atol=1e-6)


def test_positive_head_moves_no_further_than_a_trivial_feasible_point():
    """The closed form is a single-pass active-set heuristic, documented as an
    upper bound on the exact L2 projection rather than the optimum. It must at
    least beat the trivial feasible point (a one-hot at the target)."""
    layer = MinEditL2(5, eps=EPS)
    probs = _probs(32, 5, seed=4)
    target = 3
    adjusted, l2, _ = layer(probs, target_category=target, is_positive=True)
    onehot = torch.zeros_like(probs)
    onehot[:, target] = 1.0
    trivial = torch.linalg.vector_norm(onehot - probs, dim=1)
    assert (l2 <= trivial + 1e-6).all()


# --------------------------------------------------------------------------
# Negative head: force argmax != forbidden
# --------------------------------------------------------------------------

@pytest.mark.parametrize('n_categories', [2, 3, 5])
def test_negative_head_avoids_the_forbidden_category(n_categories):
    layer = MinEditL2(n_categories, eps=EPS)
    probs = _probs(64, n_categories, seed=10 + n_categories)
    for forbidden in range(n_categories):
        adjusted, _, _ = layer(probs, target_category=forbidden,
                               is_positive=False)
        assert (adjusted.argmax(dim=1) != forbidden).all()


def test_negative_head_is_a_no_op_when_already_compliant():
    probs = torch.tensor([[0.1, 0.8, 0.1]])
    adjusted, l2, _ = MinEditL2(3, eps=EPS)(
        probs, target_category=0, is_positive=False
    )
    assert torch.equal(adjusted, probs)
    assert l2.item() == pytest.approx(0.0)


def test_negative_head_promotes_the_runner_up():
    probs = torch.tensor([[0.5, 0.3, 0.2]])
    adjusted, _, _ = MinEditL2(3, eps=EPS)(
        probs, target_category=0, is_positive=False
    )
    assert adjusted.argmax(dim=1).item() == 1


def test_negative_head_handles_a_mixed_batch():
    # Rows 0 and 2 violate; row 1 already complies and must not move.
    probs = torch.tensor([
        [0.6, 0.3, 0.1],
        [0.2, 0.7, 0.1],
        [0.5, 0.1, 0.4],
    ])
    adjusted, l2, _ = MinEditL2(3, eps=EPS)(
        probs, target_category=0, is_positive=False
    )
    assert (adjusted.argmax(dim=1) != 0).all()
    assert torch.equal(adjusted[1], probs[1])
    assert l2[1].item() == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Autograd
# --------------------------------------------------------------------------

def test_gradients_flow_through_the_projection():
    layer = MinEditL2(4, eps=EPS)
    probs = _probs(8, 4, seed=5).requires_grad_(True)
    adjusted, l2, _ = layer(probs, target_category=2, is_positive=True)
    l2.sum().backward()
    assert probs.grad is not None
    assert torch.isfinite(probs.grad).all()


def test_projection_preserves_dtype():
    layer = MinEditL2(3, eps=EPS)
    probs = _probs(4, 3, seed=6).double()
    adjusted, _, _ = layer(probs, target_category=0, is_positive=True)
    assert adjusted.dtype == torch.float64


def test_empty_batch_is_handled():
    layer = MinEditL2(3, eps=EPS)
    probs = torch.zeros(0, 3)
    adjusted, l2, _ = layer(probs, target_category=0, is_positive=True)
    assert adjusted.shape == (0, 3)
    assert l2.shape == (0,)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('is_positive', [True, False])
def test_both_heads_preserve_dtype(dtype, is_positive):
    """Regression: the negative head allocated its accumulators without a
    dtype, so a float64 input crashed in `index_copy` (float32 destination,
    float64 source)."""
    layer = MinEditL2(3, eps=EPS)
    probs = torch.tensor([[0.6, 0.3, 0.1]], dtype=dtype)
    adjusted, l2, _ = layer(probs, target_category=0, is_positive=is_positive)
    assert adjusted.dtype == dtype
    assert l2.dtype == dtype


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_negative_head_no_op_path_preserves_dtype(dtype):
    # The early return when no row violates takes a separate allocation path.
    layer = MinEditL2(3, eps=EPS)
    probs = torch.tensor([[0.1, 0.8, 0.1]], dtype=dtype)
    adjusted, l2, _ = layer(probs, target_category=0, is_positive=False)
    assert adjusted.dtype == dtype
    assert l2.dtype == dtype


def test_negative_head_float64_mixed_batch():
    layer = MinEditL2(3, eps=EPS)
    probs = torch.tensor([
        [0.6, 0.3, 0.1],
        [0.2, 0.7, 0.1],
        [0.5, 0.1, 0.4],
    ], dtype=torch.float64)
    adjusted, l2, _ = layer(probs, target_category=0, is_positive=False)
    assert adjusted.dtype == torch.float64
    assert (adjusted.argmax(dim=1) != 0).all()
    assert l2[1].item() == pytest.approx(0.0)


@pytest.mark.parametrize('eps', [0.0, -1e-3, -0.5])
def test_non_positive_eps_is_rejected(eps):
    """Regression: a non-positive margin silently voided the guarantee.

    At eps=0 the target is only tied with the active set and loses the argmax
    on index; a negative eps demotes it outright. Either way the layer emitted
    violating predictions with no error, so construction must fail instead.
    """
    with pytest.raises(ValueError, match='eps must be positive'):
        MinEditL2(3, eps=eps)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_default_eps_clears_the_float_precision_floor(dtype):
    """The margin has to survive the working dtype's rounding.

    A positive-but-tiny eps is accepted at construction yet can vanish in
    float32 (eps <= 1e-8 leaves the target tied and losing the argmax on
    index). The package default, 1e-3, must sit well clear of that floor in
    both dtypes -- this is what makes the validated `eps > 0` bound adequate
    in practice.
    """
    layer = MinEditL2(3, eps=1e-3)
    probs = torch.tensor([[0.5, 0.2, 0.3]], dtype=dtype)
    adjusted, _, _ = layer(probs, target_category=2, is_positive=True)
    assert adjusted.argmax(dim=1).item() == 2
    assert adjusted[0, 2] - adjusted[0, 0] >= 1e-3 - 1e-6
