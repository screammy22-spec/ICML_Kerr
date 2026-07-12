import pytest


def test_hybrid_fno_forward_shape_and_finiteness():
    """Build a minimal hFNO and validate a CPU forward pass.

    The test protects the five-channel input contract, scalar-field output
    shape, finite activations, and creation of trainable model parameters.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("neuralop")
    from src.hybrid_fno import build_hybrid_fno, count_parameters

    config = {
        "fno": {
            "modes_t": 2,
            "modes_x": 2,
            "hidden_channels": 4,
            "n_layers": 1,
            "domain_padding": 0.0,
            "positional_embedding": "grid",
        }
    }
    model = build_hybrid_fno(config).cpu().eval()
    inputs = torch.randn(2, 5, 8, 8)
    with torch.no_grad():
        outputs = model(inputs)

    assert outputs.shape == (2, 1, 8, 8)
    assert torch.isfinite(outputs).all()
    assert count_parameters(model) > 0
