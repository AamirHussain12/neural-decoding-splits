import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from model import NeuralTransformer   # noqa: E402


def test_forward_shapes_and_attention_is_reachable():
    model = NeuralTransformer(n_channels=17, n_times=385, patch_len=32)
    model.eval()          # attention is only read in eval mode; dropout would rescale it
    x = torch.randn(8, 17, 385)
    logits = model(x)
    assert logits.shape == (8, 2)

    logits, attn = model(x, return_attn=True)
    n_patches = 385 // 32
    assert attn.shape == (8, n_patches, n_patches)
    assert torch.allclose(attn.sum(-1), torch.ones(8, n_patches), atol=1e-4)


def test_attention_is_a_distribution_only_in_eval_mode():
    """Guards the mistake this test itself made first: reading weights while training."""
    model = NeuralTransformer(17, 385)
    x = torch.randn(4, 17, 385)
    model.train()
    _, attn_train = model(x, return_attn=True)
    model.eval()
    _, attn_eval = model(x, return_attn=True)
    n_patches = 385 // 32
    assert not torch.allclose(attn_train.sum(-1), torch.ones(4, n_patches), atol=1e-3)
    assert torch.allclose(attn_eval.sum(-1), torch.ones(4, n_patches), atol=1e-4)


def test_same_seed_gives_the_same_model():
    torch.manual_seed(1)
    a = NeuralTransformer(17, 385)
    torch.manual_seed(1)
    b = NeuralTransformer(17, 385)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_model_stays_small():
    model = NeuralTransformer(17, 385)
    assert model.n_params() < 200_000, model.n_params()
