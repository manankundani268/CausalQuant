import numpy as np
import pytest
import torch
from torch import nn

from causalquant.models import CausalConv1d, LSTMNet, TCNNet, fit_predict_proba


def planted(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 20, 2))
    return x, (x[:, -1, 0] > 0).astype(float)  # label = sign of the last day's return


@pytest.mark.parametrize("net", [LSTMNet, TCNNet])
def test_nets_output_one_logit_per_row(net):
    assert net()(torch.randn(7, 20, 2)).shape == (7,)


def test_causal_conv_ignores_the_future():
    torch.manual_seed(0)
    conv = CausalConv1d(2, 4, kernel=3, dilation=2)
    x = torch.randn(1, 2, 20)
    x2 = x.clone()
    x2[:, :, 10:] = torch.randn(1, 2, 10)
    y, y2 = conv(x), conv(x2)
    assert y.shape == (1, 4, 20)
    assert torch.allclose(y[:, :, :10], y2[:, :, :10])
    assert not torch.allclose(y[:, :, 10:], y2[:, :, 10:])


def test_plain_centered_conv_would_leak():
    torch.manual_seed(0)
    conv = nn.Conv1d(2, 4, 3, padding=1)  # centered: output at t uses t+1
    x = torch.randn(1, 2, 20)
    x2 = x.clone()
    x2[:, :, 10:] = torch.randn(1, 2, 10)
    assert not torch.allclose(conv(x)[:, :, :10], conv(x2)[:, :, :10])


def test_tcn_sees_exactly_the_last_15_days():
    torch.manual_seed(0)
    x = torch.randn(1, 20, 2, requires_grad=True)
    TCNNet().eval()(x).sum().backward()
    per_day = x.grad.abs().sum(dim=(0, 2))
    assert per_day[:5].sum() == 0
    assert per_day[5] > 0


def test_lstm_sees_all_20_days():
    torch.manual_seed(0)
    x = torch.randn(1, 20, 2, requires_grad=True)
    LSTMNet().eval()(x).sum().backward()
    assert (x.grad.abs().sum(dim=(0, 2)) > 0).all()


def test_fit_predict_is_reproducible():
    x, y = planted(300, 0)
    a = fit_predict_proba("lstm", x, y, x, seed=3, epochs=3)
    b = fit_predict_proba("lstm", x, y, x, seed=3, epochs=3)
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_different_seeds_give_different_nets():
    x, y = planted(300, 0)
    a = fit_predict_proba("lstm", x, y, x, seed=0, epochs=3)
    c = fit_predict_proba("lstm", x, y, x, seed=1, epochs=3)
    assert not np.allclose(a, c)


@pytest.mark.parametrize("kind", ["lstm", "tcn"])
def test_nets_find_planted_signal(kind):
    xtr, ytr = planted(4000, 0)
    xte, yte = planted(1000, 1)
    p = fit_predict_proba(kind, xtr, ytr, xte, epochs=30)
    assert p[yte == 1].mean() - p[yte == 0].mean() > 0.0
