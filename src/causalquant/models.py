import torch
from torch import nn


class LSTMNet(nn.Module):
    """1 layer, hidden 16, final hidden state -> one logit."""

    def __init__(self, n_in=2, hidden=16):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (batch, time, channels)
        _, (h, _) = self.lstm(x)
        return self.out(h[-1]).squeeze(-1)


class CausalConv1d(nn.Module):
    """Convolution that pads on the left only, so output at t never sees t+1."""

    def __init__(self, c_in, c_out, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x):  # x: (batch, channels, time)
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCNNet(nn.Module):
    """3 causal conv layers (8 channels, kernel 3, dilations 1,2,4), last step -> one logit."""

    def __init__(self, n_in=2, channels=8, kernel=3, dilations=(1, 2, 4)):
        super().__init__()
        layers, c = [], n_in
        for d in dilations:
            layers += [CausalConv1d(c, channels, kernel, d), nn.ReLU()]
            c = channels
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(channels, 1)

    def forward(self, x):  # x: (batch, time, channels)
        h = self.net(x.transpose(1, 2))
        return self.out(h[:, :, -1]).squeeze(-1)


def fit_predict_proba(
    kind, x_train, y_train, x_test, seed=0, epochs=20, lr=0.001, weight_decay=0.0001, batch=256
):
    """Train one fixed net on the training rows and return P(label = 1) for x_test.

    Channels are standardised with the TRAINING rows' mean and std only.
    kind is "lstm" or "tcn". epochs and the rest are pre-registered defaults.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mean = x_train.mean(axis=(0, 1))
    std = x_train.std(axis=(0, 1)) + 1e-8
    xt = torch.tensor((x_train - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    xs = torch.tensor((x_test - mean) / std, dtype=torch.float32)
    model = {"lstm": LSTMNet, "tcn": TCNNet}[kind]()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), batch):
            idx = order[i : i + batch]
            opt.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(xs)).numpy()
