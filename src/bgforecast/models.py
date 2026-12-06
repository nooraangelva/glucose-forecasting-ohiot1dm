"""
Forecasting and risk models.

Every model follows the same autoregressive recipe required by the project:

    history x_{t-L+1..t}  ->  G_{t+1}  ->  G_{t+2}  ->  ...  ->  G_{t+H}

At each step a *one-step* model predicts the change of glucose for the next
5 minutes. The prediction is appended to the input (together with the
covariates known at time t) and fed back for the next step.

Models (simple -> advanced)
- LinearARForecaster  : linear regression on the flattened window (baseline)
- GRU backbone        : recurrent network, carries its hidden state through
                        the rollout (natural autoregression for RNNs)
- TCN backbone        : dilated causal convolutions over a sliding window
- Transformer backbone: self-attention over a sliding window

For the risk task the same backbone is reused and the regression head is
replaced with a classification head (2 sigmoid outputs: hypo, hyper).
"""
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LinearRegression


# ===========================================================================
# 1. Linear regression baseline
# ===========================================================================
class LinearARForecaster:
    """
    One-step linear regression applied recursively.

    Input:  flattened history window (L * F values)
    Output: glucose change from G_t to G_{t+1}
    The rollout shifts the window by one step, inserts the prediction as the
    newest glucose value and the covariates known at time t.
    """

    def __init__(self):
        # ordinary least squares (ridge regularisation brought no benefit, see notebook 03)
        self.model = LinearRegression()

    def fit(self, X, y):
        """
        :param X: scaled history (N, L, F)
        :param y: scaled future glucose (N, H), only y[:, 0] is used
        """
        # Predict the *change* G_{t+1} - G_t instead of the level: the change is small and
        # centred on zero, so the model does not have to relearn "glucose stays similar".
        target = y[:, 0] - X[:, -1, 0]
        # flatten (N, L, F) -> (N, L*F): every lag of every feature is one regression input
        self.model.fit(X.reshape(len(X), -1), target)
        return self

    def predict(self, X, future, horizon):
        """
        Autoregressive rollout.

        :param X: scaled history (N, L, F)
        :param future: scaled covariates (N, H, F) known at time t
        :param horizon: number of steps to predict
        :return: scaled predictions (N, horizon)
        """
        window = X.copy()
        preds = np.zeros((len(X), horizon), dtype=np.float32)
        for k in range(horizon):
            # next glucose = current (possibly already predicted) glucose + predicted change
            g_next = window[:, -1, 0] + self.model.predict(window.reshape(len(window), -1))
            preds[:, k] = g_next
            # Build the input row of time t+k+1: covariates as known at t (future[:, k]),
            # with the glucose channel replaced by our own prediction (never the true value).
            new_step = future[:, k].copy()
            new_step[:, 0] = g_next
            # slide the window: drop the oldest step, append the new one -> shape stays (N, L, F)
            window = np.concatenate([window[:, 1:], new_step[:, None]], axis=1)
        return preds


def persistence_forecast(X, horizon):
    """Naive baseline: the last observed glucose stays constant."""
    return np.repeat(X[:, -1:, 0], horizon, axis=1)


def linear_trend_forecast(X, horizon, n_last=6):
    """
    Naive baseline: fit a straight line to the last 30 min (6 samples) of
    CGM and extrapolate it.
    """
    t = np.arange(n_last, dtype=float)
    g = X[:, -n_last:, 0]
    # least-squares slope per window (glucose change per 5-min step), vectorised over N
    slope = ((t - t.mean()) * (g - g.mean(axis=1, keepdims=True))).sum(axis=1) / ((t - t.mean()) ** 2).sum()
    steps = np.arange(1, horizon + 1)
    return X[:, -1:, 0] + slope[:, None] * steps[None, :]


# ===========================================================================
# 2. Deep learning backbones: (B, L, F) -> representation (B, D)
# ===========================================================================
class RNNBackbone(nn.Module):
    """
    GRU encoder. Returns the hidden state of the last time step and
    the recurrent state so that the rollout can continue step by step.
    """

    def __init__(self, n_features, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.out_dim = hidden
        self.stateful = True

    def forward(self, x, state=None, return_state=False):
        # In  (B, L, F)
        # Out (B, hidden)
        # out: hidden state of the last layer at every time step (B, L, hidden)
        # state: hidden state of every layer after the last step, used to continue the rollout
        out, state = self.rnn(x, state)
        if return_state:
            return out[:, -1], state
        return out[:, -1]


class CausalConvBlock(nn.Module):
    """
    Residual TCN block: two dilated causal convolutions.
    Left padding + cropping guarantees that output t only sees inputs <= t.
    """

    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        # Pad only on the left (the past) with (kernel - 1) * dilation zeros, so the
        # output keeps length L and step t never depends on steps after t.
        out = self.drop(self.act(self.conv1(nn.functional.pad(x, (self.pad, 0)))))
        out = self.drop(self.act(self.conv2(nn.functional.pad(out, (self.pad, 0)))))
        # residual connection; the 1x1 convolution matches the channel count if needed
        return self.act(out + self.skip(x))


class TCNBackbone(nn.Module):
    """
    Temporal Convolutional Network.
    4 levels with dilation 1, 2, 4, 8 and kernel 3 -> receptive field of
    1 + 2 * 2 * (1 + 2 + 4 + 8) = 61 steps, more than the 36-step history.
    """

    def __init__(self, n_features, channels=64, levels=4, kernel_size=3, dropout=0.1):
        super().__init__()
        blocks = []
        for i in range(levels):
            in_ch = n_features if i == 0 else channels
            # dilation doubles per level (1, 2, 4, 8): the receptive field grows exponentially
            blocks.append(CausalConvBlock(in_ch, channels, kernel_size, 2 ** i, dropout))
        self.network = nn.Sequential(*blocks)
        self.out_dim = channels
        self.stateful = False

    def forward(self, x):
        # In  (B, L, F) -> conv layout (B, F, L)
        # Out (B, channels) = features of the last (most recent) time step
        return self.network(x.transpose(1, 2))[:, :, -1]


class TransformerBackbone(nn.Module):
    """
    Small Transformer encoder over the history window.
    Linear embedding + learned positional embedding, the representation of
    the most recent time step is used as summary of the window.
    """

    def __init__(self, n_features, d_model=64, n_heads=4, layers=2, dim_ff=128,
                 dropout=0.1, max_len=64):
        super().__init__()
        # project the F input features of each 5-min step to a d_model vector (a "token")
        self.embed = nn.Linear(n_features, d_model)
        # one learned vector per position, so attention knows how old each step is
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        # pre-norm layers (norm_first) train more stably for small models and data.
        # No causal mask is needed: the window only contains steps <= t anyway.
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model
        self.stateful = False

    def forward(self, x):
        # In  (B, L, F)
        # Out (B, d_model)
        seq_len = x.shape[1]
        # Positions are counted from the end so 'now' always has the same
        # embedding, independent of the history length
        h = self.embed(x) + self.pos[:, -seq_len:]
        h = self.encoder(h)
        # the newest token has attended to the whole window -> use it as the summary
        return self.norm(h[:, -1])


def make_backbone(name, n_features, **kwargs):
    """Factory used by the notebooks: 'gru', 'tcn' or 'transformer'."""
    if name == "gru":
        return RNNBackbone(n_features, **kwargs)
    if name == "tcn":
        return TCNBackbone(n_features, **kwargs)
    if name == "transformer":
        return TransformerBackbone(n_features, **kwargs)
    raise ValueError(f"Unknown backbone {name}")


# ===========================================================================
# 3. Output heads
# ===========================================================================
class Forecaster(nn.Module):
    """
    Backbone + one-step regression head + autoregressive rollout.

    - RNN backbones keep their hidden state: after encoding the history only
      the newly predicted step is fed into the network.
    - TCN / Transformer backbones use a sliding window: the oldest step is
      dropped and the prediction appended, then the window is re-encoded.
    """

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        # one output: the predicted glucose change for the next 5 minutes (scaled units)
        self.head = nn.Linear(backbone.out_dim, 1)

    def forward(self, x, future, horizon):
        """
        :param x: scaled history (B, L, F), feature 0 = glucose
        :param future: scaled covariates known at t (B, H, F)
        :param horizon: number of autoregressive steps
        :return: scaled glucose predictions (B, horizon)
        """
        preds = []
        last_glucose = x[:, -1, 0]
        # encode the history; the GRU also returns its recurrent state to continue from
        if self.backbone.stateful:
            h, state = self.backbone(x, return_state=True)
        else:
            window = x
            h = self.backbone(window)

        for k in range(horizon):
            g_next = last_glucose + self.head(h).squeeze(-1)
            preds.append(g_next)
            if k == horizon - 1:
                break   # no input is needed after the last prediction
            # The new step = predicted glucose + covariates known at t.
            # future[:, k, 0] is a placeholder and is never used (no leakage of true glucose).
            step = torch.cat([g_next[:, None], future[:, k, 1:]], dim=-1)[:, None, :]
            if self.backbone.stateful:
                # GRU: feed only the new step and carry the hidden state
                h, state = self.backbone(step, state, return_state=True)
            else:
                # TCN / Transformer have no state: drop the oldest step, append the new one
                # (window length stays L) and re-encode the sliding window
                window = torch.cat([window[:, 1:], step], dim=1)
                h = self.backbone(window)
            last_glucose = g_next

        # list of H tensors (B,) -> (B, H). Gradients flow through the whole rollout,
        # which is what "training on the free-running rollout" means in the notebooks.
        return torch.stack(preds, dim=1)


class RiskClassifier(nn.Module):
    """
    Same temporal backbone, classification head with two sigmoid outputs:
    P(hypoglycaemia within H) and P(hyperglycaemia within H).
    forward() returns logits; use torch.sigmoid() for probabilities.
    """

    def __init__(self, backbone, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        # two independent logits (not a softmax): a window can be labelled both hypo and
        # hyper within the horizon, so each event gets its own sigmoid / binary loss
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(backbone.out_dim, 2))

    def forward(self, x):
        # (B, L, F) -> representation (B, D) -> logits (B, 2) = [hypo, hyper]
        return self.head(self.backbone(x))


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
