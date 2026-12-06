"""
Training and inference loops for the PyTorch models.

Two training strategies are supported for the forecaster:
- teacher forcing: the network is only trained to predict one step ahead
  (simple, but at test time it has to consume its own, imperfect outputs)
- free-running rollout: the loss is computed over the whole autoregressive
  trajectory, so the network learns to cope with its own errors
"""
import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import FeatureScaler
from .models import Forecaster, RiskClassifier, make_backbone


def set_seed(seed=42):
    """Make numpy / torch / python random reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    # also seeds the MPS / CUDA generators (weight initialisation, dropout, batch order)
    torch.manual_seed(seed)


def get_device():
    """
    CUDA if available, otherwise Apple MPS, otherwise CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(*arrays, batch_size=512, shuffle=False):
    """Wrap numpy arrays into a DataLoader of float tensors."""
    # float32 is what the networks use (and the only float type MPS supports)
    tensors = [torch.as_tensor(a, dtype=torch.float32) for a in arrays]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


# ===========================================================================
# Forecasting
# ===========================================================================
def train_forecaster(model, train_arrays, val_arrays, horizon=24, epochs=40, lr=1e-3,
                     batch_size=512, patience=6, teacher_forcing=False, weight_decay=1e-5,
                     device=None):
    """
    Train a Forecaster with early stopping on the validation rollout loss.

    :param model: models.Forecaster
    :param train_arrays: (X, future, y) scaled numpy arrays
    :param val_arrays: (X, future, y) scaled numpy arrays of the validation subjects
    :param horizon: number of steps used in the rollout loss
    :param teacher_forcing: True -> train only on the one-step-ahead target
    :return: (best model, history DataFrame)
    """
    device = device or get_device()
    model.to(device)
    # AdamW = Adam with decoupled weight decay (a mild L2 regularisation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # halve the learning rate when the validation loss has not improved for 2 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    loss_fn = nn.MSELoss()

    # shuffle only the training batches; validation order does not matter
    train_loader = make_loader(*train_arrays, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(*val_arrays, batch_size=2048)
    # teacher forcing: 1-step loss on true history; rollout: loss over all H predicted steps
    train_horizon = 1 if teacher_forcing else horizon

    best_loss, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(1, epochs + 1):
        # -- training --
        model.train()
        train_loss = 0.0
        for x, fut, y in train_loader:
            x, fut, y = x.to(device), fut.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x, fut, train_horizon)          # (B, train_horizon)
            loss = loss_fn(pred, y[:, :train_horizon])
            loss.backward()
            # backpropagation through 24 rollout steps can give large gradients -> clip them
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            # weight by batch size so the epoch loss is a true mean over windows
            train_loss += loss.item() * len(x)
        train_loss /= len(train_loader.dataset)

        # -- validation: always the full autoregressive rollout --
        val_loss = evaluate_forecaster_loss(model, val_loader, horizon, device)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        # -- early stopping --
        # keep a copy of the best weights; stop after `patience` epochs without improvement
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    # return the weights of the best validation epoch, not of the last epoch
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


@torch.no_grad()
def evaluate_forecaster_loss(model, loader, horizon, device):
    """Mean squared error of the full rollout (scaled units)."""
    model.eval()
    total, n = 0.0, 0
    for x, fut, y in loader:
        x, fut, y = x.to(device), fut.to(device), y.to(device)
        pred = model(x, fut, horizon)
        # MSE per window over the trajectory, summed here and divided by N at the end
        total += ((pred - y[:, :horizon]) ** 2).mean(dim=1).sum().item()
        n += len(x)
    return total / n


@torch.no_grad()
def predict_forecaster(model, X, future, horizon=24, batch_size=4096, device=None):
    """
    Autoregressive predictions for numpy inputs.
    :return: scaled predictions (N, horizon) as numpy
    """
    device = device or get_device()
    model.to(device).eval()
    loader = make_loader(X, future, batch_size=batch_size)
    # predict batch by batch on the device, collect on the CPU as numpy
    preds = [model(x.to(device), fut.to(device), horizon).cpu().numpy() for x, fut in loader]
    return np.concatenate(preds)


# ===========================================================================
# Risk classification
# ===========================================================================
def train_classifier(model, train_arrays, val_arrays, epochs=30, lr=5e-4, batch_size=512,
                     patience=5, weight_decay=1e-5, device=None):
    """
    Train a RiskClassifier (2 outputs: hypo, hyper) with binary cross entropy.

    :param train_arrays: (X, labels) with labels of shape (N, 2)
    :param val_arrays: (X, labels) of the validation subjects
    :return: (best model, history DataFrame)
    """
    device = device or get_device()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # sigmoid + binary cross entropy in one numerically stable function, one term per output
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = make_loader(*train_arrays, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(*val_arrays, batch_size=4096)

    best_loss, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, lab in train_loader:
            x, lab = x.to(device), lab.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), lab)                # logits (B, 2) vs 0/1 labels (B, 2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(x)
        train_loss /= len(train_loader.dataset)

        # validation loss with dropout switched off (eval mode), weighted by batch size as above
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, lab in val_loader:
                x, lab = x.to(device), lab.to(device)
                val_loss += loss_fn(model(x), lab).item() * len(x)
        val_loss /= len(val_loader.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_loss - 1e-5:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


@torch.no_grad()
def predict_proba(model, X, batch_size=8192, device=None):
    """
    :return: probabilities (N, 2) = [P(hypo), P(hyper)]
    """
    device = device or get_device()
    model.to(device).eval()
    loader = make_loader(X, batch_size=batch_size)
    # the model returns logits; sigmoid turns each of the 2 outputs into a probability
    return np.concatenate([torch.sigmoid(model(x.to(device))).cpu().numpy() for (x,) in loader])


# ===========================================================================
# Checkpoints
# ===========================================================================
def save_checkpoint(path, model, scaler, **info):
    """
    Save weights together with everything needed to rebuild the model:
    backbone name, features, history length and the scaler statistics.
    """
    # weights are moved to the CPU so the checkpoint also loads on machines without MPS / CUDA
    torch.save({"state_dict": model.cpu().state_dict(),
                "scaler_mean": scaler.mean_, "scaler_std": scaler.std_, **info}, path)


def load_checkpoint(path, kind="forecaster"):
    """
    Rebuild a Forecaster / RiskClassifier and its scaler from save_checkpoint().
    :return: (model, scaler, info dict)
    """
    # weights_only=False: the checkpoint also stores numpy arrays and python dicts
    # (only load checkpoints created by this project)
    ckpt = torch.load(path, weights_only=False)
    # rebuild the same architecture (incl. e.g. a smaller hidden size) before loading weights
    backbone = make_backbone(ckpt["arch"], len(ckpt["features"]), **ckpt.get("backbone_kwargs", {}))
    model = Forecaster(backbone) if kind == "forecaster" else RiskClassifier(backbone)
    model.load_state_dict(ckpt["state_dict"])
    scaler = FeatureScaler()
    scaler.mean_, scaler.std_ = ckpt["scaler_mean"], ckpt["scaler_std"]
    return model, scaler, ckpt
