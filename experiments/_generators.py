"""Four standard tabular generators for the validation study of Section 8
(experiments/trained_generators.py).

All four model the normal scores of the training columns and return samples
through the step quantile function of each training column, the
preprocessing of TabDDPM (Kotelnikov et al., 2023) and of the Gaussian copula
of the Synthetic Data Vault (Patki et al., 2016). The inverse maps every
generated value to a value observed in the training split, which keeps the
atoms of integer-valued and zero-inflated columns. The generators differ only
in their model of the joint law of the normal scores:

  copula  a Gaussian law with the correlation matrix of the normal scores; the
          fit is deterministic;
  gmm     a mixture of 16 full-covariance Gaussians fitted by EM
          (scikit-learn; k-means initialisation from the training seed;
          covariance regularisation 1e-3);
  vae     a variational autoencoder with the default sizes and schedule of
          TVAE (Xu et al., 2019): encoder and decoder with two hidden layers of
          128 units, latent dimension 128, a Gaussian likelihood with one
          learned scale per column clamped to [0.01, 1], 300 epochs of Adam
          (learning rate 1e-3, weight decay 1e-5) with batches of 500;
          samples are decoder means plus that noise;
  ddpm    a Gaussian denoising diffusion model (Ho et al., 2020) with 1000
          steps of the linear schedule from 1e-4 to 0.02 and a noise
          predictor with three hidden layers of 256 units and a sinusoidal
          time embedding, trained for 15000 steps of Adam (learning rate 1e-3
          decaying linearly to zero, batches of 256) with an exponential
          moving average of the weights (0.999); sampled with 100 respaced
          ancestral steps (Nichol and Dhariwal, 2021), each with the variance of
          the forward posterior, the smaller of the two choices of Ho et al. It
          is too small for directions in which the data vary, so the samples lose
          spread; experiments/sampler_variance.py measures how much.

Training runs torch on one thread. Fitted parameters are stored as numpy
arrays and sampling is pure numpy, so evaluation workers never import torch.
"""
from __future__ import annotations

import os
import time

import numpy as np
from scipy.special import ndtr, ndtri

# Anaconda's numpy and the torch wheel each ship an OpenMP runtime; loading
# both aborts the process unless duplicates are allowed. Both are only used
# single-threaded here.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

GENERATORS = ("copula", "gmm", "vae", "ddpm")
GMM_COMPONENTS = 16
VAE = {"hidden": 128, "latent": 128, "epochs": 300, "batch": 500, "lr": 1e-3,
       "weight_decay": 1e-5, "sigma_init": 0.1, "sigma_min": 0.01, "sigma_max": 1.0}
DDPM = {"T": 1000, "beta_1": 1e-4, "beta_T": 0.02, "hidden": 256, "embed": 128,
        "steps": 15000, "batch": 256, "lr": 1e-3, "ema": 0.999, "sample_steps": 100}


# --------------------------------------------------------------- marginals

def normal_scores(X: np.ndarray) -> np.ndarray:
    """Mid-rank normal scores Phi^{-1}(r / (N + 1)) of each column; tied
    values share the score of their mean rank."""
    X = np.asarray(X, float)
    N = len(X)
    Z = np.empty_like(X)
    for j in range(X.shape[1]):
        s = np.sort(X[:, j])
        lo = np.searchsorted(s, X[:, j], side="left")
        hi = np.searchsorted(s, X[:, j], side="right")
        Z[:, j] = ndtri((lo + hi + 1) / (2.0 * (N + 1)))
    return Z


def inverse_scores(Z: np.ndarray, sorted_cols: np.ndarray) -> np.ndarray:
    """Step quantile function: u = Phi(z) goes to the smallest training value
    of the column whose empirical distribution function is at least u."""
    N = sorted_cols.shape[0]
    U = ndtr(np.asarray(Z, float))
    k = np.clip(np.ceil(U * N).astype(np.int64) - 1, 0, N - 1)
    return np.take_along_axis(sorted_cols, k, axis=0)


# ------------------------------------------------------------------ fitting

def fit(kind: str, X_train: np.ndarray, seed: int) -> dict:
    """Fit generator `kind` to the training rows; returns numpy parameters
    plus training diagnostics."""
    t0 = time.perf_counter()
    Z = normal_scores(X_train)
    if kind == "copula":
        # a column constant in the training rows has no correlation (release 5.2.0)
        keep = Z.std(0) > 1e-12
        R = np.eye(Z.shape[1])
        R[np.ix_(keep, keep)] = np.corrcoef(Z[:, keep], rowvar=False)
        m = {"chol": np.linalg.cholesky(R + 1e-9 * np.eye(len(R)))}
    elif kind == "gmm":
        m = _fit_gmm(Z, seed)
    elif kind == "vae":
        m = _fit_vae(Z, seed)
    elif kind == "ddpm":
        m = _fit_ddpm(Z, seed)
    else:
        raise ValueError(kind)
    m["kind"] = np.array(kind)
    m["seed"] = np.array(seed)
    m["sorted_cols"] = np.sort(np.asarray(X_train, float), axis=0)
    m["train_seconds"] = np.array(time.perf_counter() - t0)
    return m


def _fit_gmm(Z, seed):
    from sklearn.mixture import GaussianMixture
    g = GaussianMixture(n_components=GMM_COMPONENTS, covariance_type="full",
                        reg_covar=1e-3, max_iter=500, n_init=1, init_params="kmeans",
                        random_state=seed).fit(Z)
    return {"weights": g.weights_, "means": g.means_,
            "chol": np.linalg.cholesky(g.covariances_),
            "converged": np.array(bool(g.converged_)), "n_iter": np.array(int(g.n_iter_)),
            "train_loglik": np.array(float(g.score(Z)))}


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def _fit_vae(Z, seed):
    torch = _torch()
    nn = torch.nn
    c = VAE
    torch.manual_seed(seed)
    X = torch.tensor(Z, dtype=torch.float32)
    N, d = X.shape
    h, k = c["hidden"], c["latent"]
    enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                        nn.Linear(h, 2 * k))
    dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                        nn.Linear(h, d))
    log_sigma = nn.Parameter(torch.full((d,), float(np.log(c["sigma_init"]))))
    params = list(enc.parameters()) + list(dec.parameters()) + [log_sigma]
    opt = torch.optim.Adam(params, lr=c["lr"], weight_decay=c["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    lo, hi = float(np.log(c["sigma_min"])), float(np.log(c["sigma_max"]))
    last = []
    for epoch in range(c["epochs"]):
        perm = torch.randperm(N, generator=gen)
        for b in range(0, N, c["batch"]):
            x = X[perm[b:b + c["batch"]]]
            mu, lv = enc(x).chunk(2, dim=1)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
            xm = dec(z)
            rec = (0.5 * ((x - xm) / log_sigma.exp()) ** 2 + log_sigma).sum(1)
            kl = 0.5 * (mu ** 2 + lv.exp() - 1.0 - lv).sum(1)
            loss = (rec + kl).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_sigma.clamp_(lo, hi)
            if epoch == c["epochs"] - 1:
                last.append(loss.item())
    lin = [m for m in dec if isinstance(m, nn.Linear)]
    out = {f"W{i}": m.weight.detach().numpy().T.astype(float) for i, m in enumerate(lin)}
    out.update({f"b{i}": m.bias.detach().numpy().astype(float) for i, m in enumerate(lin)})
    out["sigma"] = log_sigma.detach().exp().numpy().astype(float)
    out["final_loss"] = np.array(float(np.mean(last)))
    return out


def _time_embedding(t: np.ndarray, dim: int) -> np.ndarray:
    half = dim // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half) / half)
    a = np.asarray(t, float)[:, None] * freqs[None, :]
    return np.concatenate([np.sin(a), np.cos(a)], axis=1)


def _schedule():
    betas = np.linspace(DDPM["beta_1"], DDPM["beta_T"], DDPM["T"])
    return np.cumprod(1.0 - betas)


def _fit_ddpm(Z, seed):
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional
    c = DDPM
    torch.manual_seed(seed)
    X = torch.tensor(Z, dtype=torch.float32)
    N, d = X.shape
    h, e = c["hidden"], c["embed"]

    class Eps(nn.Module):
        def __init__(self):
            super().__init__()
            self.temb = nn.Linear(e, h)
            self.inp = nn.Linear(d, h)
            self.l1 = nn.Linear(h, h)
            self.l2 = nn.Linear(h, h)
            self.out = nn.Linear(h, d)

        def forward(self, x, t_emb):
            hh = F.silu(self.inp(x) + F.silu(self.temb(t_emb)))
            hh = F.silu(self.l1(hh))
            hh = F.silu(self.l2(hh))
            return self.out(hh)

    net = Eps()
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.Adam(net.parameters(), lr=c["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - s / c["steps"])
    abar = torch.tensor(_schedule(), dtype=torch.float32)
    temb_all = torch.tensor(_time_embedding(np.arange(c["T"]), e), dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    last = []
    for step in range(c["steps"]):
        idx = torch.randint(0, N, (c["batch"],), generator=gen)
        t = torch.randint(0, c["T"], (c["batch"],), generator=gen)
        x0 = X[idx]
        eps = torch.randn(x0.shape, generator=gen)
        a = abar[t].unsqueeze(1)
        xt = a.sqrt() * x0 + (1.0 - a).sqrt() * eps
        loss = ((net(xt, temb_all[t]) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].mul_(c["ema"]).add_(v, alpha=1.0 - c["ema"])
        if step >= c["steps"] - 500:
            last.append(loss.item())
    out = {}
    for name in ("temb", "inp", "l1", "l2", "out"):
        out[f"{name}_W"] = ema[f"{name}.weight"].numpy().T.astype(float)
        out[f"{name}_b"] = ema[f"{name}.bias"].numpy().astype(float)
    out["final_loss"] = np.array(float(np.mean(last)))
    return out


# ----------------------------------------------------------------- sampling

def _silu(x):
    return x / (1.0 + np.exp(-x))


def sample_scores(m: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws of the normal scores from the fitted model m."""
    kind = str(m["kind"])
    d = m["sorted_cols"].shape[1]
    if kind == "copula":
        return rng.normal(size=(n, d)) @ m["chol"].T
    if kind == "gmm":
        w = m["weights"] / m["weights"].sum()
        comp = rng.choice(len(w), size=n, p=w)
        eps = rng.normal(size=(n, d))
        return m["means"][comp] + np.einsum("nij,nj->ni", m["chol"][comp], eps)
    if kind == "vae":
        hdn = rng.normal(size=(n, m["W0"].shape[0]))
        hdn = np.maximum(hdn @ m["W0"] + m["b0"], 0.0)
        hdn = np.maximum(hdn @ m["W1"] + m["b1"], 0.0)
        mean = hdn @ m["W2"] + m["b2"]
        return mean + m["sigma"] * rng.normal(size=(n, d))
    if kind == "ddpm":
        return _sample_ddpm(m, n, rng)
    raise ValueError(kind)


def _sample_ddpm(m, n, rng, variance="posterior", steps=None):
    """Ancestral sampling over `steps` respaced steps (default: the setting of
    both studies). `variance` is that of a reverse step: "posterior", the
    variance of q(x_{t-1} | x_t, x_0), or "forward", that of the forward step."""
    if variance not in ("posterior", "forward"):
        raise ValueError("variance must be 'posterior' or 'forward'")
    T, e = DDPM["T"], DDPM["embed"]
    abar = _schedule()
    S = np.unique(np.round(np.linspace(0, T - 1, steps or DDPM["sample_steps"])).astype(int))
    ab = abar[S]
    ab_prev = np.concatenate([[1.0], ab[:-1]])
    beta = 1.0 - ab / ab_prev
    # The network was trained in single precision and runs in it here.
    W = {k: np.asarray(m[k], np.float32) for k in m if k.endswith(("_W", "_b"))}
    temb = _silu(_time_embedding(S, e).astype(np.float32) @ W["temb_W"] + W["temb_b"])
    d = m["sorted_cols"].shape[1]
    x = rng.normal(size=(n, d)).astype(np.float32)
    for i in range(len(S) - 1, -1, -1):
        hh = _silu(x @ W["inp_W"] + W["inp_b"] + temb[i])
        hh = _silu(hh @ W["l1_W"] + W["l1_b"])
        hh = _silu(hh @ W["l2_W"] + W["l2_b"])
        eps = hh @ W["out_W"] + W["out_b"]
        mean = (x - np.float32(beta[i] / np.sqrt(1.0 - ab[i])) * eps) / np.float32(np.sqrt(1.0 - beta[i]))
        if i > 0:
            sd = np.float32(np.sqrt(beta[i] if variance == "forward" else
                                    beta[i] * (1.0 - ab_prev[i]) / (1.0 - ab[i])))
            x = mean + sd * rng.normal(size=x.shape).astype(np.float32)
        else:
            x = mean
    return x.astype(float)


def sample(m: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """n generated rows in the coordinates of the training data."""
    return inverse_scores(sample_scores(m, n, rng), m["sorted_cols"])


def sampler(m: dict):
    """The model as a callable (n, rng) -> rows, as certgen.evaluate takes it."""
    return lambda n, rng: sample(m, n, rng)


def save(path: str, m: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **m)


def load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
