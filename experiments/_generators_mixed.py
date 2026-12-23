"""Four tabular generators for numeric and categorical columns together
(experiments/trained_generators_more.py), the counterparts of _generators.py.

A training table is a numeric part, given by the normal scores of its columns,
and a categorical part, given by integer codes. Numeric output returns through
the step quantile function of the training column, as in _generators.py, so a
model returns row indices into the sorted training columns and the same sample
can be read in any monotone encoding of those columns.

  copula  a Gaussian copula with the categories of a column ordered by their
          training frequency and placed at the normal scores of their mid-ranks,
          the treatment of categories of the Synthetic Data Vault (Patki et al.,
          2016); the fit is deterministic;
  gmm     a mixture of 16 components, each a full-covariance Gaussian on the
          scores times independent categorical laws, fitted by EM from a k-means
          start (covariance regularisation 1e-3, pseudo-count 0.1 per level,
          tolerance 1e-3 on the mean log-likelihood, at most 500 steps);
  vae     the autoencoder of _generators.py with one softmax output per
          categorical column and its cross-entropy in the likelihood, as in TVAE
          (Xu et al., 2019); categories are sampled from the softmax;
  ddpm    the diffusion model of _generators.py on the scores together with
          multinomial diffusion (Hoogeboom et al., 2021) on every categorical
          column, one network for both, as in TabDDPM (Kotelnikov et al., 2023).
          The network predicts the noise of the scores and the clean category;
          the loss is the mean squared error plus the mean cross-entropy over
          the categorical columns, and a reverse step marginalises over the
          clean category (Austin et al., 2021).

Sizes and schedules are those of _generators.py, fixed before any run.
"""
from __future__ import annotations

import time

import _generators as G
import numpy as np
from scipy.special import ndtr

PSEUDO = 0.1


def _offsets(levels):
    return np.concatenate([[0], np.cumsum(levels)]).astype(int)


def one_hot(codes, levels):
    off = _offsets(levels)
    out = np.zeros((len(codes), off[-1]))
    r = np.arange(len(codes))
    for j in range(len(levels)):
        out[r, off[j] + codes[:, j]] = 1.0
    return out


def _softmax_blocks(A, off):
    out = np.empty_like(A)
    for a, b in zip(off[:-1], off[1:]):
        e = np.exp(A[:, a:b] - A[:, a:b].max(1, keepdims=True))
        out[:, a:b] = e / e.sum(1, keepdims=True)
    return out


def _draw(P, off, rng):
    """One category per block, with probabilities proportional to P >= 0."""
    out = np.empty((len(P), len(off) - 1), int)
    U = rng.random(out.shape)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        c = np.cumsum(P[:, a:b], axis=1)
        out[:, j] = np.minimum((c < U[:, j, None] * c[:, -1:]).sum(1), b - a - 1)
    return out


def categorical_step(p0, y, alpha, ab, ab_prev, off, rng):
    """One reverse step of multinomial diffusion, y_t -> y_{t-1}.

    p0 is the law of the clean category given y_t, which cross-entropy
    training estimates. The step draws from
    sum_{y_0} q(y_{t-1} | y_t, y_0) p0(y_0), with
    q(y_{t-1} | y_t, y_0) proportional to
    [alpha 1{y_{t-1} = y_t} + (1 - alpha)/L] [ab_prev 1{y_{t-1} = y_0} + (1 - ab_prev)/L]
    and normaliser ab 1{y_0 = y_t} + (1 - ab)/L, which depends on y_0 and must
    divide p0 (Austin et al., 2021). Exact for any respacing of the steps."""
    r = np.arange(len(y))
    out = np.empty_like(p0)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        L = b - a
        norm = np.full((len(y), L), (1.0 - ab) / L)
        norm[r, y[:, j]] += ab
        w = p0[:, a:b] / norm
        q = ab_prev * w + (1.0 - ab_prev) / L * w.sum(1, keepdims=True)
        stay = np.full((len(y), L), (1.0 - alpha) / L)
        stay[r, y[:, j]] += alpha
        out[:, a:b] = stay * q
    return _draw(out, off, rng)


def fit(kind, X_num, codes, levels, seed):
    t0 = time.perf_counter()
    X_num, codes = np.asarray(X_num, float), np.asarray(codes, int)
    Z = G.normal_scores(X_num)
    m = {"copula": _fit_copula, "gmm": _fit_gmm, "vae": _fit_vae,
         "ddpm": _fit_ddpm}[kind](Z, codes, np.asarray(levels, int), seed)
    m.update({"kind": np.array(kind), "seed": np.array(seed), "mixed": np.array(True),
              "levels": np.asarray(levels, int), "n_num": np.array(X_num.shape[1]),
              "n_train": np.array(len(X_num)),
              "train_seconds": np.array(time.perf_counter() - t0)})
    return m


def _fit_copula(Z, codes, levels, seed):
    ranks = np.empty_like(codes)
    order = []
    for j, L in enumerate(levels):
        o = np.argsort(-np.bincount(codes[:, j], minlength=L), kind="stable")
        pos = np.empty(L, int)
        pos[o] = np.arange(L)
        ranks[:, j] = pos[codes[:, j]]
        order.append(o)
    A = np.column_stack([Z, G.normal_scores(ranks)])
    sd = A.std(0)
    keep = sd > 1e-12                 # a column constant in training has no correlation
    R = np.eye(A.shape[1])
    R[np.ix_(keep, keep)] = np.corrcoef(A[:, keep], rowvar=False)
    return {"chol": np.linalg.cholesky(R + 1e-9 * np.eye(len(R))),
            "sorted_ranks": np.sort(ranks, axis=0), "order": np.concatenate(order)}


def _fit_gmm(Z, codes, levels, seed):
    from sklearn.cluster import KMeans
    K, N, d = G.GMM_COMPONENTS, len(Z), Z.shape[1]
    off = _offsets(levels)
    H = one_hot(codes, levels)
    lab = KMeans(K, n_init=1, random_state=seed).fit_predict(np.column_stack([Z, H / np.sqrt(2)]))
    R = np.zeros((N, K))
    R[np.arange(N), lab] = 1.0
    last, it, conv = -np.inf, 0, False
    L_of = np.repeat(levels, levels)
    for it in range(1, 501):
        nk = R.sum(0) + 1e-10
        w = nk / N
        mu = R.T @ Z / nk[:, None]
        chol = np.empty((K, d, d))
        logp = np.empty((N, K))
        theta = (R.T @ H + PSEUDO) / (nk[:, None] + PSEUDO * L_of[None, :])
        cat = H @ np.log(theta).T
        for k in range(K):
            D = Z - mu[k]
            S = (R[:, k, None] * D).T @ D / nk[k] + 1e-3 * np.eye(d)
            chol[k] = np.linalg.cholesky(S)
            y = np.linalg.solve(chol[k], D.T)
            logp[:, k] = (np.log(w[k]) - 0.5 * (y ** 2).sum(0)
                          - np.log(np.diag(chol[k])).sum() - 0.5 * d * np.log(2 * np.pi))
        logp += cat
        top = logp.max(1, keepdims=True)
        s = top[:, 0] + np.log(np.exp(logp - top).sum(1))
        R = np.exp(logp - s[:, None])
        ll = float(s.mean())
        if abs(ll - last) < 1e-3:
            conv = True
            break
        last = ll
    assert len(off) == len(levels) + 1
    return {"weights": w, "means": mu, "chol": chol, "theta": theta,
            "converged": np.array(conv), "n_iter": np.array(it), "train_loglik": np.array(ll)}


def _fit_vae(Z, codes, levels, seed):
    torch = G._torch()
    nn, F = torch.nn, torch.nn.functional
    c = G.VAE
    torch.manual_seed(seed)
    off = _offsets(levels)
    X = torch.tensor(Z, dtype=torch.float32)
    H = torch.tensor(one_hot(codes, levels), dtype=torch.float32)
    Y = torch.tensor(codes, dtype=torch.long)
    N, d = X.shape
    D = d + int(off[-1])
    h, k = c["hidden"], c["latent"]
    enc = nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                        nn.Linear(h, 2 * k))
    dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                        nn.Linear(h, D))
    log_sigma = nn.Parameter(torch.full((d,), float(np.log(c["sigma_init"]))))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + [log_sigma],
                           lr=c["lr"], weight_decay=c["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    lo, hi = float(np.log(c["sigma_min"])), float(np.log(c["sigma_max"]))
    last = []
    for epoch in range(c["epochs"]):
        perm = torch.randperm(N, generator=gen)
        for b in range(0, N, c["batch"]):
            i = perm[b:b + c["batch"]]
            x = X[i]
            mu, lv = enc(torch.cat([x, H[i]], 1)).chunk(2, dim=1)
            out = dec(mu + torch.exp(0.5 * lv) * torch.randn_like(mu))
            rec = (0.5 * ((x - out[:, :d]) / log_sigma.exp()) ** 2 + log_sigma).sum(1)
            for j in range(len(levels)):
                rec = rec + F.cross_entropy(out[:, d + off[j]:d + off[j + 1]], Y[i, j],
                                            reduction="none")
            loss = (rec + 0.5 * (mu ** 2 + lv.exp() - 1.0 - lv).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_sigma.clamp_(lo, hi)
            if epoch == c["epochs"] - 1:
                last.append(loss.item())
    lin = [m for m in dec if isinstance(m, nn.Linear)]
    m = {f"W{i}": q.weight.detach().numpy().T.astype(float) for i, q in enumerate(lin)}
    m.update({f"b{i}": q.bias.detach().numpy().astype(float) for i, q in enumerate(lin)})
    m["sigma"] = log_sigma.detach().exp().numpy().astype(float)
    m["final_loss"] = np.array(float(np.mean(last)))
    return m


def _fit_ddpm(Z, codes, levels, seed):
    torch = G._torch()
    nn, F = torch.nn, torch.nn.functional
    c = G.DDPM
    torch.manual_seed(seed)
    off = _offsets(levels)
    X = torch.tensor(Z, dtype=torch.float32)
    Y = torch.tensor(codes, dtype=torch.long)
    N, d = X.shape
    J, D = len(levels), d + int(off[-1])
    h, e = c["hidden"], c["embed"]
    Lv = torch.tensor(np.asarray(levels), dtype=torch.float32)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.temb = nn.Linear(e, h)
            self.inp = nn.Linear(D, h)
            self.l1 = nn.Linear(h, h)
            self.l2 = nn.Linear(h, h)
            self.out = nn.Linear(h, D)

        def forward(self, x, t_emb):
            hh = F.silu(self.inp(x) + F.silu(self.temb(t_emb)))
            hh = F.silu(self.l1(hh))
            return self.out(F.silu(self.l2(hh)))

    net = Net()
    params = list(net.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=c["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - s / c["steps"])
    abar = torch.tensor(G._schedule(), dtype=torch.float32)
    temb_all = torch.tensor(G._time_embedding(np.arange(c["T"]), e), dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    offt = torch.tensor(off[:-1], dtype=torch.long)
    B = c["batch"]
    last = []
    for step in range(c["steps"]):
        i = torch.randint(0, N, (B,), generator=gen)
        t = torch.randint(0, c["T"], (B,), generator=gen)
        x0, y0 = X[i], Y[i]
        eps = torch.randn(x0.shape, generator=gen)
        a = abar[t].unsqueeze(1)
        xt = a.sqrt() * x0 + (1.0 - a).sqrt() * eps
        # q(y_t | y_0) keeps the category with probability abar, else uniform
        keep = torch.rand((B, J), generator=gen) < a
        unif = (torch.rand((B, J), generator=gen) * Lv).long()
        yt = torch.where(keep, y0, unif)
        hot = torch.zeros(B, int(off[-1])).scatter_(1, yt + offt, 1.0)
        out = net(torch.cat([xt, hot], 1), temb_all[t])
        ce = sum(F.cross_entropy(out[:, d + off[j]:d + off[j + 1]], y0[:, j])
                 for j in range(J)) / J
        loss = ((out[:, :d] - eps) ** 2).mean() + ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for s, p in zip(ema, params):
                s.mul_(c["ema"]).add_(p, alpha=1.0 - c["ema"])
        if step >= c["steps"] - 500:
            last.append(loss.item())
    names = [n for n, _ in net.named_parameters()]
    m = {}
    for n, s in zip(names, ema):
        layer, part = n.split(".")
        m[f"{layer}_{'W' if part == 'weight' else 'b'}"] = (
            s.numpy().T if part == "weight" else s.numpy()).astype(float)
    m["final_loss"] = np.array(float(np.mean(last)))
    return m


# ----------------------------------------------------------------- sampling

def _quantile_index(Z, N):
    return np.clip(np.ceil(ndtr(np.asarray(Z, float)) * N).astype(np.int64) - 1, 0, N - 1)


def sample(m, n, rng):
    """(index, codes): the rows of the sorted training columns that the numeric
    values take, and the categories."""
    kind, d = str(m["kind"]), int(m["n_num"])
    levels, N = m["levels"], int(m["n_train"])
    off = _offsets(levels)
    if kind == "copula":
        A = rng.normal(size=(n, len(m["chol"]))) @ m["chol"].T
        r = np.take_along_axis(m["sorted_ranks"], _quantile_index(A[:, d:], N), axis=0)
        return _quantile_index(A[:, :d], N), np.column_stack(
            [m["order"][off[j]:off[j + 1]][r[:, j]] for j in range(len(levels))])
    if kind == "gmm":
        w = m["weights"] / m["weights"].sum()
        comp = rng.choice(len(w), size=n, p=w)
        Z = m["means"][comp] + np.einsum("nij,nj->ni", m["chol"][comp], rng.normal(size=(n, d)))
        return _quantile_index(Z, N), _draw(m["theta"][comp], off, rng)
    if kind == "vae":
        hdn = rng.normal(size=(n, m["W0"].shape[0]))
        hdn = np.maximum(hdn @ m["W0"] + m["b0"], 0.0)
        hdn = np.maximum(hdn @ m["W1"] + m["b1"], 0.0)
        out = hdn @ m["W2"] + m["b2"]
        Z = out[:, :d] + m["sigma"] * rng.normal(size=(n, d))
        return _quantile_index(Z, N), _draw(_softmax_blocks(out[:, d:], off), off, rng)
    if kind == "ddpm":
        return _sample_ddpm(m, n, rng, d, levels, off, N)
    raise ValueError(kind)


def _sample_ddpm(m, n, rng, d, levels, off, N):
    c = G.DDPM
    S = np.unique(np.round(np.linspace(0, c["T"] - 1, c["sample_steps"])).astype(int))
    ab = G._schedule()[S]
    ab_prev = np.concatenate([[1.0], ab[:-1]])
    alpha = ab / ab_prev
    W = {k: np.asarray(m[k], np.float32) for k in m if k.endswith(("_W", "_b"))}
    silu = G._silu
    temb = silu(G._time_embedding(S, c["embed"]).astype(np.float32) @ W["temb_W"] + W["temb_b"])
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = np.column_stack([rng.integers(0, L, n) for L in levels])
    for i in range(len(S) - 1, -1, -1):
        H = one_hot(y, levels)
        hh = silu(np.concatenate([x, H.astype(np.float32)], 1) @ W["inp_W"] + W["inp_b"] + temb[i])
        hh = silu(hh @ W["l1_W"] + W["l1_b"])
        hh = silu(hh @ W["l2_W"] + W["l2_b"])
        out = hh @ W["out_W"] + W["out_b"]
        beta = 1.0 - alpha[i]
        x = ((x - np.float32(beta / np.sqrt(1.0 - ab[i])) * out[:, :d])
             / np.float32(np.sqrt(alpha[i])))
        if i > 0:
            x = x + np.float32(np.sqrt(beta * (1.0 - ab_prev[i]) / (1.0 - ab[i]))) \
                * rng.normal(size=x.shape).astype(np.float32)
        p0 = _softmax_blocks(out[:, d:].astype(float), off)
        y = categorical_step(p0, y, alpha[i], ab[i], ab_prev[i], off, rng)
    return _quantile_index(x, N), y
