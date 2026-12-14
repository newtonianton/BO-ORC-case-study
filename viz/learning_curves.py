"""Model-quality learning curves: flat GP vs latent deep GP vs our observed-middle stack.

The professor's experiment (2026-08-20): strip away all search machinery and compare the
three MODELS as probabilistic forecasters, on held-out chemicals, as the number of
expensive evaluations N grows. No BO repetitions -- a plain supervised learning curve.

The three models are matched so exactly one thing varies:

  flat GP     chemical blend vector -> objective            (one-stage's surrogate; no
              middle layer)
  latent DGP  blend vector -> HIDDEN 2-D layer -> objective (a doubly-stochastic deep GP
              that must INFER its intermediate representation from the N evaluations).
              Trained two ways: plain Adam on everything, and Hebbal et al. (2021)'s
              recipe -- natural gradient on the variational parameters (smaller step for
              the hidden layer) alternated with Adam on the hyperparameters -- which they
              show is what keeps a DGP's uncertainty honest. Reported side by side so the
              figure itself documents that the baseline was fielded at full strength.
  ours        blend vector -> MEASURED 2-D properties -> objective (same two-layer
              architecture, middle layer pinned by data: GPR1 + GPR2 exactly as the
              pipeline builds them)

Hidden width = 2 matches our property bottleneck, so ours vs latent-DGP isolates the
value of OBSERVING the middle layer. Conservative variant: ours sees properties only for
the N training chemicals (not a 150-screen pool), so the arms differ in structure, not
data volume; the pipeline's real advantage is larger.

Scored on held-out test chemicals, in original units:
  RMSE  accuracy of the predictive mean
  MLL   mean log predictive density -- rewards accuracy AND honest error bars (the
        metric that punishes the ~2x overconfidence layer_validation.py measured)

Prediction is END-TO-END for the stacked models: a test chemical's properties are
predicted/sampled from layer 1, never looked up. Membrane truth = closed-form optima;
ORC truth = best-known eta per distinct combo (pooled campaign_v2 mixture arms).
"""
from __future__ import annotations

import glob
import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from _variant import DATA_DIR  # noqa: E402
from membrane_truth import exact_optimum, load_descriptors  # noqa: E402

from orc_bo.config import MembraneConfig  # noqa: E402
from orc_bo.pipelines.common import load_fluids  # noqa: E402
from orc_bo.systems.membrane import black_box_properties  # noqa: E402
from orc_bo.targeting import PropNormalizer, fit_property_gp, fit_target_gp  # noqa: E402

import gpytorch  # noqa: E402
from gpytorch.kernels import RBFKernel, ScaleKernel  # noqa: E402
from gpytorch.means import ConstantMean, LinearMean  # noqa: E402
from gpytorch.mlls import DeepApproximateMLL, VariationalELBO  # noqa: E402
from gpytorch.models.deep_gps import DeepGP, DeepGPLayer  # noqa: E402
from gpytorch.optim import NGD  # noqa: E402
from gpytorch.variational import (  # noqa: E402
    CholeskyVariationalDistribution, NaturalVariationalDistribution, VariationalStrategy,
)
from botorch.fit import fit_gpytorch_mll  # noqa: E402
from botorch.models import SingleTaskGP  # noqa: E402
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent
T = dict(dtype=torch.double)
N_GRID = [5, 10, 20, 40, 80]
REPEATS = 8
N_TEST = 250
S_SAMPLES = 64          # property-layer samples for ours; likelihood samples for the DGP
N_POOL = 150            # the pipeline's Stage-1 screen pool; the N evaluations are its first N
# Main figure: the exam BO actually sits. 'recipe only' = predict an unseen chemical from
# its identity alone (what flat GP / DGP must do); 'candidate screened' = predict it after
# ONE cheap property screen (what the pipeline does before every simulation -- the deep GP
# has no way to consume that measurement, which is the architectural point).
MAIN = ["predict the mean", "flat GP", "latent deep GP (nat. grad.)",
        "ours: recipe only (+pool)", "ours: candidate screened"]
# Supplementary: training-recipe and screen-availability ablations.
SUPP = ["latent deep GP (Adam)", "ours: recipe only (N screens)"]
# Descriptor-input models (2026-09-11): the same flat GP / DGP fed a chemistry-aware
# representation instead of identity -- ORC: 7 RDKit descriptors; membrane: (FFV, d), the
# black box's own inputs, i.e. the "descriptors were free" upper bound.
DESC = ["flat GP (descriptors)", "latent deep GP (descriptors)"]
DESC_INPUT = set(DESC)
MODELS = MAIN + SUPP + DESC
COLOR = {"predict the mean": "#9a9890", "flat GP": "#5b5b5b",
         "latent deep GP (Adam)": "#d4b45a", "latent deep GP (nat. grad.)": "#b78a00",
         "ours: recipe only (N screens)": "#8fd6bb",
         "ours: recipe only (+pool)": "#3fbf90",
         "ours: candidate screened": style.STAGE_COLOR["two-stage"],
         "flat GP (descriptors)": style.STAGE_COLOR["one-stage"],
         "latent deep GP (descriptors)": "#7a4fb5"}
STYLE = {"latent deep GP (Adam)": "--", "ours: recipe only (N screens)": "--",
         "ours: recipe only (+pool)": "-.", "predict the mean": ":"}


# ---------------------------------------------------------------- data ----------------
def membrane_dataset(n: int = 1600, seed: int = 3):
    mem = MembraneConfig()
    lib = np.array(list(load_descriptors().values()))
    rng = np.random.default_rng(seed)
    X, P, Y = [], [], []
    while len(Y) < n:
        i, j = rng.choice(len(lib), 2, replace=False)
        w = rng.uniform(0.05, 0.95)
        ffv, d = w * lib[i] + (1 - w) * lib[j]
        obj = exact_optimum(ffv, d, mem)
        if obj is None:
            continue
        pa, al, _ = black_box_properties(ffv, d, mem)
        v = np.zeros(len(lib)); v[i], v[j] = w, 1 - w
        X.append(v); P.append((math.log10(pa), al)); Y.append(obj)
    X, P, Y = map(np.array, (X, P, Y))
    M = (lib - lib.min(0)) / (lib.max(0) - lib.min(0))      # (FFV, d) min-max, as the System
    return X, X @ M, P, Y


def orc_dataset():
    fr = []
    for f in glob.glob(str(REPO / "bench/campaign_v2/*_mixture/seed_*/scbo_results.csv")):
        fr.append(pd.read_csv(f, usecols=lambda c: c in
                              {"mixture", "comp1", "comp2", "x1", "Tc_K", "Pc_Pa", "eta"}))
    d = pd.concat(fr)
    d["eta"] = pd.to_numeric(d["eta"], errors="coerce")
    d = d[(d.eta > 0) & (d.eta < style.ORC_ETA_CEIL)].groupby("mixture").agg(
        comp1=("comp1", "first"), comp2=("comp2", "first"), x1=("x1", "first"),
        Tc=("Tc_K", "first"), Pc=("Pc_Pa", "first"), eta=("eta", "max")).reset_index()
    fluids = load_fluids(DATA_DIR / "Joback_Refrigerants.csv")
    fl = {f.name: j for j, f in enumerate(fluids)}
    X = np.zeros((len(d), len(fl)))
    for r, row in enumerate(d.itertuples()):
        X[r, fl[row.comp1]] = row.x1
        if isinstance(row.comp2, str) and row.comp2:
            X[r, fl[row.comp2]] = 1 - row.x1
    from orc_bo.descriptors import descriptor_matrix
    M = descriptor_matrix(fluids)[0].numpy()                # 7 RDKit descriptors, min-max
    return X, X @ M, d[["Tc", "Pc"]].to_numpy(float), d["eta"].to_numpy(float) * 100


# --------------------------------------------------------------- models ----------------
def _std(y):
    mu, sd = y.mean(), y.std() + 1e-9
    return (y - mu) / sd, mu, sd


def eval_mean(Xtr, Ptr, ytr, Xte, Pte, yte, pool=None):
    """Trivial reference: a Gaussian at the training mean/sd. Anything below this line
    on RMSE (or MLL) has generalised worse than not modelling at all."""
    mu, v = ytr.mean(), ytr.var() + 1e-9
    ll = -0.5 * np.log(2 * np.pi * v) - (yte - mu) ** 2 / (2 * v)
    return float(np.sqrt(np.mean((yte - mu) ** 2))), float(ll.mean())


def eval_flat_gp(Xtr, Ptr, ytr, Xte, Pte, yte, pool=None):
    ys, mu, sd = _std(ytr)
    gp = SingleTaskGP(torch.tensor(Xtr, **T), torch.tensor(ys, **T).unsqueeze(-1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    with torch.no_grad():
        post = gp.posterior(torch.tensor(Xte, **T), observation_noise=True)
        m = post.mean.numpy().ravel() * sd + mu
        v = post.variance.numpy().ravel() * sd ** 2
    ll = -0.5 * np.log(2 * np.pi * v) - (yte - m) ** 2 / (2 * v)
    return float(np.sqrt(np.mean((yte - m) ** 2))), float(ll.mean())


def _gpr2(Ptr, ytr, nm):
    ys, mu, sd = _std(ytr)
    pn_tr = nm.to_norm(torch.tensor(Ptr, **T), clip=False)
    return fit_target_gp(pn_tr, torch.tensor(ys, **T).reshape(-1, 1)), mu, sd


def eval_ours_screened(Xtr, Ptr, ytr, Xte, Pte, yte, pool=None):
    """The pipeline's actual decision situation: the candidate's two properties have
    been MEASURED (one cheap screen), so only GPR2 (properties -> objective, trained on
    the N evaluations) is needed. Costs one screen per test chemical -- declared."""
    Pp = pool[1] if pool is not None else Ptr
    nm = PropNormalizer(("a", "b"))
    nm.fit_from_real_points(torch.tensor(Pp, **T))
    gpr2, mu, sd = _gpr2(Ptr, ytr, nm)
    with torch.no_grad():
        p2 = gpr2.posterior(nm.to_norm(torch.tensor(Pte, **T), clip=False),
                            observation_noise=True)
        m = p2.mean.numpy().ravel() * sd + mu
        v = p2.variance.numpy().ravel() * sd ** 2
    ll = -0.5 * np.log(2 * np.pi * v) - (yte - m) ** 2 / (2 * v)
    return float(np.sqrt(np.mean((yte - m) ** 2))), float(ll.mean())


def eval_ours(Xtr, Ptr, ytr, Xte, Pte, yte, pool=None):
    """GPR1 (recipe -> 2 properties) stacked with GPR2 (properties -> objective), with
    end-to-end sampling at test time -- predicting an unseen chemical from its identity
    alone, the same exam the flat GP and DGP sit. GPR1 trains on the MEASURED properties
    of the screen pool when `pool=(Xpool, Ppool)` is given (the pipeline: 150 cheap
    screens, of which the N evaluations are a subset), else on the N train chemicals."""
    Xp, Pp = (pool if pool is not None else (Xtr, Ptr))
    nm = PropNormalizer(("a", "b"))
    nm.fit_from_real_points(torch.tensor(Pp, **T))
    pn_pool = nm.to_norm(torch.tensor(Pp, **T), clip=False)
    gpr1 = fit_property_gp(torch.tensor(Xp, **T), pn_pool)
    gpr2, mu, sd = _gpr2(Ptr, ytr, nm)
    with torch.no_grad():
        p1 = gpr1.posterior(torch.tensor(Xte, **T))
        m1, s1 = p1.mean, p1.variance.sqrt()                       # (n, 2)
        g = torch.Generator().manual_seed(0)
        samp = m1.unsqueeze(0) + torch.randn(S_SAMPLES, *m1.shape, generator=g, **T) \
            * s1.unsqueeze(0)                                       # (S, n, 2)
        p2 = gpr2.posterior(samp, observation_noise=True)
        m2 = p2.mean.squeeze(-1).numpy() * sd + mu                  # (S, n)
        v2 = p2.variance.squeeze(-1).numpy() * sd ** 2
    m = m2.mean(0)
    lls = -0.5 * np.log(2 * np.pi * v2) - (yte[None, :] - m2) ** 2 / (2 * v2)
    ll = np.log(np.exp(lls - lls.max(0)).mean(0) + 1e-300) + lls.max(0)   # log mean_S
    return float(np.sqrt(np.mean((yte - m) ** 2))), float(ll.mean())


class _Layer(DeepGPLayer):
    def __init__(self, in_dim, out_dim, inducing, natural: bool):
        n_ind = inducing.shape[0]
        if out_dim is None:
            batch, ind = torch.Size([]), inducing.clone()
        else:
            batch = torch.Size([out_dim])
            ind = inducing.unsqueeze(0).repeat(out_dim, 1, 1).clone()
        # Natural parameterization is what lets NGD take Fisher-scaled steps on the
        # variational distribution (Hebbal et al. 2021, sec. 3.1.1); Cholesky is the
        # plain-Adam baseline they show under-estimates uncertainty.
        dist_cls = NaturalVariationalDistribution if natural else CholeskyVariationalDistribution
        vdist = dist_cls(n_ind, batch_shape=batch)
        vstrat = VariationalStrategy(self, ind, vdist, learn_inducing_locations=True)
        super().__init__(vstrat, in_dim, out_dim)
        self.mean_module = (LinearMean(in_dim, batch_shape=batch) if out_dim
                            else ConstantMean())
        self.covar_module = ScaleKernel(RBFKernel(batch_shape=batch), batch_shape=batch)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


class _DGP(DeepGP):
    """blend vector -> hidden width 2 -> objective (doubly stochastic variational).
    Two layers only (one hidden), matching the observed-middle stack."""

    def __init__(self, Xtr, natural: bool):
        super().__init__()
        n_ind = min(len(Xtr), 32)
        sub = Xtr[torch.randperm(len(Xtr))[:n_ind]]
        self.hidden = _Layer(Xtr.shape[1], 2, sub, natural)
        self.out = _Layer(2, None, torch.randn(n_ind, 2, **T) * 0.5, natural)
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()

    def forward(self, x):
        return self.out(self.hidden(x))


class _SemiDGP(DeepGP):
    """Partially-observed deep GP: chemical -> hidden(h_dim) -> objective, where the FIRST
    TWO hidden dimensions are supervised against the measured properties of the screened
    pool and the remaining (h_dim - 2) stay free.

    The point of the architecture (2026-09-14): a latent DGP must invent its middle layer
    from the N expensive evaluations, which at N<=80 in one-hot space it cannot do; our
    two-stage stack instead PINS the middle layer to measured properties, but thereby
    asserts those properties are the right coordinates -- which the descriptor experiment
    showed they are not (they are a lossy function of (FFV, d)). This model interpolates:
    the screens act as a PRIOR on the representation (strength lambda), not a constraint,
    and the extra free dimensions let the model discover structure the screens miss.

    lambda = 0   -> the plain latent DGP (`_DGP`)
    lambda -> inf, h_dim = 2 -> the middle layer is the properties, i.e. our stack fitted
                               end-to-end (and, unlike our stack, trained JOINTLY: the
                               expensive outcomes can still shape the representation)
    """

    def __init__(self, Xtr, natural: bool, h_dim: int = 2, n_sup: int = 2):
        super().__init__()
        assert n_sup <= h_dim
        n_ind = min(len(Xtr), 32)
        sub = Xtr[torch.randperm(len(Xtr))[:n_ind]]
        self.h_dim, self.n_sup = h_dim, n_sup
        self.hidden = _Layer(Xtr.shape[1], h_dim, sub, natural)
        self.out = _Layer(h_dim, None, torch.randn(n_ind, h_dim, **T) * 0.5, natural)
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        # Separate likelihood for the SUPERVISED hidden outputs. Its learnable noise is
        # what makes the supervision soft in the statistical sense: the model may decide
        # the measured properties are only approximately the right coordinates.
        self.hidden_likelihood = gpytorch.likelihoods.GaussianLikelihood(
            batch_shape=torch.Size([n_sup]))

    def forward(self, x):
        return self.out(self.hidden(x))


def _hidden_expected_log_prob(model, x_screen, p_screen):
    """Per-datapoint E_q[log p(measured properties | hidden layer)] on the supervised dims.

    Two facts checked against gpytorch (2026-09-14) shape this:

    1. `model.hidden(x)` returns a MultitaskMultivariateNormal whose leading
       `num_likelihood_samples` copies are IDENTICAL expansions (sampling happens only
       when the output is fed to the next layer), so `[0]` gives the plain variational
       marginals, shape (M, h_dim).
    2. `_DeepGPVariationalStrategy.kl_divergence()` ALREADY sums the hidden layer's KL,
       so the outer ELBO regularises the hidden layer. The supervision term must
       therefore contribute the DATA-FIT term only -- adding a second full ELBO would
       double-count that KL and make lambda secretly rescale the hidden layer's
       regularisation, confounding the sweep.

    For a Gaussian likelihood the expected log density is analytic (no sampling noise):
        E_{f~N(mu, s^2)}[log N(y | f, sigma^2)]
            = -0.5*log(2*pi*sigma^2) - ((y - mu)^2 + s^2) / (2*sigma^2)
    `sigma^2` is the learnable hidden noise -- this is what makes the supervision SOFT:
    the model may decide the measured properties are only approximately the right
    coordinates and pay a bounded price for deviating.
    """
    ns = model.n_sup
    h = model.hidden(x_screen)
    mu = h.mean[0][:, :ns]                       # (M, ns) variational means
    s2 = h.variance[0][:, :ns]                   # (M, ns) variational variances
    sigma2 = model.hidden_likelihood.noise.reshape(1, ns)      # (1, ns), learnable
    ll = -0.5 * torch.log(2 * math.pi * sigma2) \
        - ((p_screen[:, :ns] - mu) ** 2 + s2) / (2 * sigma2)
    return ll.sum(-1).mean()                     # sum over dims, mean over chemicals


def _fit_semi_dgp(model, x_eval, y_eval, x_screen, p_screen, lam, natural, iters=400):
    """Joint training on TWO data streams of different sizes.

        loss = -outer_ELBO(objective | chemical)        over the N evaluated chemicals
               - lambda * E_q[log p(properties | hidden)] over the M screened chemicals

    Both terms are PER-DATAPOINT means (gpytorch's VariationalELBO normalises by batch
    size), so lambda's meaning does not depend on N or M. The gradient of the second term
    reaches the hidden layer's variational parameters, inducing points and kernel
    hyperparameters -- i.e. the screens shape the representation -- while the first term
    still lets the expensive outcomes shape it too. That bidirectional flow is what our
    fitted-once GPR1 -> GPR2 stack cannot do.
    """
    outer_mll = DeepApproximateMLL(
        VariationalELBO(model.likelihood, model, num_data=len(y_eval)))
    if natural:
        ngd = NGD([{"params": list(model.hidden.variational_parameters()), "lr": 0.02},
                   {"params": list(model.out.variational_parameters()), "lr": 0.1}],
                  num_data=len(y_eval))
        adam = torch.optim.Adam(list(model.hyperparameters()), lr=0.01)
        opts = [ngd, adam]
    else:
        opts = [torch.optim.Adam(model.parameters(), lr=0.01)]
    model.train()
    with gpytorch.settings.num_likelihood_samples(10):
        for _ in range(iters):
            for o in opts:
                o.zero_grad()
            loss = -outer_mll(model(x_eval), y_eval)
            if lam > 0:
                loss = loss - lam * _hidden_expected_log_prob(model, x_screen, p_screen)
            loss.backward()
            for o in opts:
                o.step()
    model.eval()


def _fit_dgp(model, xt, yt, n, natural, iters):
    """Hebbal's recipe when `natural`: NGD on the variational parameters (smaller step
    for the hidden layer, whose ELBO is highly multimodal) alternated with Adam on the
    hyperparameters/inducing locations. Plain Adam on everything otherwise."""
    mll = DeepApproximateMLL(VariationalELBO(model.likelihood, model, num_data=n))
    if natural:
        ngd = NGD([{"params": list(model.hidden.variational_parameters()), "lr": 0.02},
                   {"params": list(model.out.variational_parameters()), "lr": 0.1}],
                  num_data=n)
        adam = torch.optim.Adam(list(model.hyperparameters()), lr=0.01)
        opts = [ngd, adam]
    else:
        opts = [torch.optim.Adam(model.parameters(), lr=0.01)]
    model.train()
    with gpytorch.settings.num_likelihood_samples(10):
        for _ in range(iters):
            for o in opts:
                o.zero_grad()
            loss = -mll(model(xt), yt)
            loss.backward()
            for o in opts:
                o.step()
    model.eval()


def eval_dgp(Xtr, Ptr, ytr, Xte, Pte, yte, pool=None, natural=False, iters=400):
    torch.manual_seed(0)
    xt = torch.tensor(Xtr, **T)
    ys, mu, sd = _std(ytr)
    yt = torch.tensor(ys, **T)
    model = _DGP(xt, natural).to(torch.double)
    _fit_dgp(model, xt, yt, len(ytr), natural, iters)
    with torch.no_grad(), gpytorch.settings.num_likelihood_samples(S_SAMPLES):
        pred = model.likelihood(model(torch.tensor(Xte, **T)))
        m_s = pred.mean.numpy() * sd + mu                            # (S, n)
        v_s = pred.variance.numpy() * sd ** 2
    m = m_s.mean(0)
    lls = -0.5 * np.log(2 * np.pi * v_s) - (yte[None, :] - m_s) ** 2 / (2 * v_s)
    ll = np.log(np.exp(lls - lls.max(0)).mean(0) + 1e-300) + lls.max(0)
    return float(np.sqrt(np.mean((yte - m) ** 2))), float(ll.mean())


def eval_semi_dgp(Xtr, Ptr, ytr, Xte, Pte, yte, pool=None, lam=1.0, h_dim=2, n_sup=2,
                  natural=True, iters=400):
    """Partially-observed DGP. Trained on the N evaluations (objective) AND the screened
    pool's measured properties (hidden supervision); predicts an unseen chemical from its
    identity alone, the same exam every 'recipe only' model sits."""
    torch.manual_seed(0)
    Xp, Pp = (pool if pool is not None else (Xtr, Ptr))
    # Properties normalised exactly as the pipeline does, so the supervised targets live
    # on the same [0,1]-ish scale as the hidden layer's prior.
    nm = PropNormalizer(("a", "b"))
    nm.fit_from_real_points(torch.tensor(Pp, **T))
    p_screen = nm.to_norm(torch.tensor(Pp, **T), clip=False)
    x_screen = torch.tensor(Xp, **T)
    x_eval = torch.tensor(Xtr, **T)
    ys, mu, sd = _std(ytr)
    y_eval = torch.tensor(ys, **T)
    model = _SemiDGP(x_eval, natural, h_dim=h_dim, n_sup=n_sup).to(torch.double)
    _fit_semi_dgp(model, x_eval, y_eval, x_screen, p_screen, lam, natural, iters)
    with torch.no_grad(), gpytorch.settings.num_likelihood_samples(S_SAMPLES):
        pred = model.likelihood(model(torch.tensor(Xte, **T)))
        m_s = pred.mean.numpy() * sd + mu
        v_s = pred.variance.numpy() * sd ** 2
    m = m_s.mean(0)
    lls = -0.5 * np.log(2 * np.pi * v_s) - (yte[None, :] - m_s) ** 2 / (2 * v_s)
    ll = np.log(np.exp(lls - lls.max(0)).mean(0) + 1e-300) + lls.max(0)
    return float(np.sqrt(np.mean((yte - m) ** 2))), float(ll.mean())


EVAL = {"predict the mean": eval_mean,
        "flat GP": eval_flat_gp,
        "latent deep GP (Adam)": lambda *a, pool=None: eval_dgp(*a, natural=False),
        "latent deep GP (nat. grad.)": lambda *a, pool=None: eval_dgp(*a, natural=True),
        "ours: recipe only (N screens)": lambda *a, pool=None: eval_ours(*a, pool=None),
        "ours: recipe only (+pool)": eval_ours,
        "ours: candidate screened": eval_ours_screened,
        "flat GP (descriptors)": eval_flat_gp,
        "latent deep GP (descriptors)": lambda *a, pool=None: eval_dgp(*a, natural=True)}


# ------------------------------------------------------------- experiment --------------
def run_system(name, X, Xd, P, Y, done=None):
    """Fill in every model not already in `done` (cached results); same draws as before."""
    todo = [m for m in MODELS if not (done and m in done)]
    res = {m: {"rmse": np.zeros((len(N_GRID), REPEATS)),
               "mll": np.zeros((len(N_GRID), REPEATS))} for m in todo}
    for rep in range(REPEATS):
        rng = np.random.default_rng(100 + rep)
        perm = rng.permutation(len(Y))
        test = perm[:N_TEST]
        # the screen pool: 150 cheaply measured chemicals; the N evaluations are its
        # first N, exactly as two-stage simulates a subset of what it screened
        pool = perm[N_TEST:N_TEST + N_POOL]
        for i, n in enumerate(N_GRID):
            tr = pool[:n]
            for mname in todo:
                Xa = Xd if mname in DESC_INPUT else X
                rmse, mll = EVAL[mname](Xa[tr], P[tr], Y[tr], Xa[test], P[test], Y[test],
                                        pool=(X[pool], P[pool]))
                res[mname]["rmse"][i, rep] = rmse
                res[mname]["mll"][i, rep] = mll
        if todo:
            print(f"  {name} rep {rep + 1}/{REPEATS} done ({len(todo)} models)", flush=True)
    return res


def _plot(res_by_sys, models, name, caption, title):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    for col, (sysname, res) in enumerate(res_by_sys.items()):
        for row, metric, label in [(0, "rmse", "test RMSE (objective units)"),
                                   (1, "mll", "mean log predictive density (higher = better)")]:
            ax = axes[row, col]
            for mname in models:
                v = np.asarray(res[mname][metric])
                med = np.median(v, axis=1)
                lo, hi = np.percentile(v, 25, axis=1), np.percentile(v, 75, axis=1)
                ax.plot(N_GRID, med, STYLE.get(mname, "-"), marker="o", ms=4, lw=1.8,
                        color=COLOR[mname], label=mname)
                ax.fill_between(N_GRID, lo, hi, color=COLOR[mname], alpha=0.13, lw=0)
            ax.set_xscale("log")
            ax.set_xticks(N_GRID)
            ax.set_xticklabels([str(n) for n in N_GRID])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xticks([], minor=True)
            ax.set_xlabel("training evaluations N")
            ax.set_ylabel(label)
            if row == 0:
                ax.set_title(sysname)
            if metric == "mll":      # DGP collapses can be -100s; keep the panel readable
                lo_lim = np.percentile(np.concatenate(
                    [np.asarray(res[m]["mll"]).ravel() for m in models]), 5)
                ax.set_ylim(bottom=max(lo_lim, -60))
    axes[0, 0].legend(fontsize=7.5, loc="best")
    fig.suptitle(title, y=1.0, fontsize=12, fontweight="bold")
    fig.text(0.5, -0.045, caption, ha="center", va="top", fontsize=8.5, color=style.INK)
    out = style.savefig(fig, name, figdir=REPO / "viz" / "figures" / "analysis")
    plt.close(fig)
    print("wrote", out)


def main():
    import json
    style.apply_style()
    cache = REPO / "viz" / "figures" / "analysis" / "learning_curves.json"
    res_by_sys = json.loads(cache.read_text()) if cache.exists() else {}
    # Incremental: models already cached keep their (identical-draw) results; only new
    # models are fitted. `--replot` skips fitting entirely and redraws what is cached.
    if "--replot" not in sys.argv:
        for sysname, loader in [("ORC", orc_dataset), ("membrane", membrane_dataset)]:
            done = res_by_sys.get(sysname, {})
            if all(m in done for m in MODELS):
                continue
            X, Xd, P, Y = (np.asarray(a) for a in loader())
            print(f"{sysname}: {len(Y)} candidates, test {N_TEST}, repeats {REPEATS}")
            res = run_system(sysname, X, Xd, P, Y, done=done)
            done.update({m: {k: v.tolist() for k, v in res[m].items()} for m in res})
            res_by_sys[sysname] = done
            cache.write_text(json.dumps(res_by_sys))
    for sysname, res in res_by_sys.items():
        print(f"{sysname} medians by N {N_GRID}:")
        for m in MODELS:
            r = np.median(np.asarray(res[m]["rmse"]), axis=1)
            l = np.median(np.asarray(res[m]["mll"]), axis=1)
            print(f"  {m:<32} rmse " + " ".join(f"{x:7.1f}" for x in r)
                  + "   mll " + " ".join(f"{x:7.2f}" for x in l))
    _plot(res_by_sys, MAIN, "learning_curves",
          "Same held-out test chemicals for every model; medians + IQR over "
          f"{REPEATS} draws; N evaluations are the first N of a {N_POOL}-chemical screen pool "
          "(as two-stage simulates a subset of what it screened).\n"
          "'recipe only' = predict an unseen chemical from its identity alone (the exam flat GP "
          "and the deep GP must sit; ours uses the pool's screens for its property layer).\n"
          "'candidate screened' = predict it after ONE cheap property screen of that candidate "
          "-- what the pipeline does before every simulation; the deep GP cannot consume it.\n"
          "Dotted grey = predict the training mean. Hidden width 2 = our property bottleneck; "
          "DGP trained with Hebbal et al.'s natural-gradient recipe.",
          "Whose model understands the problem best, per expensive evaluation?  "
          "(no search -- supervised learning curves)")
    _plot(res_by_sys, ["predict the mean", "latent deep GP (Adam)",
                       "latent deep GP (nat. grad.)", "ours: recipe only (N screens)",
                       "ours: recipe only (+pool)"],
          "learning_curves_ablations",
          "Deep GP trained two ways: plain Adam on everything (dashed) vs natural gradient on "
          "the variational parameters + Adam on hyperparameters (solid; Hebbal et al. 2021).\n"
          "Ours end-to-end with its property layer trained on the N evaluated chemicals only "
          f"(dashed) vs on the {N_POOL}-chemical screen pool (dash-dot).",
          "Ablations: DGP training recipe, and screen availability for the property layer")
    _plot(res_by_sys, ["predict the mean", "flat GP", "flat GP (descriptors)",
                       "latent deep GP (descriptors)", "ours: candidate screened"],
          "learning_curves_descriptors",
          "'descriptors' = the same models fed a chemistry-aware representation instead of "
          "identity: ORC = 7 RDKit physico-chemical descriptors per fluid (blends averaged);\n"
          "membrane = each polymer's (FFV, d-spacing) -- the black box's OWN inputs, so this "
          "is the 'descriptors were free' upper bound, not a cheap encoding.\n"
          "Ours (candidate screened) shown for scale: one measured property pair per candidate.",
          "What if the representation carried chemistry?  (descriptor inputs vs identity)")


if __name__ == "__main__":
    main()
