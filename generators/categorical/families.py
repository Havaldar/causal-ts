"""Transition-matrix families: the shapes a categorical chain's matrix is drawn from.

Every family builds a full K x K stochastic matrix P for a draw of its own settings. The chain
then uses P in two parts, which is how any Markov matrix splits:

  - where to go when it leaves: P(i -> j) / (1 - P_ii) over j != i, exactly the family's, zeros
    included (a zero is a move that never happens; a row with no moves is an absorbing state);
  - how long it stays: for families that set their diagonal (``exact``), state i's mean dwell is
    proportional to 1 / (1 - P_ii). With geometric dwells and the family's own time scale this
    is the family's matrix itself; at another time scale c it is I + c (P - I), which keeps every
    zero, absorbing state, stationary distribution and detailed balance of P. The other families
    only say where to go, and their dwells come from the dwell prior.

The families (ordered ones first; the chain's extras, such as pushes, drift and seasons, then
move the matrix over time unless a series is drawn ``exact``):

  monotone        any profile that never rises with |i - j|, its own up and down (the default ordinal)
  asymmetric      jumps of any size up, one level at a time down (volatility: fast up, slow decay)
  mean_reverting  Rouwenhorst or Tauchen discretised AR(1): sticky, pulled back to the middle
  birth_death     tridiagonal, +-1 a step, reflecting at both ends (queues, inventory)
  embeddable      e^{Q dt} of a generator Q with an absorbing last state (credit ratings to default):
                  multi-notch moves and jumps to default, consistent across horizons
  lifecycle       upper-Hessenberg: one tier up or down, or straight to the last state (churn), which
                  is absorbing or sticky with a small way back
  degradation     upper-triangular wear toward a last state (failure), absorbing or repaired to the first
  gravity         unordered, reversible: P_ij proportional to pi_j e^{-d(i, j)} for symmetric d
  periodic        unordered, cyclic classes: every move goes to the next class (zero diagonal blocks)
  circulant       unordered, circular: P_ij = c_{(j - i) mod K}, a uniform stationary distribution
  nominal         unordered, random costs with some rare moves (the default nominal)

Settings are by hand (PRIOR below, merged into the generator's prior).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr

from ..table import log_uniform

PRIOR = {
    # All by hand.
    # Which family: ordered series draw from the ordered families, unordered from the others.
    "ordered_families": {"monotone": 0.25, "asymmetric": 0.1, "mean_reverting": 0.15, "birth_death": 0.15,
                         "embeddable": 0.15, "lifecycle": 0.1, "degradation": 0.1},
    "unordered_families": {"nominal": 0.35, "gravity": 0.25, "periodic": 0.2, "circulant": 0.2},
    # 25% of series from an exact family are its matrix as drawn: geometric dwells at the family's
    # own time scale and no extras. The rest use the dwell prior's time scale and the extras.
    "exact_prob": 0.25,
    # Ordinal profiles: increments LogU(0.2, 4) each. 75% of the time down = up times
    # exp(N(0, 0.3)) per increment, else drawn on their own. Asymmetric: up increments LogU(0.02,
    # 0.5) (long jumps up nearly as likely as short ones), one level down only.
    "increment": (0.2, 4.0), "symmetric_prob": 0.75, "asymmetry_sd": 0.3, "jump_increment": (0.02, 0.5),
    # How often an exact family's busiest state leaves per step, at its own time scale: U(0.02, 0.3).
    "leave": (0.02, 0.3),
    # Mean reverting: Rouwenhorst 50% (p and q U(0.5, 0.98)), else Tauchen with rho U(0.5, 0.98)
    # on a grid of +-U(1.5, 3) sds.
    "rouwenhorst_prob": 0.5, "persistence": (0.5, 0.98), "tauchen_width": (1.5, 3.0),
    # Birth-death: up and down rates LogU(0.2, 5) per level.
    "rate": (0.2, 5.0),
    # Embeddable: rates among the other states fall with distance (increments LogU(0.5, 3)),
    # downgrades (toward the last state) LogU(0.5, 3) times as common as upgrades. The way into the
    # absorbing last state is a jump from anywhere, at LogU(0.0005, 0.02) times the state's move
    # rate, rising LogU(1, 30)-fold from the first state to the second last. Horizon dt
    # LogU(0.02, 0.5) in units of the fastest exit.
    "notch_increment": (0.5, 3.0), "downgrade": (0.5, 3.0), "default_rate": (0.0005, 0.02),
    "default_rise": (1.0, 30.0), "horizon": (0.02, 0.5),
    # Lifecycle: up and down a tier LogU(0.2, 5), churn LogU(0.005, 0.2) of that; the last state
    # absorbing 50%, else won back at LogU(0.01, 0.2) of the busiest state's rate.
    "churn": (0.005, 0.2), "absorbing_prob": 0.5, "win_back": (0.01, 0.2),
    # Degradation: one level forward most likely, further ones falling by increments LogU(0.5, 4);
    # the last state absorbing 50%, else repaired to the first with probability U(0.2, 1) a step.
    "wear_increment": (0.5, 4.0), "repair": (0.2, 1.0),
    # Gravity: shares Dirichlet(2), places N(0, 1) in a plane, distances times LogU(0.3, 3).
    "share_concentration": 2.0, "friction": (0.3, 3.0),
    # Periodic: 2 to K classes of consecutive states, each row's weights over the next class Dirichlet(1).
    # Circulant: weights e^{-kappa (circular distance) + beta (direction)}, kappa LogU(0.3, 3) and
    # beta N(0, 0.7) (a prevailing rotation); staying U(0.3, 0.95).
    "kappa": (0.3, 3.0), "rotation": 0.7, "stay": (0.3, 0.95),
    # Nominal: costs LogU(0.1, 3); each move rare (cost U(5, 8)) with probability 0.2, keeping at
    # least one common way out of every state.
    "cost": (0.1, 3.0), "rare_prob": 0.2, "rare_cost": (5.0, 8.0),
}


@dataclass(frozen=True)
class Family:
    ordered: bool    # the states have an order: pushes move the chain up or down it
    monotone: bool   # P(i -> j) never rises with |i - j| on either side, and staying beats any one move
    exact: bool      # the family sets how long states last too (its diagonal), not only where to go
    build: Callable  # (rng, k, prior) -> a K x K stochastic matrix


def _moves(logw):
    """A matrix with zero diagonal from log-weights (-inf: never), each row normalised."""
    w = np.exp(logw - np.max(logw, axis=1, keepdims=True))
    np.fill_diagonal(w, 0.0)
    total = w.sum(axis=1, keepdims=True)
    return np.divide(w, total, out=np.zeros_like(w), where=total > 0)


def _with_diagonal(rates, leave):
    """Off-diagonal rates scaled so the busiest state leaves with probability ``leave`` a step;
    the diagonal is what is left."""
    rates = rates * (1 - np.eye(len(rates)))
    p = rates * leave / max(rates.sum(axis=1).max(), 1e-300)
    return p + np.diag(1 - p.sum(axis=1))


def ordinal(up, down):
    """Log-weights -(up[0] + ... + up[d-1]) d levels up and -(down[0] + ... + down[d-1]) d levels
    down: non-increasing in d on each side for increments >= 0 (inf: never that far)."""
    k = len(up) + 1
    cum_up, cum_down = np.concatenate([[0.0], np.cumsum(up)]), np.concatenate([[0.0], np.cumsum(down)])
    d = np.arange(k)[None, :] - np.arange(k)[:, None]
    return -np.where(d >= 0, cum_up[np.abs(d)], cum_down[np.abs(d)])


def _profiles(rng, k, pr):
    up = log_uniform(rng, pr["increment"], k - 1)
    if rng.random() < pr["symmetric_prob"]:
        return up, up * np.exp(rng.normal(0, pr["asymmetry_sd"], k - 1))
    return up, log_uniform(rng, pr["increment"], k - 1)


def monotone(rng, k, pr):
    return _moves(ordinal(*_profiles(rng, k, pr)))


def asymmetric(rng, k, pr):
    up = log_uniform(rng, pr["jump_increment"], k - 1)
    down = np.concatenate([log_uniform(rng, pr["increment"], 1), np.full(k - 2, np.inf)])
    return _moves(ordinal(up, down))


def rouwenhorst(k, p, q):
    """The Rouwenhorst matrix of k states (Kopecky and Suen's recursion)."""
    m = np.array([[p, 1 - p], [1 - q, q]])
    for n in range(3, k + 1):
        z = np.zeros((n, n))
        z[:-1, :-1] += p * m
        z[:-1, 1:] += (1 - p) * m
        z[1:, :-1] += (1 - q) * m
        z[1:, 1:] += q * m
        z[1:-1] /= 2
        m = z
    return m


def tauchen(k, rho, width):
    """Tauchen's discretised AR(1) y' = rho y + e on k points over +-width stationary sds."""
    y = np.linspace(-width, width, k) / np.sqrt(1 - rho * rho)
    half = (y[1] - y[0]) / 2
    z = y[None, :] - rho * y[:, None]
    upper = np.where(np.arange(k) < k - 1, ndtr(z + half), 1.0)
    lower = np.where(np.arange(k) > 0, ndtr(z - half), 0.0)
    return upper - lower


def mean_reverting(rng, k, pr):
    if rng.random() < pr["rouwenhorst_prob"]:
        return rouwenhorst(k, *rng.uniform(*pr["persistence"], 2))
    return tauchen(k, rng.uniform(*pr["persistence"]), rng.uniform(*pr["tauchen_width"]))


def birth_death(rng, k, pr):
    rates = np.zeros((k, k))
    i = np.arange(k - 1)
    rates[i, i + 1], rates[i + 1, i] = log_uniform(rng, pr["rate"], k - 1), log_uniform(rng, pr["rate"], k - 1)
    return _with_diagonal(rates, rng.uniform(*pr["leave"]))


def embeddable(rng, k, pr):
    """P = e^{Q dt}: Q's rates among the first k - 1 states fall with distance (down the order more
    common than up), and a jump straight to the last state, which is absorbing, comes from any."""
    up, down = log_uniform(rng, pr["notch_increment"], k - 1), log_uniform(rng, pr["notch_increment"], k - 1)
    q = np.exp(ordinal(up, down)) * (1 - np.eye(k))
    q = q * np.where(np.triu(np.ones((k, k)), 1) > 0, log_uniform(rng, pr["downgrade"]), 1.0)
    q[:, -1] = 0.0
    q[:, -1] = q.sum(axis=1).clip(1e-3) * log_uniform(rng, pr["default_rate"]) * log_uniform(rng, pr["default_rise"]) ** np.linspace(0, 1, k)
    q[-1] = 0.0
    q -= np.diag(q.sum(axis=1))
    p = np.maximum(expm(q * log_uniform(rng, pr["horizon"]) / -q.diagonal().min()), 0.0)
    return p / p.sum(axis=1, keepdims=True)


def lifecycle(rng, k, pr):
    """Tiers 0..k-2 move one up or down, or straight to the last state (churn)."""
    rates = np.zeros((k, k))
    i = np.arange(k - 2)
    rates[i, i + 1], rates[i + 1, i] = log_uniform(rng, pr["rate"], k - 2), log_uniform(rng, pr["rate"], k - 2)
    rates[:-1, -1] = rates[:-1].sum(axis=1).clip(1.0) * log_uniform(rng, pr["churn"], k - 1)
    if rng.random() > pr["absorbing_prob"]:
        rates[-1, : max(1, k - 2)] = rates.sum(axis=1).max() * log_uniform(rng, pr["win_back"]) / max(1, k - 2)
    return _with_diagonal(rates, rng.uniform(*pr["leave"]))


def degradation(rng, k, pr):
    """Wear only moves forward, one level most likely; the last state fails for good or is repaired."""
    inc = np.concatenate([[0.0], log_uniform(rng, pr["wear_increment"], k - 2)])
    d = np.arange(k)[None, :] - np.arange(k)[:, None]
    rates = np.where(d > 0, np.exp(-np.cumsum(inc)[np.maximum(d - 1, 0)]), 0.0)
    p = _with_diagonal(rates, rng.uniform(*pr["leave"]))
    if rng.random() > pr["absorbing_prob"]:
        repair = rng.uniform(*pr["repair"])
        p[-1, 0], p[-1, -1] = repair, 1 - repair
    return p


def gravity(rng, k, pr):
    """P_ij = c pi_j e^{-d(i, j)}: pi_i P_ij is symmetric, so the chain is reversible with pi."""
    share = rng.dirichlet(np.full(k, pr["share_concentration"]))
    place = rng.normal(size=(k, 2))
    d = log_uniform(rng, pr["friction"]) * np.linalg.norm(place[:, None] - place[None], axis=2)
    return _with_diagonal(share[None, :] * np.exp(-d), rng.uniform(*pr["leave"]))


def periodic(rng, k, pr):
    """Consecutive states in d classes; each row's weight is all on the next class."""
    d = int(rng.integers(2, k + 1))
    cuts = np.sort(rng.choice(np.arange(1, k), d - 1, replace=False))
    cls = np.searchsorted(cuts, np.arange(k), side="right")
    nxt = (cls[:, None] + 1) % d == cls[None, :]
    w = np.where(nxt, rng.exponential(size=(k, k)), 0.0)  # Dirichlet(1) once normalised
    return w / w.sum(axis=1, keepdims=True)


def circulant(rng, k, pr):
    m = np.arange(1, k)
    circular = np.minimum(m, k - m)
    direction = np.sign(k - 2 * m)  # +1 the short way round forward, -1 backward
    c = np.exp(-log_uniform(rng, pr["kappa"]) * circular + rng.normal(0, pr["rotation"]) * direction)
    c = np.concatenate([[0.0], c / c.sum()])
    stay = rng.uniform(*pr["stay"])
    c = (1 - stay) * c + stay * (np.arange(k) == 0)
    return c[(np.arange(k)[None, :] - np.arange(k)[:, None]) % k]


def nominal(rng, k, pr):
    costs = log_uniform(rng, pr["cost"], (k, k))
    rare = rng.random((k, k)) < pr["rare_prob"]
    costs = np.where(rare, rng.uniform(*pr["rare_cost"], (k, k)), costs)
    others = ~np.eye(k, dtype=bool)
    for i in np.flatnonzero((rare | ~others).all(axis=1)):  # at least one common way out
        costs[i, np.argmin(np.where(others[i], costs[i], np.inf))] = pr["cost"][1]
    return _moves(-costs)


FAMILIES = {
    "monotone": Family(True, True, False, monotone),
    "asymmetric": Family(True, True, False, asymmetric),
    "mean_reverting": Family(True, False, True, mean_reverting),
    "birth_death": Family(True, False, True, birth_death),
    "embeddable": Family(True, False, True, embeddable),
    "lifecycle": Family(True, False, True, lifecycle),
    "degradation": Family(True, False, True, degradation),
    "gravity": Family(False, False, True, gravity),
    "periodic": Family(False, False, True, periodic),
    "circulant": Family(False, False, True, circulant),
    "nominal": Family(False, False, False, nominal),
}
NAMES = tuple(FAMILIES)
