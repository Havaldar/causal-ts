"""The library of nonlinear systems, one block per system: its equations (compiled with numba) and
its spec (coefficient names, usual values and how far they are jittered, a starting state, the
integration step, and how long it takes to settle onto its attractor).

Every system is an autonomous ODE dx/dt = f(x; c) on a state of ``dim`` coordinates, of which
the first ``observed`` are the ones a series can read out. Forced systems (Duffing, SEIR) carry
their drive as a phase oscillator (cos, sin) in the last two, unobserved, coordinates, so every
system is autonomous and its whole state is a vector. Mackey-Glass is a delay equation: its
state is its own history on a grid of ``HISTORY`` steps per delay, now first.

All values below are by hand: the textbook settings of each system (the references in each
block), a log-normal jitter per coefficient (``spread`` is the sd of log c at full jitter; 0
keeps it fixed) and an integration step small enough for 4th-order Runge-Kutta over the whole
jitter range. ``settle`` and ``window`` are in the system's own time: how long a draw runs before
the series may start, and how long it is then watched (table.py) to see whether it settled.

Numba's cache does not notice edits to this file from the kernels in table.py: after editing
the equations, delete generators/attractors/__pycache__/*.nbi and *.nbc.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class System:
    name: str
    dim: int                     # coordinates of the state
    observed: int                # the first `observed` coordinates can be read out
    coefficients: tuple[str, ...]
    defaults: tuple[float, ...]  # the usual values
    spread: tuple[float, ...]    # sd of log(coefficient) at full jitter
    start: tuple[float, ...]     # a state to start settling from (observed ones get jittered)
    step: float                  # RK4 step
    settle: float                # time run before the series may start
    window: float                # time watched after that
    shake: float = 0.3           # sd of the log-normal factor on the start's observed coordinates


HISTORY = 64  # Mackey-Glass: grid steps per delay


# Chaos ---------------------------------------------------------------------------------------

# Lorenz (1963): convection rolls. Chaotic at rho 28; fixed points below ~24.7, cycles in windows above.
LORENZ = System("lorenz", 3, 3, ("sigma", "rho", "beta"), (10.0, 28.0, 8 / 3), (0.15, 0.3, 0.15),
                (-8.0, 7.0, 27.0), 0.01, 20.0, 30.0)


@njit(cache=True, error_model="numpy")
def lorenz(c, x, dx):
    dx[0] = c[0] * (x[1] - x[0])
    dx[1] = x[0] * (c[1] - x[2]) - x[1]
    dx[2] = x[0] * x[1] - c[2] * x[2]


# Rossler (1976): a single folded band; spiral chaos at (0.2, 0.2, 5.7), period doubling below.
ROSSLER = System("rossler", 3, 3, ("a", "b", "c"), (0.2, 0.2, 5.7), (0.25, 0.3, 0.25),
                 (1.0, 1.0, 0.0), 0.04, 100.0, 150.0)


@njit(cache=True, error_model="numpy")
def rossler(c, x, dx):
    dx[0] = -x[1] - x[2]
    dx[1] = x[0] + c[0] * x[1]
    dx[2] = c[1] + x[2] * (x[0] - c[2])


# Chua's circuit (Matsumoto, Chua & Komuro 1985): the double scroll, a piecewise-linear diode.
CHUA = System("chua", 3, 3, ("alpha", "beta", "m0", "m1"), (15.6, 28.0, -1.143, -0.714), (0.08, 0.08, 0.04, 0.04),
              (0.7, 0.0, 0.0), 0.02, 40.0, 80.0)


@njit(cache=True, error_model="numpy")
def chua(c, x, dx):
    diode = c[3] * x[0] + 0.5 * (c[2] - c[3]) * (abs(x[0] + 1.0) - abs(x[0] - 1.0))
    dx[0] = c[0] * (x[1] - x[0] - diode)
    dx[1] = x[0] - x[1] + x[2]
    dx[2] = -c[1] * x[1]


# Thomas (1999): cyclically symmetric, a particle in a lattice of forces; chaotic for b < ~0.21.
THOMAS = System("thomas", 3, 3, ("b",), (0.19,), (0.15,), (0.1, 0.0, 0.0), 0.2, 300.0, 600.0)


@njit(cache=True, error_model="numpy")
def thomas(c, x, dx):
    dx[0] = math.sin(x[1]) - c[0] * x[0]
    dx[1] = math.sin(x[2]) - c[0] * x[1]
    dx[2] = math.sin(x[0]) - c[0] * x[2]


# Halvorsen (Sprott 2010): cyclically symmetric, three-lobed chaos.
HALVORSEN = System("halvorsen", 3, 3, ("a",), (1.89,), (0.08,), (-1.48, -1.51, 2.04), 0.01, 20.0, 40.0)


@njit(cache=True, error_model="numpy")
def halvorsen(c, x, dx):
    dx[0] = -c[0] * x[0] - 4 * x[1] - 4 * x[2] - x[1] * x[1]
    dx[1] = -c[0] * x[1] - 4 * x[2] - 4 * x[0] - x[2] * x[2]
    dx[2] = -c[0] * x[2] - 4 * x[0] - 4 * x[1] - x[0] * x[0]


# Lorenz-96 (Lorenz 1996), 6 sites on a ring: travelling waves (F ~ 2-5) to weak chaos (F ~ 8).
LORENZ96 = System("lorenz96", 6, 6, ("F",), (8.0,), (0.35,), (8.01, 8.0, 8.0, 8.0, 8.0, 8.0), 0.02, 20.0, 40.0)


@njit(cache=True, error_model="numpy")
def lorenz96(c, x, dx):
    n = 6
    for i in range(n):
        dx[i] = (x[(i + 1) % n] - x[(i + n - 2) % n]) * x[(i + n - 1) % n] - x[i] + c[0]


# Oscillators: relaxation, spiking, bursting -----------------------------------------------------

# Van der Pol (1926): a sine at small mu, a relaxation oscillation (slow drift, fast jump) at large mu.
VAN_DER_POL = System("van_der_pol", 2, 2, ("mu",), (2.0,), (0.8,), (2.0, 0.0), 0.02, 60.0, 150.0)


@njit(cache=True, error_model="numpy")
def van_der_pol(c, x, dx):
    dx[0] = x[1]
    dx[1] = c[0] * (1.0 - x[0] * x[0]) * x[1] - x[0]


# FitzHugh-Nagumo (FitzHugh 1961): a neuron's spikes, fast voltage and slow recovery.
FITZHUGH_NAGUMO = System("fitzhugh_nagumo", 2, 2, ("a", "b", "eps", "I"), (0.7, 0.8, 0.08, 0.5),
                         (0.15, 0.15, 0.4, 0.2), (-1.0, 1.0), 0.2, 300.0, 500.0)


@njit(cache=True, error_model="numpy")
def fitzhugh_nagumo(c, x, dx):
    dx[0] = x[0] - x[0] ** 3 / 3.0 - x[1] + c[3]
    dx[1] = c[2] * (x[0] + c[0] - c[1] * x[1])


# Hindmarsh-Rose (1984): bursts of spikes separated by quiet spells; r sets the slow time scale.
HINDMARSH_ROSE = System("hindmarsh_rose", 3, 3, ("a", "b", "c", "d", "r", "s", "x_rest", "I"),
                        (1.0, 3.0, 1.0, 5.0, 0.006, 4.0, -1.6, 3.0), (0.0, 0.04, 0.0, 0.0, 0.4, 0.04, 0.0, 0.08),
                        (-1.6, -10.0, 2.0), 0.1, 600.0, 1000.0)


@njit(cache=True, error_model="numpy")
def hindmarsh_rose(c, x, dx):
    dx[0] = x[1] - c[0] * x[0] ** 3 + c[1] * x[0] * x[0] - x[2] + c[7]
    dx[1] = c[2] - c[3] * x[0] * x[0] - x[1]
    dx[2] = c[4] * (c[5] * (x[0] - c[6]) - x[2])


# Brusselator (Prigogine & Lefever 1968): an autocatalytic reaction; a cycle when B > 1 + A^2.
BRUSSELATOR = System("brusselator", 2, 2, ("A", "B"), (1.0, 3.0), (0.25, 0.2), (1.0, 1.0), 0.02, 60.0, 120.0)


@njit(cache=True, error_model="numpy")
def brusselator(c, x, dx):
    dx[0] = c[0] + x[0] * x[0] * x[1] - (c[1] + 1.0) * x[0]
    dx[1] = c[1] * x[0] - x[0] * x[0] * x[1]


# Duffing (1918): a periodically driven double-well spring; cycles, subharmonics and chaos.
# The drive cos(omega t) is the phase oscillator (x[2], x[3]).
DUFFING = System("duffing", 4, 2, ("delta", "alpha", "beta", "gamma", "omega"), (0.3, -1.0, 1.0, 0.5, 1.2),
                 (0.3, 0.2, 0.2, 0.3, 0.15), (1.0, 0.0, 1.0, 0.0), 0.05, 150.0, 300.0)


@njit(cache=True, error_model="numpy")
def duffing(c, x, dx):
    dx[0] = x[1]
    dx[1] = -c[0] * x[1] - c[1] * x[0] - c[2] * x[0] ** 3 + c[3] * x[2]
    dx[2] = -c[4] * x[3]
    dx[3] = c[4] * x[2]


# Ecology and epidemics ----------------------------------------------------------------------------

# Lotka-Volterra predator and prey (Lotka 1925, Volterra 1926): closed orbits set by the start.
LOTKA_VOLTERRA = System("lotka_volterra", 2, 2, ("alpha", "beta", "delta", "gamma"), (1.1, 0.4, 0.1, 0.4),
                        (0.25, 0.25, 0.25, 0.25), (10.0, 4.0), 0.04, 20.0, 120.0)


@njit(cache=True, error_model="numpy")
def lotka_volterra(c, x, dx):
    dx[0] = c[0] * x[0] - c[1] * x[0] * x[1]
    dx[1] = c[2] * x[0] * x[1] - c[3] * x[1]


# Four competing species (Vano, Wildenberg, Anderson, Noel & Sprott 2006): chaotic populations.
# Coefficients: growth rates r_1..r_4, then the competition matrix row by row.
_VANO_R = (1.0, 0.72, 1.53, 1.27)
_VANO_A = (1.0, 1.09, 1.52, 0.0, 0.0, 1.0, 0.44, 1.36, 2.33, 0.0, 1.0, 0.47, 1.21, 0.51, 0.35, 1.0)
COMPETITION = System("competition", 4, 4, tuple(f"r{i}" for i in range(1, 5)) + tuple(f"a{i}{j}" for i in range(1, 5) for j in range(1, 5)),
                     _VANO_R + _VANO_A, (0.03,) * 20, (0.3, 0.4, 0.3, 0.2), 0.2, 600.0, 800.0)


@njit(cache=True, error_model="numpy")
def competition(c, x, dx):
    for i in range(4):
        pressure = 1.0
        for j in range(4):
            pressure -= c[4 + 4 * i + j] * x[j]
        dx[i] = c[i] * x[i] * pressure


# SEIR with births and a seasonal contact rate (Olsen & Schaffer 1990; Earn et al. 2000): yearly,
# biennial and irregular epidemics, as measles. Time in years; the state is (log S, log E, log I)
# so tiny troughs stay positive, plus the yearly phase (x[3], x[4]). R0 sets the contact rate.
SEIR = System("seir", 5, 3, ("R0", "seasonality", "births", "latent", "infectious"),
              (17.0, 0.28, 0.02, 8 / 365, 5 / 365), (0.3, 0.4, 0.3, 0.2, 0.2),
              (math.log(0.06), math.log(1e-4), math.log(1e-4), 1.0, 0.0), 0.01, 60.0, 40.0,
              shake=0.0)  # in logs already: a factor would put E and I orders of magnitude apart, too stiff for RK4


@njit(cache=True, error_model="numpy")
def seir(c, x, dx):
    mu, sigma, gamma = c[2], 1.0 / c[3], 1.0 / c[4]
    beta = c[0] * (sigma + mu) * (gamma + mu) / sigma * (1.0 + c[1] * x[3])
    dx[0] = mu * math.exp(-x[0]) - beta * math.exp(x[2]) - mu
    dx[1] = beta * math.exp(x[0] + x[2] - x[1]) - (sigma + mu)
    dx[2] = sigma * math.exp(x[1] - x[2]) - (gamma + mu)
    dx[3] = -2 * math.pi * x[4]
    dx[4] = 2 * math.pi * x[3]


# Delay ----------------------------------------------------------------------------------------

# Mackey-Glass (1977): blood-cell production with a delay; a cycle at tau ~ 7, chaos at 17 and past.
# The state is x on the grid x(t), x(t - h), ..., x(t - tau), h = tau / HISTORY.
MACKEY_GLASS = System("mackey_glass", HISTORY + 1, 1, ("beta", "gamma", "n", "tau"), (0.2, 0.1, 10.0, 17.0),
                      (0.08, 0.08, 0.08, 0.25), (1.2,) * (HISTORY + 1), 0.0, 1000.0, 1500.0)


@njit(cache=True, error_model="numpy")
def _mackey_glass(c, x, delayed, push):
    return c[0] * delayed / (1.0 + delayed ** c[2]) - c[1] * x + push


@njit(cache=True, error_model="numpy")
def delay_step(c, hist, h, push):
    """One RK4 step of Mackey-Glass on its history grid (method of steps): the delayed value at the
    half step is the mean of its grid neighbours; then the history shifts by one."""
    k = hist.size - 1
    x, early, late = hist[0], hist[k], hist[k - 1]
    mid = 0.5 * (early + late)
    k1 = _mackey_glass(c, x, early, push)
    k2 = _mackey_glass(c, x + 0.5 * h * k1, mid, push)
    k3 = _mackey_glass(c, x + 0.5 * h * k2, mid, push)
    k4 = _mackey_glass(c, x + h * k3, late, push)
    for j in range(k, 0, -1):
        hist[j] = hist[j - 1]
    hist[0] = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


# The library, in code order ---------------------------------------------------------------------

SYSTEMS = (LORENZ, ROSSLER, CHUA, THOMAS, HALVORSEN, LORENZ96, VAN_DER_POL, FITZHUGH_NAGUMO, HINDMARSH_ROSE,
           BRUSSELATOR, DUFFING, LOTKA_VOLTERRA, COMPETITION, SEIR, MACKEY_GLASS)
NAMES = tuple(s.name for s in SYSTEMS)
INDEX = {name: k for k, name in enumerate(NAMES)}
MG = INDEX["mackey_glass"]
MAX_DIM = max(s.dim for s in SYSTEMS)
MAX_COEFFICIENTS = max(len(s.defaults) for s in SYSTEMS)


def _padded(field: str, width: int) -> np.ndarray:
    out = np.zeros((len(SYSTEMS), width))
    for k, s in enumerate(SYSTEMS):
        v = getattr(s, field)
        out[k, :len(v)] = v
    return out


# Per system, as arrays indexed by code (padded with zeros).
DIM = np.array([s.dim for s in SYSTEMS])
OBSERVED = np.array([s.observed for s in SYSTEMS])
N_COEFFICIENTS = np.array([len(s.defaults) for s in SYSTEMS])
DEFAULTS = _padded("defaults", MAX_COEFFICIENTS)
SPREAD = _padded("spread", MAX_COEFFICIENTS)
START = _padded("start", MAX_DIM)
SETTLE = np.array([s.settle for s in SYSTEMS])
SHAKE = np.array([s.shake for s in SYSTEMS])
WINDOW = np.array([s.window for s in SYSTEMS])


def step_size(system: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """The RK4 step of each row: the system's own, or tau / HISTORY for Mackey-Glass."""
    fixed = np.array([s.step for s in SYSTEMS])[system]
    return np.where(system == MG, coefficients[:, 3] / HISTORY, fixed)


@njit(cache=True, error_model="numpy")
def derivative(system, c, x, dx):
    """dx/dt of system number ``system`` (an index into SYSTEMS) at x, into dx. The kernels in
    table.py are compiled once per system (``system`` is a literal there), so this chain of tests
    is resolved when compiling, not at every step."""
    if system == 0:
        lorenz(c, x, dx)
    elif system == 1:
        rossler(c, x, dx)
    elif system == 2:
        chua(c, x, dx)
    elif system == 3:
        thomas(c, x, dx)
    elif system == 4:
        halvorsen(c, x, dx)
    elif system == 5:
        lorenz96(c, x, dx)
    elif system == 6:
        van_der_pol(c, x, dx)
    elif system == 7:
        fitzhugh_nagumo(c, x, dx)
    elif system == 8:
        hindmarsh_rose(c, x, dx)
    elif system == 9:
        brusselator(c, x, dx)
    elif system == 10:
        duffing(c, x, dx)
    elif system == 11:
        lotka_volterra(c, x, dx)
    elif system == 12:
        competition(c, x, dx)
    elif system == 13:
        seir(c, x, dx)


@njit(cache=True, error_model="numpy")
def step(system, c, x, h, equation, push, work):
    """Advance the state x by h in place. ``push`` is added to the rate of coordinate ``equation``
    (the forcing); ``work`` is scratch space of shape (5, len(x))."""
    if system == 14:  # Mackey-Glass
        delay_step(c, x, h, push)
        return
    k1, k2, k3, k4, y = work[0], work[1], work[2], work[3], work[4]
    d = x.size
    derivative(system, c, x, k1)
    k1[equation] += push
    for j in range(d):
        y[j] = x[j] + 0.5 * h * k1[j]
    derivative(system, c, y, k2)
    k2[equation] += push
    for j in range(d):
        y[j] = x[j] + 0.5 * h * k2[j]
    derivative(system, c, y, k3)
    k3[equation] += push
    for j in range(d):
        y[j] = x[j] + h * k3[j]
    derivative(system, c, y, k4)
    k4[equation] += push
    for j in range(d):
        x[j] += h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
