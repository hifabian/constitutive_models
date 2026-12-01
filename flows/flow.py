import numpy as np
import warnings
from scipy.optimize import root
from scipy.integrate import solve_ivp

from scipy.integrate import OdeSolver
from collections.abc import Callable
from numpy.typing import NDArray

import utils
from algorithms import pseudo_arclength
from models.ConstitutiveModel import ConstitutiveModel


def steady(
    gradU: Callable[[float], NDArray[np.float64]],
    model: ConstitutiveModel,
    smax: float,
    s0: float = 1e-5,
    pal_kwargs: dict = {}
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Steady flow for different constitutive models given a rheometric flow.
    This uses a pseudo-arclength continuation on the order parameter 's',
    where gradU = gradU(s).

    Parameters
    ----------
    gradU(s) : callable[[float], ndarray]
        Velocity gradient as function of order parameter 's'.
    model : ConstitutiveModel
        Constitutive model.
    smax : float
        Maximal 's'-value.
    s0 : float, optional
        Starting vale of 's'.
    pal_kwargs : dict, optional
        Parameters for pseudo-arclength continuation.

    Returns
    -------
    s : ndarray
        Control parameter at each step.
    τ : ndarray
        Extra (polymeric and viscous) stress tensors.
    """
    warnings.formatwarning = utils.warning_format
    shape = model.zero_state(gradU(s0).shape[0]).shape

    # Residual and residual for arclength
    residual = lambda A, s: model.rhs(A, gradU(s)) + model.constraint(A)*A
    adj_residual = lambda T: residual(T[:-1].reshape(shape), T[-1]).ravel()

    # Run pseudo-arclength continuation
    T0 = np.hstack([model.initial_guess(gradU(s0)).ravel(), s0])
    T = pseudo_arclength(adj_residual, T0, smax, **pal_kwargs)

    # Transform output
    s = np.array([t[-1] for t in T])
    τ = np.array([model.stress_tensor(t[:-1].reshape(shape), gradU(si))
                  for t, si in zip(T,s)])
    return s, τ


def transient(
    gradU: Callable[[float], NDArray[np.float64]],
    model: ConstitutiveModel,
    A0: NDArray[np.float64],
    t_span: tuple[float, float],
    t_eval: NDArray[np.float64] | None = None,
    method: str | OdeSolver = 'BDF'
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Transient flow for different constitutive models given a rheometric flow.
    Note that we generally expect the equations to be stiff.

    Parameters
    ----------
    gradU(t) : callable[[float], ndarray]
        Velocity gradient as function time 't'.
    model : ConstitutiveModel
        Constitutive model.
    A0 : ndarray
        Initial state of model.
    t_span : tuple(float, float)
        Interval of integration (t0, tf).
    t_eval : ndarray or None, optional
        Times to store solution.
    method : str or OdeSolver, optional
        Integration method.

    Returns
    -------
    t : ndarray
        Time points.
    τ : ndarray
        Extra (polymeric and viscous) stress tensors.
    """
    warnings.formatwarning = utils.warning_format
    shape = A0.shape

    # RHS
    rhs = lambda t, A: -model.rhs(A, gradU(t))
    adj_rhs = lambda t, A: rhs(t, A.reshape(shape)).ravel()

    # Run ODE
    res = solve_ivp(adj_rhs, t_span, A0.ravel(), t_eval=t_eval, method=method)

    if not res.success:
        warnings.warn(f"method {method} failed. Try different method!",
                        RuntimeWarning)

    # Transform output
    t = res.t
    τ = np.array([model.stress_tensor(A.reshape(shape), gradU(ti))
                  for A, ti in zip(res.y.T,t)])
    return t, τ


def solve_initial(
    gradU0: NDArray[np.float64],
    model: ConstitutiveModel,
    smin: float = 1e-4,
    maxit: int = 1000,
) -> NDArray[np.float64]:
    """
    Solve for initial state for a constitutive model given a rheometric flow.
    This is done iteratively, assuming that gradU->0 is solvable. Starting from
    and initial and target gradU, it is thus successively decreased before then
    increased again to the original value.

    Parameters
    ----------
    gradU0 : ndarray
        Initial velocity gradient.
    model : ConstitutiveModel
        Constitutive model.
    smin : float, optional
        Minimum value to multiply gradU0 for solvable state.
    maxit : int, optional
        Maximum itertation number.

    Returns
    -------
    A0 : ndarray
        Initial state of the model.
    """
    warnings.formatwarning = utils.warning_format
    A0 = model.initial_guess(gradU0)
    shape = A0.shape

    def solve(s0, model, A0):
        gradUs = gradU0*s0
        residual = lambda A: model.rhs(A, gradUs) + model.constraint(A)*A
        adj_residual = lambda A: residual(A.reshape(shape)).ravel()
        return root(lambda u: adj_residual(u), x0=A0, method='hybr')

    sol = solve(1.0, model, A0.ravel())
    if not sol.success:
        warnings.warn(f"Failed to find initial state for gradU0*{1.0} and {model.name}. Decreasing factor.",
                       RuntimeWarning)
        attempts = 1
        sr = 1 / 4
        sol = solve(sr, model, model.initial_guess(gradU0*sr).ravel())
        while attempts < maxit and ((not sol.success and sr >= smin*4) or not np.isclose(sr, 1.0)):
            attempts += 1
            if not sol.success and sr >= smin*4:
                sr /= 4
                sol = solve(sr, model, model.initial_guess(gradU0*sr).ravel())
            else:
                sr *= 2
                sol = solve(sr, model, sol.x)
        if not sol.success or not np.isclose(sr, 1.0):
            raise RuntimeError(f"Failed to find initial state for gradU0 and {model.name}. Stopping ...")
    return sol.x.reshape(shape)