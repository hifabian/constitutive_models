import numpy as np

from scipy.integrate import OdeSolver
from numpy.typing import NDArray

import flows.flow as flow
from models.ConstitutiveModel import ConstitutiveModel


def steady(
    ndim: int,
    model: ConstitutiveModel,
    b: float,
    Wimax: float,
    Wi0: float = 1e-5,
    pal_kwargs: dict = {}
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Steady extensional flow for different constitutive models (b=0 for uniaxial, b=1 for planar)."""
    if ndim == 3:
        gradU0 = np.array([[-0.5*(1+b), 0.0, 0.0],
                           [ 0.0,-0.5*(1-b), 0.0],
                           [ 0.0,       0.0, 1.0]])
    elif ndim == 2:  # always planar extension
        gradU0 = np.array([[-1.0, 0.0],
                           [ 0.0, 1.0]])
    else:
        raise ValueError(f"ndim must be 2 or 3, not {ndim}")
    gradU = lambda s: s*gradU0
    return flow.steady(gradU, model, Wimax, Wi0, pal_kwargs=pal_kwargs)


def step(
    ndim: int,
    model: ConstitutiveModel,
    b: float,
    Wi: float,
    tchange: float = 0.2,
    tf: float = 1e4,
    method: str | OdeSolver = 'LSODA'
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Step extensional flow for different constitutive models."""
    if ndim == 3:
        gradU0 = Wi*np.array([[-0.5*(1+b), 0.0, 0.0],
                              [ 0.0,-0.5*(1-b), 0.0],
                              [ 0.0,       0.0, 1.0]])
    elif ndim == 2:
        gradU0 = Wi*np.array([[-1.0, 0.0],
                              [ 0.0,1.0]])
    else:
        raise ValueError("ndim must be 2 or 3")
    # Off-On function
    t_control = lambda t: 1.0 if t < tf * tchange else 0.01
    A0 = model.zero_state(ndim)
    return flow.transient(lambda t: t_control(t)*gradU0, model, A0, (0.0, tf), method=method)