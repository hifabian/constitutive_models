import numpy as np

from scipy.integrate import OdeSolver
from numpy.typing import NDArray

import flows.flow as flow
from models.ConstitutiveModel import ConstitutiveModel


def steady(
    ndim: int,
    model: ConstitutiveModel,
    Wimax: float,
    Wi0: float = 1e-5,
    pal_kwargs: dict = {}
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simple shear flow for different constitutive models."""
    gradU0 = np.array([[0.0, 0.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 0.0, 0.0]])[:ndim,:ndim]
    gradU = lambda s: s*gradU0
    return flow.steady(gradU, model, Wimax, Wi0, pal_kwargs=pal_kwargs)


def startup(
    ndim: int,
    model: ConstitutiveModel,
    Wi: float,
    tf: float = 1e4,
    method: str | OdeSolver = 'LSODA'
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Startup shear flow for different constitutive models."""
    gradU0 = Wi*np.array([[0.0, 0.0, 0.0],
                          [1.0, 0.0, 0.0],
                          [0.0, 0.0, 0.0]])[:ndim,:ndim]
    A0 = model.zero_state(ndim)
    return flow.transient(lambda t: gradU0, model, A0, (0.0, tf), method=method)


def relaxation(
    ndim: int,
    model: ConstitutiveModel,
    γ: float,
    dt: float,
    tf: float = 1e4,
    method: str | OdeSolver = 'LSODA'
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Relaxation (step strain) flow for different constitutive models."""
    gradU = lambda t: np.array([[0.0, 0.0, 0.0],
                                [γ/np.sqrt(np.pi*dt**2/36)*np.exp(-(t-dt/2)**2/(dt**2/36)), 0.0, 0.0],
                                [0.0, 0.0, 0.0]])[:ndim,:ndim]
    A0 = model.zero_state(ndim)
    return flow.transient(gradU, model, A0, (0.0, tf), method=method)


def cessation(
    ndim: int,
    model: ConstitutiveModel,
    dγ0: float,
    tf: float = 1e4,
    method: str | OdeSolver = 'LSODA'
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cessation low for different constitutive models."""
    gradU0 = np.array([[0.0, 0.0, 0.0],
                       [dγ0, 0.0, 0.0],
                       [0.0, 0.0, 0.0]])[:ndim,:ndim]
    A0 = flow.solve_initial(gradU0, model)

    gradU = lambda t: np.array([[0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0]])[:ndim,:ndim]
    return flow.transient(gradU, model, A0, (0.0, tf), method=method)