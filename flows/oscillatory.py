import numpy as np

from scipy.integrate import OdeSolver
from collections.abc import Callable
from numpy.typing import NDArray

import flows.flow as flow
from models.ConstitutiveModel import ConstitutiveModel


def shear(
    ndim: int,
    model: ConstitutiveModel,
    dγdt: Callable[[float], float],
    t: NDArray,
    method: str | OdeSolver = 'LSODA'
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Oscillatory shear for different constitutive models.

    Can be used for small amplitude oscillatory shear (SAOS), large amplitude
    oscillatory shear (LAOS), or chirp rheology.

    Parameters
    ----------
    ndim : int
        Number of dimensions.
    Wi : float
        Wi-value, corresponding to relaxation time here.
    model : ConstitutiveModel
        Constitutive model.
    dγdt : lambda(t)
        Shear rate function driving the flow.
    t : ndarray
        Times to store solution

    Returns
    -------
    t : ndarray
        Time points.
    τ : ndarray
        Extra (polymeric and viscous) stress tensors.
    """
    gradU = lambda t: np.array([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0]])[:ndim,:ndim]*dγdt(t)
    A0 = model.zero_state(ndim)
    return flow.transient(gradU, model, A0, (t[0], t[-1]), t_eval=t, method=method)