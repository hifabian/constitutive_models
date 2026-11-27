import numpy as np
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from keyword import iskeyword


# ASCII spellings of Greek letters
_GREEK = {"α": ["alpha"], "β": ["beta"], "γ": ["gamma"], "δ": ["delta"],
          "ε": ["epsilon", "eps"], "ζ": ["zeta"], "η": ["eta"], "θ": ["theta"],
          "κ": ["kappa"], "λ": ["lam"], "μ": ["mu"], "ν": ["nu"],
          "ξ": ["xi"], "ρ": ["rho"], "σ": ["sigma"], "τ": ["tau"], "φ": ["phi"],
          "χ": ["chi"], "ψ": ["psi"], "ω": ["omega"]}


def _ascii_names(field):
    """ASCII spellings of a field name: 'τ_y' -> ['tau_y'], 'ε' -> ['epsilon', 'eps']."""
    names = [""]
    for ch in field:
        names = [n + alt for n in names for alt in _GREEK.get(ch, [ch])]
    names = [n + "_" if iskeyword(n) else n for n in names]
    return [n for n in dict.fromkeys(names) if n != field]


def model(cls):
    cls = dataclass(frozen=True, kw_only=True)(cls)
    cls._alias = {a: f.name for f in fields(cls) for a in _ascii_names(f.name)}
    init = cls.__init__

    @functools.wraps(init)
    def __init__(self, **kw):
        init(self, **cls._canonical(kw))

    cls.__init__ = __init__
    return cls


@dataclass(frozen=True, kw_only=True)
class ConstitutiveModel(ABC):
    """
    Constitutive model for a complex fluid in a rheometric flow.

    Elastic models follow the evolution equation
        -dA/dt = rhs(A, ∇u)
    where the extra stress is
        τ = stress_tensor(A, ∇u)
    and optionally
        constraint(A) = 0
    for steady state. Model parameters are implied, with ∇u non-dimensionalized
    according to the nominal relaxation time λ and stress using η0.

    Inelastic models only support steady simulations.

    Conventions:
        ∇u = gradU = (∂u_j/∂x_i) in units 1/λ
        t in units λ
        τ in units η0/λ
        u·∇A == 0 (only ∇u dependence)
        |A| = √tr(A@A) (Frobenius norm)
    """
    inelastic = False

    @classmethod
    def _canonical(cls, kw):
        out = {}
        for key, value in kw.items():
            name = cls._alias.get(key, key)
            if name in out:
                raise TypeError(f"{cls.__name__}: parameter '{name}' given twice")
            out[name] = value
        return out

    def __getattr__(self, name):
        alias = getattr(type(self), "_alias", {})
        if name in alias:
            return getattr(self, alias[name])
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    @property
    def name(self):
        return type(self).__name__

    @abstractmethod
    def rhs(self, A, gradU):
        """ -dA/dt = rhs(A, gradU) """
        pass

    @abstractmethod
    def stress_tensor(self, A, gradU):
        pass

    def constraint(self, A):
        """ Constraint on A if necessary """
        return 0.0

    def zero_state(self, ndim):
        """ A at gradU = 0 """
        return np.eye(ndim)

    def initial_guess(self, gradU):
        """ Initial guess for steady simulations """
        return self.zero_state(gradU.shape[0])

    @staticmethod
    def upper_convected(gradU, A):
        return -gradU.T @ A - A @ gradU

    @staticmethod
    def lower_convected(gradU, A):
        return gradU @ A + A @ gradU.T