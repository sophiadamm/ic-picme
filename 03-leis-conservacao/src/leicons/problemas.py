from dataclasses import dataclass
from collections.abc import Callable
import numpy as np


@dataclass
class Lei:
    """Lei de conservação escalar u_t + f(u)_x = 0."""
    f: Callable[[np.ndarray], np.ndarray]    # fluxo físico
    df: Callable[[np.ndarray], np.ndarray]   # velocidade característica a(u) = f'(u)
    nome: str

burgers = Lei(f=lambda u: 0.5 * u**2, df=lambda u: u, nome="Burgers")