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

@dataclass
class Riemann:
    """Problema de Riemann para lei de sonservação escalar"""
    lei: Lei
    uL: float
    uR: float
    x0: float = 0.0 # Assumimos que essa é a localização da descontinuidade
    x_lim: tuple[float, float] = (-2.0, 2.0) #Limites do domínio espacial
    nome: str = ""

    # Condição inicial u(x, 0) = u_0(x) avaliada nos pontos da malha
    def u0(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.where(x < self.x0, self.uL, self.uR)

    def solucao_exata(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.lei.nome != "Burgers":
            raise NotImplementedError("Solução exata de Riemann implementada apenas para Burgers.")

        x = np.asarray(x, dtype=float)
        if t <= 0.0:
            return self.u0(x)

        dx = x - self.x0  #distancia ao ponto de descontinuidade

        # Caso 1: Choque (uL > uR)
        if self.uL > self.uR:
            s = 0.5 * (self.uL + self.uR)  # Velocidade de choque - Rankine-Hugoniot
            return np.where(dx < s * t, self.uL, self.uR)

        # Caso 2: Rarefação (uL <= uR)
        xi = dx / t 
        return np.clip(xi, self.uL, self.uR)
        


    