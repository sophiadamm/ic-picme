from dataclasses import dataclass, field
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
class PVI:
    """Problema de valor inicial (Cauchy) para uma lei de conservação escalar 1D."""
    lei: Lei
    dado_inicial: Callable[[np.ndarray], np.ndarray] | None = field(default=None, kw_only=True)
    x_lim: tuple[float, float] = field(default=(-2.0, 2.0), kw_only=True)
    bc: str = field(default="edge", kw_only=True)  # "edge" (ordem zero) ou "wrap" (periódica)
    nome: str = field(default="", kw_only=True)
    t_quebra: float | None = field(default=None, kw_only=True)

    def u0(self, x: np.ndarray) -> np.ndarray:
        """Avalia a condição inicial u(x, 0) = u_0(x) nos pontos da malha."""
        if self.dado_inicial is None:
            raise NotImplementedError("Condição inicial 'dado_inicial' não definida.")
        x = np.asarray(x, dtype=float)
        return np.asarray(self.dado_inicial(x), dtype=float)

    def solucao_exata(self, x: np.ndarray, t: float) -> np.ndarray:
        raise NotImplementedError(
            f"Solução exata não implementada para o problema '{self.nome}'."
        )

    def fluxo_fronteira(self) -> tuple[float, float]:
        """Retorna (f(u_esq), f(u_dir)) nas bordas do domínio para balanço de massa."""
        if self.bc == "wrap":
            return 0.0, 0.0
        u_esq = self.u0(np.array([self.x_lim[0]]))[0]
        u_dir = self.u0(np.array([self.x_lim[1]]))[0]
        return float(self.lei.f(u_esq)), float(self.lei.f(u_dir))


@dataclass
class Riemann(PVI):
    """Problema de Riemann para lei de conservação escalar."""
    uL: float
    uR: float
    x0: float = 0.0  # Localização da descontinuidade inicial

    def __post_init__(self):
        if self.dado_inicial is None:
            self.dado_inicial = lambda x: np.where(x < self.x0, self.uL, self.uR)

    def solucao_exata(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.lei.nome != "Burgers":
            raise NotImplementedError("Solução exata de Riemann implementada apenas para Burgers.")

        x = np.asarray(x, dtype=float)
        if t <= 0.0:
            return self.u0(x)

        dx = x - self.x0  # distância ao ponto de descontinuidade

        # Caso 1: Choque (uL > uR)
        if self.uL > self.uR:
            s = 0.5 * (self.uL + self.uR)  # Velocidade de choque - Rankine-Hugoniot
            return np.where(dx < s * t, self.uL, self.uR)

        # Caso 2: Rarefação (uL <= uR)
        xi = dx / t
        return np.clip(xi, self.uL, self.uR)



