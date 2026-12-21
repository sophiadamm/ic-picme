import os
import sys

# Garante que o Python encontre 'src' mesmo ao rodar diretamente de 'experimentos/'
DIR_ATUAL = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(DIR_ATUAL, "..", "src")))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from leicons.problemas import Riemann, buckley_leverett
from leicons.metodos import lax_friedrichs, lax_friedrichs_q
from leicons.plotagem import configurar_estilo
from leicons.animacao import animar_evolucao_bl
from leicons.uteis import resolver

# ----------------------------- parâmetros ---------------------------------
N_MALHA = 1000
CFL = 0.9
X0 = 0.05
T_ITEM_A = 0.25   # instante avaliado no Item (a) (pausa intermediária na animação)
TF_MAX = 0.45     # evolução até próximo da extremidade direita (x_s(0.45) ≈ 0.884 < 1)
N_QUADROS = 91    # passo dt_quadro = 0.005 -> inclui t = 0.25 exatamente!
FPS = 15

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_2a"))
PASTA_ANIM = os.path.join(PASTA_ITEM, "animacoes")

injecao = Riemann(
    lei=buckley_leverett,
    uL=1.0,
    uR=0.2,
    x0=X0,
    x_lim=(0.0, 1.0),
    nome="Injeção BL",
)
# ---------------------------------------------------------------------------


def _grade_tempos(tf_max: float, t_destaque: float | None, n_quadros: int) -> np.ndarray:
    """Constrói grade temporal uniforme garantindo a inclusão exata de t_destaque."""
    tempos = np.linspace(0.0, tf_max, n_quadros)
    if t_destaque is not None and 0.0 < t_destaque < tf_max:
        dt_q = tf_max / max(1, n_quadros - 1)
        idx_prox = int(np.argmin(np.abs(tempos - t_destaque)))
        if abs(tempos[idx_prox] - t_destaque) < 0.4 * dt_q:
            tempos[idx_prox] = t_destaque
        else:
            tempos = np.sort(np.append(tempos, t_destaque))
    return tempos


def executar():
    configurar_estilo()
    print(
        f"=== Gerando animação do Exercício 2 — Item (a): Buckley-Leverett "
        f"(N={N_MALHA}, CFL={CFL}, t in [0, {TF_MAX}], quadros={N_QUADROS}, FPS={FPS}) ==="
    )

    tempos = _grade_tempos(TF_MAX, T_ITEM_A, N_QUADROS)
    quadros = []

    for t_inst in tempos:
        t_val = float(t_inst)
        x, u_lf, _ = resolver(lax_friedrichs, injecao, N=N_MALHA, tf=t_val, cfl=CFL)
        _, u_qlf, _ = resolver(lax_friedrichs_q, injecao, N=N_MALHA, tf=t_val, cfl=CFL)
        quadros.append((t_val, x, u_lf, u_qlf))

    caminho_saida = animar_evolucao_bl(
        injecao,
        quadros,
        N=N_MALHA,
        caminho=os.path.join(PASTA_ANIM, "ex2a_injecao_evolucao"),
        t_destaque=T_ITEM_A,
        fps=FPS,
    )
    print(f"\nGIF salvo em: {caminho_saida}")


if __name__ == "__main__":
    executar()

