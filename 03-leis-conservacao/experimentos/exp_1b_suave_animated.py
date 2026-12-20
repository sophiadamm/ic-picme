import os
import sys

# Garante que o Python encontre 'src' mesmo ao rodar diretamente de 'experimentos/'
DIR_ATUAL = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(DIR_ATUAL, "..", "src")))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from leicons.problemas import PVI, burgers
from leicons.metodos import lax_friedrichs, lax_friedrichs_q
from leicons.plotagem import configurar_estilo
from leicons.animacao import animar_evolucao_suave
from leicons.uteis import resolver

# ----------------------------- parâmetros ---------------------------------
N_MALHA = 100
CFL = 0.9
N_QUADROS = 85
FPS = 15

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_1b"))
PASTA_ANIM = os.path.join(PASTA_ITEM, "animacoes")

# Casos do Exercício 1, Item (b) — Dados Iniciais Suaves em [0, 2*pi]
seno = PVI(
    lei=burgers,
    dado_inicial=np.sin,
    x_lim=(0.0, 2.0 * np.pi),
    bc="wrap",
    nome="Seno",
)

exponencial = PVI(
    lei=burgers,
    dado_inicial=lambda x: np.exp(-10.0 * (x - np.pi) ** 2),
    x_lim=(0.0, 2.0 * np.pi),
    bc="edge",
    nome="Exponencial",
)

# Cada elemento é uma tupla (problema, tf_max, nome_arquivo)
CASOS_ANIMACAO = [
    (seno, 3, "ex1b_seno_evolucao"),
    (exponencial, 2, "ex1b_exponencial_evolucao"),
]
# ---------------------------------------------------------------------------


def _grade_tempos(tf_max: float, t_quebra: float | None, n_quadros: int) -> np.ndarray:
    """Constrói malha temporal uniforme garantindo a inclusão exata do instante t_b."""
    tempos = np.linspace(0.0, tf_max, n_quadros)
    if t_quebra is not None and 0.0 < t_quebra < tf_max:
        dt_q = tf_max / max(1, n_quadros - 1)
        idx_prox = int(np.argmin(np.abs(tempos - t_quebra)))
        if abs(tempos[idx_prox] - t_quebra) < 0.4 * dt_q:
            tempos[idx_prox] = t_quebra
        else:
            tempos = np.sort(np.append(tempos, t_quebra))
    return tempos


def executar():
    configurar_estilo()
    print(
        f"=== Gerando animações do Exercício 1 — Item (b) "
        f"(N={N_MALHA}, CFL={CFL}, quadros={N_QUADROS}, FPS={FPS}) ==="
    )

    for prob, tf_max, nome_arq in CASOS_ANIMACAO:
        tempos = _grade_tempos(tf_max, prob.t_quebra, N_QUADROS)
        quadros = []

        tb_txt = f"{prob.t_quebra:.4f}" if prob.t_quebra is not None else "N/A"
        print(f"\n-> Simulando '{prob.nome}' (t in [0, {tf_max}], t_b = {tb_txt})...")

        for t_inst in tempos:
            t_val = float(t_inst)
            x, u_lf, _ = resolver(lax_friedrichs, prob, N=N_MALHA, tf=t_val, cfl=CFL)
            _, u_qlf, _ = resolver(lax_friedrichs_q, prob, N=N_MALHA, tf=t_val, cfl=CFL)
            quadros.append((t_val, x, u_lf, u_qlf))

        caminho_saida = animar_evolucao_suave(
            prob,
            quadros,
            N=N_MALHA,
            caminho=os.path.join(PASTA_ANIM, nome_arq),
            fps=FPS,
        )
        print(f"   GIF salvo em: {caminho_saida}")

    print(f"\nAnimações concluídas em: {PASTA_ANIM}")


if __name__ == "__main__":
    executar()
