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
from leicons.plotagem import (
    configurar_estilo,
    plot_caso_bl,
    plot_painel_refinamento_bl,
    plot_convergencia_bl,
)
from leicons.uteis import (
    resolver,
    calcular_erros,
    calcular_balanco_massa,
    exportar_dados_perfil,
    exportar_resumo_refinamento_bl,
)

# ----------------------------- parâmetros ---------------------------------
MALHAS = [100, 200, 400, 800, 1000]
MALHAS_REFINADAS = [200, 400, 800, 1000]
TF = 0.25
CFL = 0.9
X0 = 0.05

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_2b"))
PASTA_FIG = os.path.join(PASTA_ITEM, "figuras")
PASTA_TAB = os.path.join(PASTA_ITEM, "tabelas")
PASTA_DADOS = os.path.join(PASTA_ITEM, "dados")

injecao = Riemann(
    lei=buckley_leverett,
    uL=1.0,
    uR=0.2,
    x0=X0,
    x_lim=(0.0, 1.0),
    nome="Injeção BL",
)
# ---------------------------------------------------------------------------


def _ordem_par(erro_ant: float, erro_atual: float, n_ant: int, n_atual: int) -> float:
    if erro_ant > 0.0 and erro_atual > 0.0:
        return float(np.log(erro_ant / erro_atual) / np.log(n_atual / n_ant))
    return float("nan")


def executar():
    configurar_estilo()
    print(
        f"=== Executando Exercício 2 — Item (b): Refinamento de Malha em Buckley-Leverett "
        f"(N={MALHAS}, tf={TF}, CFL={CFL}) ==="
    )

    prob = injecao
    linhas_resumo: list[dict] = []
    perfis_refinados: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    anterior: dict[str, tuple[int, dict[str, float]]] = {}

    for N in MALHAS:
        x, u_lf, dx = resolver(lax_friedrichs, prob, N=N, tf=TF, cfl=CFL)
        _, u_qlf, _ = resolver(lax_friedrichs_q, prob, N=N, tf=TF, cfl=CFL)

        for rotulo, u_num in [("LF", u_lf), ("Q-LF", u_qlf)]:
            erros = calcular_erros(prob, x, u_num, tf=TF, dx=dx)
            massa = calcular_balanco_massa(prob, x, u_num, tf=TF, dx=dx)

            if rotulo in anterior:
                n_ant, e_ant = anterior[rotulo]
                p_l1 = _ordem_par(e_ant["L1"], erros["L1"], n_ant, N)
                p_l2 = _ordem_par(e_ant["L2"], erros["L2"], n_ant, N)
                p_linf = _ordem_par(e_ant["Linf"], erros["Linf"], n_ant, N)
            else:
                p_l1 = p_l2 = p_linf = float("nan")

            anterior[rotulo] = (N, erros)
            linhas_resumo.append({
                "caso": prob.nome,
                "tf": TF,
                "metodo": rotulo,
                "N": N,
                "dx": dx,
                **erros,
                "p_L1": p_l1,
                "p_L2": p_l2,
                "p_Linf": p_linf,
                **massa,
            })

        exportar_dados_perfil(
            prob,
            x,
            TF,
            u_lf,
            u_qlf,
            pasta_dados=PASTA_DADOS,
            sufixo=f"_N{N}",
        )

        # Figuras individuais (domínio completo, sem zoom) para as malhas refinadas (N > 100)
        if N in MALHAS_REFINADAS:
            perfis_refinados[N] = (x, u_lf, u_qlf)
            plot_caso_bl(
                prob,
                x,
                u_lf,
                u_qlf,
                tf=TF,
                N=N,
                caminho=os.path.join(PASTA_FIG, f"ex2b_injecao_N{N}"),
            )

    # 1. Painel comparativo 2x2 das malhas refinadas (N = 200, 400, 800, 1000) em domínio completo
    plot_painel_refinamento_bl(
        prob,
        perfis=perfis_refinados,
        malhas_painel=MALHAS_REFINADAS,
        tf=TF,
        caminho=os.path.join(PASTA_FIG, "ex2b_painel_refinamento"),
    )

    # 2. Gráfico log-log de convergência dos erros discretos vs N
    plot_convergencia_bl(
        linhas_resumo,
        malhas=MALHAS,
        caminho=os.path.join(PASTA_FIG, "ex2b_convergencia"),
    )

    # 3. Tabela consolidada em LaTeX e CSV
    exportar_resumo_refinamento_bl(
        linhas_resumo,
        malhas=MALHAS,
        tf=TF,
        cfl=CFL,
        pasta_tab=PASTA_TAB,
        pasta_dados=PASTA_DADOS,
    )

    print(f"\nFiguras salvas em: {PASTA_FIG}")


if __name__ == "__main__":
    executar()

