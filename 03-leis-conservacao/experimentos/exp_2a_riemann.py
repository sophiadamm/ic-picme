import os
import sys

# Garante que o Python encontre 'src' mesmo ao rodar diretamente de 'experimentos/'
DIR_ATUAL = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(DIR_ATUAL, "..", "src")))

import matplotlib
matplotlib.use("Agg")

from leicons.problemas import Riemann, buckley_leverett, envoltoria_convexa_fluxo
from leicons.metodos import lax_friedrichs, lax_friedrichs_q
from leicons.plotagem import configurar_estilo, plot_caso_bl, plot_fluxo_envoltoria_bl
from leicons.uteis import (
    resolver,
    calcular_erros,
    calcular_balanco_massa,
    exportar_dados_perfil,
    exportar_resumo_item_a,
)

# ----------------------------- parâmetros ---------------------------------
TF = 0.25
N_MALHA = 100
CFL = 0.9
X0 = 0.05
ZOOM_XLIM = (0.0, 0.6)

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_2a"))
PASTA_FIG = os.path.join(PASTA_ITEM, "figuras")
PASTA_TAB = os.path.join(PASTA_ITEM, "tabelas")
PASTA_DADOS = os.path.join(PASTA_ITEM, "dados")

# Exercício 2, Item (a) — Buckley-Leverett (M = 2) em [0, 1]: injeção de água
injecao = Riemann(
    lei=buckley_leverett,
    uL=1.0,
    uR=0.2,
    x0=X0,
    x_lim=(0.0, 1.0),
    nome="Injeção BL",
)
# ---------------------------------------------------------------------------


def executar():
    configurar_estilo()
    print(f"=== Executando Exercício 2 — Item (a): Injeção em Buckley-Leverett (N={N_MALHA}, tf={TF}, CFL={CFL}) ===")

    prob = injecao

    # Estado pós-choque S* e velocidade do choque (tangência de Welge)
    env = envoltoria_convexa_fluxo(prob.lei, u_min=prob.uR, u_max=prob.uL)
    print(
        f"S_infl = {env['u_infl']:.6f} | S* = {env['u_estrela']:.6f} | s = {env['vel_choque']:.6f} | "
        f"x_s(tf) = {X0 + env['vel_choque'] * TF:.6f}"
    )

    x, u_lf, dx = resolver(lax_friedrichs, prob, N=N_MALHA, tf=TF, cfl=CFL)
    _, u_qlf, _ = resolver(lax_friedrichs_q, prob, N=N_MALHA, tf=TF, cfl=CFL)

    # 1. Figuras: domínio completo, zoom na onda composta e geometria do fluxo/envoltória
    plot_caso_bl(prob, x, u_lf, u_qlf, tf=TF, N=N_MALHA, caminho=os.path.join(PASTA_FIG, "ex2a_injecao"))
    plot_caso_bl(
        prob, x, u_lf, u_qlf, tf=TF, N=N_MALHA, zoom_xlim=ZOOM_XLIM,
        caminho=os.path.join(PASTA_FIG, "ex2a_injecao_zoom"),
    )
    plot_fluxo_envoltoria_bl(
        prob.lei, env, caminho=os.path.join(PASTA_FIG, "ex2a_fluxo_envoltoria"), uL=prob.uL, uR=prob.uR
    )

    # 2. Exportação dos perfis numéricos e exatos em CSV
    exportar_dados_perfil(prob, x, TF, u_lf, u_qlf, pasta_dados=PASTA_DADOS)

    # 3. Métricas de erro (L1, L2, Linf) e balanço de massa
    linhas_resumo = []
    for rotulo, u_num in [("LF", u_lf), ("Q-LF", u_qlf)]:
        erros = calcular_erros(prob, x, u_num, tf=TF, dx=dx)
        massa = calcular_balanco_massa(prob, x, u_num, tf=TF, dx=dx)
        linhas_resumo.append({"caso": prob.nome, "metodo": rotulo, **erros, **massa})

    # 4. Tabela consolidada em LaTeX e CSV
    exportar_resumo_item_a(
        linhas_resumo,
        N=N_MALHA,
        tf=TF,
        cfl=CFL,
        pasta_tab=PASTA_TAB,
        pasta_dados=PASTA_DADOS,
        nome_base="resumo_bl_item_a",
        descricao="no problema de Riemann de injeção de Buckley--Leverett",
    )

    print(f"\nFiguras salvas em: {PASTA_FIG}")


if __name__ == "__main__":
    executar()

