import os
import sys

# Garante que o Python encontre 'src' mesmo ao rodar diretamente de 'experimentos/'
DIR_ATUAL = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(DIR_ATUAL, "..", "src")))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from leicons.problemas import Riemann, PVI, burgers
from leicons.metodos import lax_friedrichs, lax_friedrichs_q
from leicons.plotagem import (
    configurar_estilo,
    plot_caso_riemann,
    plot_caso_suave,
    plot_painel_refinamento,
    plot_convergencia_refinamento,
)
from leicons.uteis import (
    resolver,
    calcular_erros,
    calcular_balanco_massa,
    exportar_dados_perfil,
    exportar_resumo_item_c,
)

# ----------------------------- parâmetros ---------------------------------
MALHAS = [100, 200, 400, 800, 1000]
MALHAS_PAINEL = (100, 1000)
CFL = 0.9
TF_RIEMANN = 0.4

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_1c"))
PASTA_FIG = os.path.join(PASTA_ITEM, "figuras")
PASTA_TAB = os.path.join(PASTA_ITEM, "tabelas")
PASTA_DADOS = os.path.join(PASTA_ITEM, "dados")

# 3 Problemas de Riemann do Item (a) em [-2, 2] avaliados em t = 0.4
rarefacao_pura = Riemann(lei=burgers, uL=-1.0, uR=1.0, nome="Rarefação Pura")
choque_puro = Riemann(lei=burgers, uL=1.5, uR=-0.5, nome="Choque Puro")
ponto_sonico = Riemann(lei=burgers, uL=-1.0, uR=0.5, nome="Ponto Sônico")

# 2 Problemas com dados suaves do Item (b) em [0, 2*pi] avaliados no instante de quebra t_b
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

# Lista unificada dos 5 experimentos:
# (problema, tf, zoom_xlim fixo entre malhas, título compacto da coluna, prefixo de figura)
CASOS_ITEM_C = [
    (
        rarefacao_pura,
        TF_RIEMANN,
        (-0.8, 0.8),
        "Rarefação Pura\n($u_L=-1,\\, u_R=1,\\, t=0.4$)",
        "ex1c_rarefacao_pura",
    ),
    (
        choque_puro,
        TF_RIEMANN,
        (-0.2, 0.6),
        "Choque Puro\n($u_L=1.5,\\, u_R=-0.5,\\, t=0.4$)",
        "ex1c_choque_puro",
    ),
    (
        ponto_sonico,
        TF_RIEMANN,
        (-0.7, 0.5),
        "Ponto Sônico\n($u_L=-1,\\, u_R=0.5,\\, t=0.4$)",
        "ex1c_ponto_sonico",
    ),
    (
        seno,
        float(seno.t_quebra),
        (2.3, 4.0),
        "Seno\n($t = t_b = 1.0$)",
        "ex1c_seno",
    ),
    (
        exponencial,
        float(exponencial.t_quebra),
        (2.7, 4.1),
        f"Exponencial\n($t = t_b \\approx {exponencial.t_quebra:.3f}$)",
        "ex1c_exponencial",
    ),
]
# ---------------------------------------------------------------------------


def _ordem_par(erro_ant: float, erro_atual: float, n_ant: int, n_atual: int) -> float:
    if erro_ant > 0.0 and erro_atual > 0.0:
        return float(np.log(erro_ant / erro_atual) / np.log(n_atual / n_ant))
    return float("nan")


def executar():
    configurar_estilo()
    print(
        f"=== Executando Exercício 1 — Item (c): Estudo de Refinamento de Malha "
        f"(N={MALHAS}, CFL={CFL}) ==="
    )

    linhas_resumo: list[dict] = []
    colunas_painel: list[dict] = []

    for prob, tf, zoom_xlim, titulo_curto, prefixo_fig in CASOS_ITEM_C:
        eh_riemann = isinstance(prob, Riemann)
        perfis_painel: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        anterior: dict[str, tuple[int, dict[str, float]]] = {}

        for N in MALHAS:
            x, u_lf, dx = resolver(lax_friedrichs, prob, N=N, tf=tf, cfl=CFL)
            _, u_qlf, _ = resolver(lax_friedrichs_q, prob, N=N, tf=tf, cfl=CFL)

            for rotulo, u_num in [("LF", u_lf), ("Q-LF", u_qlf)]:
                erros = calcular_erros(prob, x, u_num, tf=tf, dx=dx)
                massa = calcular_balanco_massa(prob, x, u_num, tf=tf, dx=dx)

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
                    "tf": tf,
                    "metodo": rotulo,
                    "N": N,
                    "dx": dx,
                    **erros,
                    "p_L1": p_l1,
                    "p_L2": p_l2,
                    "p_Linf": p_linf,
                    **massa,
                })

            if N in MALHAS_PAINEL:
                perfis_painel[N] = (x, u_lf, u_qlf)
                caminho_zoom = os.path.join(PASTA_FIG, f"{prefixo_fig}_N{N}_zoom")
                if eh_riemann:
                    plot_caso_riemann(
                        prob,
                        x,
                        u_lf,
                        u_qlf,
                        tf=tf,
                        N=N,
                        zoom_xlim=zoom_xlim,
                        caminho=caminho_zoom,
                    )
                else:
                    plot_caso_suave(
                        prob,
                        x,
                        u_lf,
                        u_qlf,
                        tf=tf,
                        N=N,
                        zoom_xlim=zoom_xlim,
                        caminho=caminho_zoom,
                    )
                exportar_dados_perfil(
                    prob,
                    x,
                    tf,
                    u_lf,
                    u_qlf,
                    pasta_dados=PASTA_DADOS,
                    sufixo=f"_N{N}",
                )

        colunas_painel.append({
            "prob": prob,
            "tf": tf,
            "zoom_xlim": zoom_xlim,
            "titulo_curto": titulo_curto,
            "perfis": perfis_painel,
        })

    # 1. Painel comparativo 2x5 (5 experimentos: N=100 em cima, N=1000 em baixo, mesmo zoom por problema)
    plot_painel_refinamento(
        colunas_painel,
        malhas_painel=MALHAS_PAINEL,
        caminho=os.path.join(PASTA_FIG, "ex1c_painel_refinamento"),
    )

    # 2. Gráfico log-log de convergência dos erros discretos vs N
    ordem_casos = [
        (prob.nome, titulo_curto.replace("\n", " "))
        for prob, _, _, titulo_curto, _ in CASOS_ITEM_C
    ]
    plot_convergencia_refinamento(
        linhas_resumo,
        ordem_casos=ordem_casos,
        malhas=MALHAS,
        caminho=os.path.join(PASTA_FIG, "ex1c_convergencia"),
    )

    # 3. Tabela consolidada em LaTeX e CSV
    exportar_resumo_item_c(
        linhas_resumo,
        malhas=MALHAS,
        cfl=CFL,
        pasta_tab=PASTA_TAB,
        pasta_dados=PASTA_DADOS,
    )

    print(f"\nFiguras salvas em: {PASTA_FIG}")


if __name__ == "__main__":
    executar()

