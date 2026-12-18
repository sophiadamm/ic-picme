import os
import sys

# Garante que o Python encontre 'src' mesmo ao rodar diretamente de 'experimentos/'
DIR_ATUAL = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(DIR_ATUAL, "..", "src")))

import matplotlib
matplotlib.use("Agg")

from leicons.problemas import Riemann, burgers
from leicons.metodos import lax_friedrichs, lax_friedrichs_q
from leicons.plotagem import configurar_estilo, plot_caso_riemann
from leicons.uteis import (
    resolver,
    calcular_erros,
    calcular_balanco_massa,
    exportar_dados_perfil,
    exportar_resumo_item_a,
)

# ----------------------------- parâmetros ---------------------------------
TF = 0.4
N_MALHA = 100
CFL = 0.9

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_1a"))
PASTA_FIG = os.path.join(PASTA_ITEM, "figuras")
PASTA_TAB = os.path.join(PASTA_ITEM, "tabelas")
PASTA_DADOS = os.path.join(PASTA_ITEM, "dados")

# Casos padrões do Exercício 1, Item (a) — Burgers em [-2, 2]
rarefacao_transonica = Riemann(lei=burgers, uL=-1.0, uR=1.0, nome="Rarefação Transônica")
choque_puro = Riemann(lei=burgers, uL=1.5, uR=-0.5, nome="Choque Puro")
ponto_sonico = Riemann(lei=burgers, uL=-1.0, uR=0.5, nome="Ponto Sônico")
#rarefacao = Riemann(lei=burgers, uL=0.5, uR=1.5, nome="Rarefação")

# Cada elemento é uma tupla (problema, zoom_xlim, nome_fig)
CASOS_ITEM_A = [
    #(rarefacao, (0, 0.8), "ex1a_rarefacao"),
    (rarefacao_transonica, (-0.8, 0.8), "ex1a_rarefacao_transonica"),
    (choque_puro, (-0.3, 0.7), "ex1a_choque_puro"),
    (ponto_sonico, (-0.8, 0.6), "ex1a_ponto_sonico"),
]
# ---------------------------------------------------------------------------


def executar():
    configurar_estilo()
    print(f"=== Executando Exercício 1 — Item (a): Problemas de Riemann (N={N_MALHA}, tf={TF}, CFL={CFL}) ===")

    linhas_resumo = []

    for prob, zoom_xlim, nome_fig in CASOS_ITEM_A:
        x, u_lf, dx = resolver(lax_friedrichs, prob, N=N_MALHA, tf=TF, cfl=CFL)
        _, u_qlf, _ = resolver(lax_friedrichs_q, prob, N=N_MALHA, tf=TF, cfl=CFL)

        # 1. Figuras individuais: intervalo completo e zoom
        plot_caso_riemann(
            prob,
            x,
            u_lf,
            u_qlf,
            tf=TF,
            N=N_MALHA,
            caminho=os.path.join(PASTA_FIG, nome_fig),
        )
        plot_caso_riemann(
            prob,
            x,
            u_lf,
            u_qlf,
            tf=TF,
            N=N_MALHA,
            zoom_xlim=zoom_xlim,
            caminho=os.path.join(PASTA_FIG, f"{nome_fig}_zoom"),
        )

        # 2. Exportação dos perfis numéricos e exatos em CSV
        exportar_dados_perfil(prob, x, TF, u_lf, u_qlf, pasta_dados=PASTA_DADOS)

        # 3. Métricas de erro (L1, L2, Linf) e balanço de massa
        for rotulo, u_num in [("LF", u_lf), ("Q-LF", u_qlf)]:
            erros = calcular_erros(prob, x, u_num, tf=TF, dx=dx)
            massa = calcular_balanco_massa(prob, x, u_num, tf=TF, dx=dx)
            linhas_resumo.append({
                "caso": prob.nome,
                "metodo": rotulo,
                **erros,
                **massa,
            })

    # 4. Tabela consolidada em LaTeX e CSV
    exportar_resumo_item_a(
        linhas_resumo,
        N=N_MALHA,
        tf=TF,
        cfl=CFL,
        pasta_tab=PASTA_TAB,
        pasta_dados=PASTA_DADOS,
    )

    print(f"\nFiguras salvas em: {PASTA_FIG}")


if __name__ == "__main__":
    executar()

