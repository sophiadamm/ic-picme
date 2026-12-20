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
from leicons.plotagem import configurar_estilo, plot_caso_suave, plot_evolucao_suave
from leicons.uteis import (
    resolver,
    calcular_erros,
    calcular_balanco_massa,
    exportar_dados_perfil,
    exportar_resumo_item_b,
)

# ----------------------------- parâmetros ---------------------------------
N_MALHA = 100
CFL = 0.9

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_1b"))
PASTA_FIG = os.path.join(PASTA_ITEM, "figuras")
PASTA_TAB = os.path.join(PASTA_ITEM, "tabelas")
PASTA_DADOS = os.path.join(PASTA_ITEM, "dados")

# Casos do Exercício 1, Item (b) — Dados Iniciais Suaves em [0, 2*pi]
# O tempo de quebra (prob.t_quebra) é calculado automaticamente na classe PVI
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

# Cada elemento é uma tupla (problema, tempos_evolucao, zoom_xlim, nome_fig),
# onde tempos_evolucao = (t_pre_quebra, t_quebra, t_decaimento, t_pos_decaimento)
CASOS_ITEM_B = [
    (seno, (0.5, seno.t_quebra, seno.t_decaimento, 3.0), (2.3, 4.0), "ex1b_seno"),
    (exponencial, (0.2, exponencial.t_quebra, exponencial.t_decaimento, 1.0), (2.8, 4.4), "ex1b_exponencial"),
]
# ---------------------------------------------------------------------------


def executar():
    configurar_estilo()
    print(f"=== Executando Exercício 1 — Item (b): Dados Iniciais Suaves (N={N_MALHA}, CFL={CFL}) ===")

    linhas_resumo = []

    for prob, tempos, zoom_xlim, nome_fig in CASOS_ITEM_B:
        instantaneos = []

        for t_inst in tempos:
            x, u_lf, dx = resolver(lax_friedrichs, prob, N=N_MALHA, tf=t_inst, cfl=CFL)
            _, u_qlf, _ = resolver(lax_friedrichs_q, prob, N=N_MALHA, tf=t_inst, cfl=CFL)
            instantaneos.append((t_inst, x, u_lf, u_qlf))

            # Métricas de erro (L1, L2, Linf) e balanço de massa em cada estágio
            for rotulo, u_num in [("LF", u_lf), ("Q-LF", u_qlf)]:
                erros = calcular_erros(prob, x, u_num, tf=t_inst, dx=dx)
                massa = calcular_balanco_massa(prob, x, u_num, tf=t_inst, dx=dx)
                linhas_resumo.append({
                    "caso": prob.nome,
                    "tf": t_inst,
                    "metodo": rotulo,
                    **erros,
                    **massa,
                })

        # 1. Figuras individuais no instante final pós-choque: intervalo completo e zoom
        tf_pos, x_f, u_lf_f, u_qlf_f = instantaneos[-1]
        plot_caso_suave(
            prob,
            x_f,
            u_lf_f,
            u_qlf_f,
            tf=tf_pos,
            N=N_MALHA,
            caminho=os.path.join(PASTA_FIG, nome_fig),
        )
        plot_caso_suave(
            prob,
            x_f,
            u_lf_f,
            u_qlf_f,
            tf=tf_pos,
            N=N_MALHA,
            zoom_xlim=zoom_xlim,
            caminho=os.path.join(PASTA_FIG, f"{nome_fig}_zoom"),
        )

        # 2. Figura de evolução temporal (pré-quebra -> wave breaking -> pós-choque)
        plot_evolucao_suave(
            prob,
            instantaneos,
            N=N_MALHA,
            caminho=os.path.join(PASTA_FIG, f"{nome_fig}_evolucao"),
        )

        # 3. Exportação dos perfis numéricos e exatos pós-choque em CSV
        exportar_dados_perfil(prob, x_f, tf_pos, u_lf_f, u_qlf_f, pasta_dados=PASTA_DADOS)

    # 4. Tabela consolidada em LaTeX e CSV
    exportar_resumo_item_b(
        linhas_resumo,
        N=N_MALHA,
        cfl=CFL,
        pasta_tab=PASTA_TAB,
        pasta_dados=PASTA_DADOS,
    )

    print(f"\nFiguras salvas em: {PASTA_FIG}")


if __name__ == "__main__":
    executar()
