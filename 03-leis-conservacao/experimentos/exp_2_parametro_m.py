import os
import sys

# Garante que o Python encontre 'src' mesmo ao rodar diretamente de 'experimentos/'
DIR_ATUAL = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(DIR_ATUAL, "..", "src")))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from leicons.problemas import Riemann, criar_buckley_leverett, envoltoria_convexa_fluxo
from leicons.metodos import lax_friedrichs, lax_friedrichs_q
from leicons.plotagem import (
    configurar_estilo,
    plot_fluxos_regimes_m,
    plot_painel_perfis_m,
    plot_erros_convergencia_m,
)
from leicons.uteis import (
    resolver,
    calcular_erros,
    calcular_balanco_massa,
    exportar_dados_perfil,
    exportar_tabelas_parametro_m,
)

# ----------------------------- parâmetros ---------------------------------
VALORES_M = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
M_CRIT = 112.0 / 13.0  # limiar exato para S_R = 0.2: S_infl(M_crit) = S_R = 0.2
VALORES_M_FISICO = [0.25, 0.5, 1.0, 2.0, 5.0, M_CRIT, 10.0]

MALHAS = [100, 200, 400, 800, 1000]
N_PAINEL = 400
TF = 0.25
CFL = 0.9
X0 = 0.05
SL = 1.0
SR = 0.2

PASTA_ITEM = os.path.abspath(os.path.join(DIR_ATUAL, "..", "resultados", "item_2m"))
PASTA_FIG = os.path.join(PASTA_ITEM, "figuras")
PASTA_TAB = os.path.join(PASTA_ITEM, "tabelas")
PASTA_DADOS = os.path.join(PASTA_ITEM, "dados")
# ---------------------------------------------------------------------------


def _rotulo_regime(M: float) -> tuple[str, str]:
    if np.isclose(M, M_CRIT, atol=1e-4):
        return ("limiar_critico", "Limiar crítico ($S^* = S_R$)")
    if M < 1.0 - 1e-9:
        return ("composta_favoravel", "Composta (quase-pistão)")
    if np.isclose(M, 1.0):
        return ("composta_simetrica", "Composta ($\\mu_o = \\mu_w$)")
    if M < M_CRIT:
        return ("composta_desfavoravel", "Composta (canalização)")
    return ("rarefacao_pura", "Rarefação pura ($S_{\\mathrm{infl}} < S_R$)")


def executar():
    configurar_estilo()
    print(
        f"=== Executando Estudo do Parâmetro M em Buckley-Leverett "
        f"(M={VALORES_M}, N={MALHAS}, tf={TF}, CFL={CFL}) ==="
    )

    # 1. Levantamento das grandezas físicas e cinemáticas exatas
    linhas_fisicas: list[dict] = []
    for M in VALORES_M_FISICO:
        lei = criar_buckley_leverett(mu_w=1.0, mu_o=M)
        env01 = envoltoria_convexa_fluxo(lei, u_min=0.0, u_max=1.0, n_pontos=4000)
        env = envoltoria_convexa_fluxo(lei, u_min=SR, u_max=SL, n_pontos=4000)

        fR = float(lei.f(np.array([SR]))[0])
        dfR = float(lei.df(np.array([SR]))[0])
        ust = float(env["u_estrela"]) if env["u_estrela"] is not None else SR
        s = float(env["vel_choque"]) if env["vel_choque"] is not None else dfR
        fst = float(lei.f(np.array([ust]))[0])
        amax = float(np.max(lei.df(np.linspace(SR, SL, 4001))))

        xs_tf = X0 + s * TF
        t_bt = (1.0 - X0) / s
        rf_bt = (1.0 - fR) / (s * (1.0 - SR))
        regime_csv, regime_tex = _rotulo_regime(M)

        linhas_fisicas.append({
            "M": M,
            "regime": regime_csv,
            "regime_tex": regime_tex,
            "S_infl": float(env01["u_infl"]),
            "S_estrela": ust,
            "salto": max(0.0, ust - SR),
            "f_SR": fR,
            "f_Sestrela": fst,
            "s": s,
            "xs_tf": xs_tf,
            "t_bt": t_bt,
            "rf_bt": rf_bt,
            "amax": amax,
        })
        print(
            f"M={M:6.3f} | S_infl={env01['u_infl']:.3f} | S*={ust:.3f} | "
            f"s={s:.3f} | xs(0.25)={xs_tf:.3f} | t_bt={t_bt:.3f} | RF_bt={100*rf_bt:5.1f}%"
        )

    # 2. Simulações numéricas (LF e Q-LF) variando M e a malha N
    casos_painel: list[dict] = []
    linhas_refinamento: list[dict] = []

    for M in VALORES_M:
        lei = criar_buckley_leverett(mu_w=1.0, mu_o=M)
        sufixo_m = f"M{str(M).replace('.', 'p')}"
        prob = Riemann(
            lei=lei,
            uL=SL,
            uR=SR,
            x0=X0,
            x_lim=(0.0, 1.0),
            nome=f"Injeção BL ({sufixo_m})",
        )

        for N in MALHAS:
            x, u_lf, dx = resolver(lax_friedrichs, prob, N=N, tf=TF, cfl=CFL)
            _, u_qlf, _ = resolver(lax_friedrichs_q, prob, N=N, tf=TF, cfl=CFL)

            for rotulo, u_num in [("LF", u_lf), ("Q-LF", u_qlf)]:
                erros = calcular_erros(prob, x, u_num, tf=TF, dx=dx)
                massa = calcular_balanco_massa(prob, x, u_num, tf=TF, dx=dx)
                linhas_refinamento.append({
                    "M": M,
                    "metodo": rotulo,
                    "N": N,
                    "dx": dx,
                    "Sw_contorno": float(u_num[0]),
                    **erros,
                    **massa,
                })

            if N == N_PAINEL:
                casos_painel.append({"M": M, "prob": prob, "x": x, "u_lf": u_lf, "u_qlf": u_qlf})
                exportar_dados_perfil(
                    prob, x, TF, u_lf, u_qlf, pasta_dados=PASTA_DADOS, sufixo=f"_N{N}"
                )

    # 3. Figuras do estudo paramétrico
    plot_fluxos_regimes_m(
        VALORES_M,
        caminho=os.path.join(PASTA_FIG, "ex2m_fluxos_regimes"),
        uL=SL,
        uR=SR,
        m_crit=M_CRIT,
    )
    plot_painel_perfis_m(
        casos_painel,
        N=N_PAINEL,
        tf=TF,
        caminho=os.path.join(PASTA_FIG, "ex2m_painel_perfis"),
    )
    plot_erros_convergencia_m(
        linhas_refinamento,
        valores_m=VALORES_M,
        malhas=MALHAS,
        caminho=os.path.join(PASTA_FIG, "ex2m_erros_convergencia"),
        m_crit=M_CRIT,
    )

    # 4. Tabelas consolidadas (LaTeX e CSV)
    exportar_tabelas_parametro_m(
        linhas_fisicas,
        linhas_refinamento,
        valores_m=VALORES_M,
        malhas=MALHAS,
        tf=TF,
        cfl=CFL,
        pasta_tab=PASTA_TAB,
        pasta_dados=PASTA_DADOS,
    )

    print(f"\nFiguras salvas em: {PASTA_FIG}")
    print(f"Tabelas salvas em: {PASTA_TAB}")


if __name__ == "__main__":
    executar()

