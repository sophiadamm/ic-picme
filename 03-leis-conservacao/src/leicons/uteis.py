import os
import unicodedata
import numpy as np


def _slug(texto: str) -> str:
    norm = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    return norm.lower().replace(" ", "_").replace("-", "_")


def resolver(metodo, prob, N: int, tf: float, cfl: float = 0.9):
    """Executa o esquema numérico e devolve (x, u, dx)."""
    return metodo(prob, N=N, tf=tf, cfl=cfl)


def calcular_erros(prob, x: np.ndarray, u: np.ndarray, tf: float, dx: float) -> dict[str, float]:
    """Calcula normas discretas L1, L2 e Linf em relação à solução exata."""
    u_ex = prob.solucao_exata(x, tf)
    diff = np.abs(u - u_ex)
    return {
        "L1": float(np.sum(diff) * dx),
        "L2": float(np.sqrt(np.sum(diff**2) * dx)),
        "Linf": float(np.max(diff)),
    }


def calcular_balanco_massa(prob, x: np.ndarray, u: np.ndarray, tf: float, dx: float) -> dict[str, float]:
    """Avalia a conservação discreta de massa frente ao balanço exato pelas bordas."""
    u0 = prob.u0(x)
    massa_inicial = float(np.sum(u0) * dx)
    massa_final = float(np.sum(u) * dx)
    # Enquanto as ondas não alteram os estados nas bordas, o fluxo líquido é (f_esq - f_dir) * tf
    f_esq, f_dir = prob.fluxo_fronteira()
    massa_esperada = massa_inicial + (f_esq - f_dir) * tf
    return {
        "massa_inicial": massa_inicial,
        "massa_final": massa_final,
        "massa_esperada": massa_esperada,
        "erro_massa": abs(massa_final - massa_esperada),
    }


def exportar_dados_perfil(
    prob,
    x: np.ndarray,
    tf: float,
    u_lf: np.ndarray,
    u_qlf: np.ndarray,
    pasta_dados: str,
    sufixo: str = "",
):
    """Salva os perfis espaciais (inicial, exato, LF e Q-LF) em CSV."""
    os.makedirs(pasta_dados, exist_ok=True)
    caminho = os.path.join(pasta_dados, f"perfil_{_slug(prob.nome)}{sufixo}.csv")
    u0 = prob.u0(x)
    u_ex = prob.solucao_exata(x, tf)
    dados = np.column_stack([x, u0, u_ex, u_lf, u_qlf])
    cabecalho = "x,u0,u_exata,u_lf,u_qlf"
    np.savetxt(caminho, dados, delimiter=",", header=cabecalho, comments="", fmt="%.10f")


def exportar_resumo_item_a(
    linhas: list[dict],
    N: int,
    tf: float,
    cfl: float,
    pasta_tab: str,
    pasta_dados: str,
    nome_base: str = "resumo_riemann_item_a",
    descricao: str = "nos problemas de Riemann de Burgers",
):
    """Imprime no console e exporta tabela resumo (CSV e LaTeX) dos problemas de Riemann."""
    os.makedirs(pasta_tab, exist_ok=True)
    os.makedirs(pasta_dados, exist_ok=True)

    print(f"\n--- Resumo Item (a) | N = {N}, tf = {tf}, CFL = {cfl} ---")
    print(
        f"{'Caso':<16} | {'Método':<8} | {'Erro L1':>10} | "
        f"{'Erro L2':>10} | {'Erro Linf':>10} | {'|ΔMassa|':>10}"
    )
    print("-" * 79)
    for r in linhas:
        print(
            f"{r['caso']:<16} | {r['metodo']:<8} | "
            f"{r['L1']:>10.3e} | {r['L2']:>10.3e} | {r['Linf']:>10.3e} | {r['erro_massa']:>10.3e}"
        )

    caminho_csv = os.path.join(pasta_dados, f"{nome_base}.csv")
    with open(caminho_csv, "w", encoding="utf-8") as f:
        f.write("caso,metodo,N,tf,cfl,L1,L2,Linf,massa_final,massa_esperada,erro_massa\n")
        for r in linhas:
            f.write(
                f"{r['caso']},{r['metodo']},{N},{tf},{cfl},"
                f"{r['L1']:.8e},{r['L2']:.8e},{r['Linf']:.8e},"
                f"{r['massa_final']:.10f},{r['massa_esperada']:.10f},{r['erro_massa']:.8e}\n"
            )

    def _fmt_pt(val: float, fmt: str = ".3g") -> str:
        return format(val, fmt).replace(".", "{,}")

    rotulos_caso = {
        "Rarefação Transônica": "Rarefação Pura $(-1{,}0;\\, 1{,}0)$",
        "Rarefação Pura": "Rarefação Pura $(-1{,}0;\\, 1{,}0)$",
        "Choque Puro": "Choque Puro $(1{,}5;\\, -0{,}5)$",
        "Ponto Sônico": "Ponto Sônico $(-1{,}0;\\, 0{,}5)$",
        "Injeção BL": "Injeção BL ($M = 2{,}0$)",
    }

    caminho_tex = os.path.join(pasta_tab, f"{nome_base}.tex")
    with open(caminho_tex, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("    \\centering\n")
        f.write("    \\footnotesize\n")
        f.write("    \\begin{tabular}{llcccc}\n")
        f.write("        \\toprule\n")
        col_caso = "Caso $(u_L;\\, u_R)$" if nome_base == "resumo_riemann_item_a" else "Caso"
        f.write(f"        {col_caso} & Esquema & Erro $L^1$ & Erro $L^2$ & Erro $L^\\infty$ & $|\\Delta M|$ \\\\\n")
        f.write("        \\midrule\n")
        for r in linhas:
            nome_c = rotulos_caso.get(r["caso"], r["caso"])
            f.write(
                f"        {nome_c} & {r['metodo']} & "
                f"{r['L1']:.3e} & {r['L2']:.3e} & {r['Linf']:.3e} & {r['erro_massa']:.2e} \\\\\n"
            )
        f.write("        \\bottomrule\n")
        f.write("    \\end{tabular}\n")
        f.write(
            f"    \\caption{{Erros discretos e conservação de massa {descricao} "
            f"($N = {N}$, $t = {_fmt_pt(tf, 'g')}$, $\\mathrm{{CFL}} = {_fmt_pt(cfl, 'g')}$).}}\n"
        )
        f.write(f"    \\label{{tab:{nome_base}}}\n")
        f.write("\\end{table}\n")


def exportar_resumo_item_b(linhas: list[dict], N: int, cfl: float, pasta_tab: str, pasta_dados: str):
    """Imprime no console e exporta tabela resumo (CSV e LaTeX) dos problemas suaves."""
    os.makedirs(pasta_tab, exist_ok=True)
    os.makedirs(pasta_dados, exist_ok=True)

    print(f"\n--- Resumo Item (b) | N = {N}, CFL = {cfl} ---")
    print(
        f"{'Caso':<16} | {'t':>6} | {'Método':<8} | {'Erro L1':>10} | "
        f"{'Erro L2':>10} | {'Erro Linf':>10} | {'|ΔMassa|':>10}"
    )
    print("-" * 88)
    for r in linhas:
        print(
            f"{r['caso']:<16} | {r['tf']:>6.3f} | {r['metodo']:<8} | "
            f"{r['L1']:>10.3e} | {r['L2']:>10.3e} | {r['Linf']:>10.3e} | {r['erro_massa']:>10.3e}"
        )

    caminho_csv = os.path.join(pasta_dados, "resumo_suave_item_b.csv")
    with open(caminho_csv, "w", encoding="utf-8") as f:
        f.write("caso,tf,metodo,N,cfl,L1,L2,Linf,massa_final,massa_esperada,erro_massa\n")
        for r in linhas:
            f.write(
                f"{r['caso']},{r['tf']:.6f},{r['metodo']},{N},{cfl},"
                f"{r['L1']:.8e},{r['L2']:.8e},{r['Linf']:.8e},"
                f"{r['massa_final']:.10f},{r['massa_esperada']:.10f},{r['erro_massa']:.8e}\n"
            )

    fases_nomes = ["Pré-quebra", "Quebra ($T_b$)", "Limite ($t_d$)", "Pós-decaimento"]
    casos_ordem: list[str] = []
    for r in linhas:
        if r["caso"] not in casos_ordem:
            casos_ordem.append(r["caso"])

    caminho_tex = os.path.join(pasta_tab, "resumo_suave_item_b.tex")
    with open(caminho_tex, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("    \\centering\n")
        f.write("    \\footnotesize\n")
        f.write("    \\begin{tabular}{llclcccc}\n")
        f.write("        \\toprule\n")
        f.write(
            "        Caso & Fase & $t$ & Esquema & Erro $L^1$ & Erro $L^2$ & "
            "Erro $L^\\infty$ & $|\\Delta M|$ \\\\\n"
        )
        f.write("        \\midrule\n")
        for idx_c, nome_c in enumerate(casos_ordem):
            sub = [r for r in linhas if r["caso"] == nome_c]
            tempos_c = []
            for r in sub:
                if not any(np.isclose(r["tf"], t0) for t0 in tempos_c):
                    tempos_c.append(r["tf"])
            for r in sub:
                k_f = next((i for i, t0 in enumerate(tempos_c) if np.isclose(r["tf"], t0)), 0)
                fase_str = fases_nomes[k_f] if k_f < len(fases_nomes) else "---"
                t_str = f"{r['tf']:.3g}".replace(".", "{,}")
                if t_str == "1":
                    t_str = "1{,}0"
                elif t_str == "3":
                    t_str = "3{,}0"
                f.write(
                    f"        {r['caso']} & {fase_str} & ${t_str}$ & {r['metodo']} & "
                    f"{r['L1']:.3e} & {r['L2']:.3e} & {r['Linf']:.3e} & {r['erro_massa']:.2e} \\\\\n"
                )
            if idx_c < len(casos_ordem) - 1:
                f.write("        \\midrule\n")
        f.write("        \\bottomrule\n")
        f.write("    \\end{tabular}\n")
        cfl_pt = f"{cfl:g}".replace(".", "{,}")
        f.write(
            f"    \\caption{{Erros discretos e conservação de massa nas quatro fases de dados iniciais suaves em Burgers "
            f"($N = {N}$, $\\mathrm{{CFL}} = {cfl_pt}$).}}\n"
        )
        f.write("    \\label{tab:resumo_suave_item_b}\n")
        f.write("\\end{table}\n")


def calcular_ordem_global(ns: list[int] | np.ndarray, erros: list[float] | np.ndarray) -> float:
    """Ajusta por mínimos quadrados a ordem empírica global p em E(N) ~ C * N^{-p}."""
    ns_arr = np.asarray(ns, dtype=float)
    err_arr = np.asarray(erros, dtype=float)
    if ns_arr.size < 2 or np.any(err_arr <= 0.0):
        return float("nan")
    coef = np.polyfit(np.log(ns_arr), np.log(err_arr), 1)
    return float(-coef[0])


def exportar_resumo_item_c(
    linhas: list[dict],
    malhas: list[int],
    cfl: float,
    pasta_tab: str,
    pasta_dados: str,
):
    """Imprime no console e exporta tabela resumo (CSV e LaTeX) do estudo de refinamento de malha."""
    os.makedirs(pasta_tab, exist_ok=True)
    os.makedirs(pasta_dados, exist_ok=True)

    print(f"\n--- Resumo Item (c) | Malhas N = {malhas}, CFL = {cfl} ---")
    print(
        f"{'Caso':<16} | {'t':>5} | {'Método':<6} | {'N':>4} | "
        f"{'Erro L1':>10} | {'p_L1':>5} | {'Erro L2':>10} | {'p_L2':>5} | "
        f"{'Erro Linf':>10} | {'p_Linf':>6} | {'|ΔM|':>9}"
    )
    print("-" * 112)
    for r in linhas:
        p1_str = f"{r['p_L1']:5.2f}" if np.isfinite(r["p_L1"]) else "  ---"
        p2_str = f"{r['p_L2']:5.2f}" if np.isfinite(r["p_L2"]) else "  ---"
        pi_str = f"{r['p_Linf']:6.2f}" if np.isfinite(r["p_Linf"]) else "   ---"
        print(
            f"{r['caso']:<16} | {r['tf']:>5.3g} | {r['metodo']:<6} | {r['N']:>4d} | "
            f"{r['L1']:>10.3e} | {p1_str} | {r['L2']:>10.3e} | {p2_str} | "
            f"{r['Linf']:>10.3e} | {pi_str} | {r['erro_massa']:>9.2e}"
        )

    caminho_csv = os.path.join(pasta_dados, "resumo_refinamento_item_c.csv")
    with open(caminho_csv, "w", encoding="utf-8") as f:
        f.write(
            "caso,tf,metodo,N,dx,cfl,L1,p_L1,L2,p_L2,Linf,p_Linf,"
            "massa_final,massa_esperada,erro_massa\n"
        )
        for r in linhas:
            p1_csv = f"{r['p_L1']:.6f}" if np.isfinite(r["p_L1"]) else ""
            p2_csv = f"{r['p_L2']:.6f}" if np.isfinite(r["p_L2"]) else ""
            pi_csv = f"{r['p_Linf']:.6f}" if np.isfinite(r["p_Linf"]) else ""
            f.write(
                f"{r['caso']},{r['tf']:.6f},{r['metodo']},{r['N']},{r['dx']:.8e},{cfl},"
                f"{r['L1']:.8e},{p1_csv},{r['L2']:.8e},{p2_csv},{r['Linf']:.8e},{pi_csv},"
                f"{r['massa_final']:.10f},{r['massa_esperada']:.10f},{r['erro_massa']:.8e}\n"
            )

    # Organiza casos na ordem em que aparecem em `linhas`
    casos_vistos: list[tuple[str, float]] = []
    for r in linhas:
        chave = (r["caso"], r["tf"])
        if chave not in casos_vistos:
            casos_vistos.append(chave)

    def _fmt_p(val: float) -> str:
        if not np.isfinite(val):
            return "---"
        if abs(val) < 0.005:
            val = 0.0
        s = f"{val:.2f}".replace(".", "{,}")
        return f"${s}$"

    def _fmt_pb(val: float) -> str:
        if not np.isfinite(val):
            return "---"
        if abs(val) < 0.005:
            val = 0.0
        s = f"{val:.2f}".replace(".", "{,}")
        return f"$\\mathbf{{{s}}}$"

    caminho_tex = os.path.join(pasta_tab, "resumo_refinamento_item_c.tex")
    with open(caminho_tex, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("    \\centering\n")
        f.write("    \\scriptsize\n")
        f.write("    \\setlength{\\tabcolsep}{3.4pt}\n")
        f.write("    \\renewcommand{\\arraystretch}{1.06}\n")
        f.write("    \\begin{tabular}{p{2.15cm}rcccccccc c}\n")
        f.write("        \\toprule\n")
        f.write(
            "        & & \\multicolumn{4}{c}{Lax--Friedrichs (LF)} "
            "& \\multicolumn{4}{c}{Q-Forma (Q-LF)} & \\\\\n"
        )
        f.write("        \\cmidrule(lr){3-6} \\cmidrule(lr){7-10}\n")
        f.write(
            "        Caso ($t$) & $N$ & $L^1$ & $p_{L^1}$ & $L^2$ & $L^\\infty$ "
            "& $L^1$ & $p_{L^1}$ & $L^2$ & $L^\\infty$ & $|\\Delta M|_{\\max}$ \\\\\n"
        )
        f.write("        \\midrule\n")

        for idx_c, (nome_caso, tf_caso) in enumerate(casos_vistos):
            reg_lf = {
                r["N"]: r
                for r in linhas
                if r["caso"] == nome_caso and np.isclose(r["tf"], tf_caso) and r["metodo"] == "LF"
            }
            reg_qlf = {
                r["N"]: r
                for r in linhas
                if r["caso"] == nome_caso and np.isclose(r["tf"], tf_caso) and r["metodo"] == "Q-LF"
            }

            tf_pt = f"{tf_caso:.3g}".replace(".", "{,}")
            if tf_pt == "1":
                tf_pt = "1{,}0"
            rotulo_caso = f"\\shortstack[l]{{{nome_caso}\\\\($t={tf_pt}$)}}"
            n_linhas_bloco = len(malhas) + 1

            for k_m, N in enumerate(malhas):
                rl = reg_lf[N]
                rq = reg_qlf[N]
                dm_max = max(rl["erro_massa"], rq["erro_massa"])
                col_caso = f"\\multirow{{{n_linhas_bloco}}}{{*}}{{{rotulo_caso}}}" if k_m == 0 else ""

                f.write(
                    f"        {col_caso} & {N} "
                    f"& {rl['L1']:.2e} & {_fmt_p(rl['p_L1'])} & {rl['L2']:.2e} & {rl['Linf']:.2e} "
                    f"& {rq['L1']:.2e} & {_fmt_p(rq['p_L1'])} & {rq['L2']:.2e} & {rq['Linf']:.2e} "
                    f"& {dm_max:.1e} \\\\\n"
                )

            # Linha síntese com ordem empírica global ajustada por mínimos quadrados nas três normas
            ns_ord = [N for N in malhas]
            p1_lf = calcular_ordem_global(ns_ord, [reg_lf[N]["L1"] for N in ns_ord])
            p2_lf = calcular_ordem_global(ns_ord, [reg_lf[N]["L2"] for N in ns_ord])
            pi_lf = calcular_ordem_global(ns_ord, [reg_lf[N]["Linf"] for N in ns_ord])
            p1_q = calcular_ordem_global(ns_ord, [reg_qlf[N]["L1"] for N in ns_ord])
            p2_q = calcular_ordem_global(ns_ord, [reg_qlf[N]["L2"] for N in ns_ord])
            pi_q = calcular_ordem_global(ns_ord, [reg_qlf[N]["Linf"] for N in ns_ord])

            f.write(
                f"        & $\\bar{{p}}$ "
                f"& \\multicolumn{{2}}{{c}}{{{_fmt_pb(p1_lf)}}} "
                f"& {_fmt_pb(p2_lf)} & {_fmt_pb(pi_lf)} "
                f"& \\multicolumn{{2}}{{c}}{{{_fmt_pb(p1_q)}}} "
                f"& {_fmt_pb(p2_q)} & {_fmt_pb(pi_q)} & --- \\\\\n"
            )

            if idx_c < len(casos_vistos) - 1:
                f.write("        \\midrule\n")

        f.write("        \\bottomrule\n")
        f.write("    \\end{tabular}\n")
        malhas_tex = ", ".join(str(n) for n in malhas)
        cfl_pt = f"{cfl:g}".replace(".", "{,}")
        f.write(
            f"    \\caption{{Estudo de refinamento de malha ($N \\in \\{{{malhas_tex}\\}}$, "
            f"$\\mathrm{{CFL}} = {cfl_pt}$): erros discretos, ordem local $p_{{L^1}}$, "
            f"ordem empírica global $\\bar{{p}}$ (ajuste log-log em $L^1$, $L^2$ e $L^\\infty$) "
            f"e conservação de massa $|\\Delta M|_{{\\max}} = \\max(|\\Delta M|_{{\\mathrm{{LF}}}}, "
            f"|\\Delta M|_{{\\mathrm{{Q\\text{{-}}LF}}}})$.}}\n"
        )
        f.write("    \\label{tab:resumo_refinamento_item_c}\n")
        f.write("\\end{table}\n")


def exportar_resumo_refinamento_bl(
    linhas: list[dict],
    malhas: list[int],
    tf: float,
    cfl: float,
    pasta_tab: str,
    pasta_dados: str,
):
    """Imprime no console e exporta tabela resumo (CSV e LaTeX) do refinamento de malha em Buckley-Leverett."""
    os.makedirs(pasta_tab, exist_ok=True)
    os.makedirs(pasta_dados, exist_ok=True)

    print(f"\n--- Resumo Exercício 2 — Item (b) | Malhas N = {malhas}, tf = {tf}, CFL = {cfl} ---")
    print(
        f"{'Método':<6} | {'N':>4} | {'Erro L1':>10} | {'p_L1':>5} | "
        f"{'Erro L2':>10} | {'p_L2':>5} | {'Erro Linf':>10} | {'p_Linf':>6} | {'|ΔM|':>9}"
    )
    print("-" * 92)
    for r in linhas:
        p1_str = f"{r['p_L1']:5.2f}" if np.isfinite(r["p_L1"]) else "  ---"
        p2_str = f"{r['p_L2']:5.2f}" if np.isfinite(r["p_L2"]) else "  ---"
        pi_str = f"{r['p_Linf']:6.2f}" if np.isfinite(r["p_Linf"]) else "   ---"
        print(
            f"{r['metodo']:<6} | {r['N']:>4d} | "
            f"{r['L1']:>10.3e} | {p1_str} | {r['L2']:>10.3e} | {p2_str} | "
            f"{r['Linf']:>10.3e} | {pi_str} | {r['erro_massa']:>9.2e}"
        )

    caminho_csv = os.path.join(pasta_dados, "resumo_refinamento_bl_item_b.csv")
    with open(caminho_csv, "w", encoding="utf-8") as f:
        f.write(
            "caso,tf,metodo,N,dx,cfl,L1,p_L1,L2,p_L2,Linf,p_Linf,"
            "massa_final,massa_esperada,erro_massa\n"
        )
        for r in linhas:
            p1_csv = f"{r['p_L1']:.6f}" if np.isfinite(r["p_L1"]) else ""
            p2_csv = f"{r['p_L2']:.6f}" if np.isfinite(r["p_L2"]) else ""
            pi_csv = f"{r['p_Linf']:.6f}" if np.isfinite(r["p_Linf"]) else ""
            f.write(
                f"{r['caso']},{r['tf']:.6f},{r['metodo']},{r['N']},{r['dx']:.8e},{cfl},"
                f"{r['L1']:.8e},{p1_csv},{r['L2']:.8e},{p2_csv},{r['Linf']:.8e},{pi_csv},"
                f"{r['massa_final']:.10f},{r['massa_esperada']:.10f},{r['erro_massa']:.8e}\n"
            )

    def _fmt_p(val: float) -> str:
        if not np.isfinite(val):
            return "---"
        if abs(val) < 0.005:
            val = 0.0
        return f"{val:.2f}"

    reg_lf = {r["N"]: r for r in linhas if r["metodo"] == "LF"}
    reg_qlf = {r["N"]: r for r in linhas if r["metodo"] == "Q-LF"}

    ns_ord = [N for N in malhas]
    p1_lf = calcular_ordem_global(ns_ord, [reg_lf[N]["L1"] for N in ns_ord])
    p2_lf = calcular_ordem_global(ns_ord, [reg_lf[N]["L2"] for N in ns_ord])
    pi_lf = calcular_ordem_global(ns_ord, [reg_lf[N]["Linf"] for N in ns_ord])
    p1_q = calcular_ordem_global(ns_ord, [reg_qlf[N]["L1"] for N in ns_ord])
    p2_q = calcular_ordem_global(ns_ord, [reg_qlf[N]["L2"] for N in ns_ord])
    pi_q = calcular_ordem_global(ns_ord, [reg_qlf[N]["Linf"] for N in ns_ord])

    print(
        f"\nOrdens globais (ajuste log-log): "
        f"LF = ({p1_lf:.2f}, {p2_lf:.2f}, {pi_lf:.2f}) | "
        f"Q-LF = ({p1_q:.2f}, {p2_q:.2f}, {pi_q:.2f})"
    )

    caminho_tex = os.path.join(pasta_tab, "resumo_refinamento_bl_item_b.tex")
    with open(caminho_tex, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("    \\centering\n")
        f.write("    \\scriptsize\n")
        f.write("    \\setlength{\\tabcolsep}{3.8pt}\n")
        f.write("    \\renewcommand{\\arraystretch}{1.08}\n")
        f.write("    \\begin{tabular}{rccccc ccccc}\n")
        f.write("        \\toprule\n")
        f.write(
            "        & \\multicolumn{5}{c}{Lax--Friedrichs (LF)} "
            "& \\multicolumn{5}{c}{Q-Forma (Q-LF)} \\\\\n"
        )
        f.write("        \\cmidrule(lr){2-6} \\cmidrule(lr){7-11}\n")
        f.write(
            "        $N$ & $L^1$ & $p_{L^1}$ & $L^2$ & $L^\\infty$ & $|\\Delta M|$ "
            "& $L^1$ & $p_{L^1}$ & $L^2$ & $L^\\infty$ & $|\\Delta M|$ \\\\\n"
        )
        f.write("        \\midrule\n")

        for N in malhas:
            rl = reg_lf[N]
            rq = reg_qlf[N]
            f.write(
                f"        {N} "
                f"& {rl['L1']:.2e} & {_fmt_p(rl['p_L1'])} & {rl['L2']:.2e} & {rl['Linf']:.2e} & {rl['erro_massa']:.1e} "
                f"& {rq['L1']:.2e} & {_fmt_p(rq['p_L1'])} & {rq['L2']:.2e} & {rq['Linf']:.2e} & {rq['erro_massa']:.1e} \\\\\n"
            )

        f.write("        \\midrule\n")
        f.write(
            f"        $\\bar{{p}}$ "
            f"& \\multicolumn{{2}}{{c}}{{\\textbf{{{_fmt_p(p1_lf)}}}}} "
            f"& \\textbf{{{_fmt_p(p2_lf)}}} & \\textbf{{{_fmt_p(pi_lf)}}} & --- "
            f"& \\multicolumn{{2}}{{c}}{{\\textbf{{{_fmt_p(p1_q)}}}}} "
            f"& \\textbf{{{_fmt_p(p2_q)}}} & \\textbf{{{_fmt_p(pi_q)}}} & --- \\\\\n"
        )
        f.write("        \\bottomrule\n")
        f.write("    \\end{tabular}\n")
        malhas_tex = ", ".join(str(n) for n in malhas)
        f.write(
            f"    \\caption{{Estudo de refinamento de malha em Buckley--Leverett "
            f"($N \\in \\{{{malhas_tex}\\}}$, $t = {tf:g}$, $\\mathrm{{CFL}} = {cfl:g}$): "
            f"erros discretos, ordem local $p_{{L^1}}$, ordem empírica global $\\bar{{p}}$ "
            f"(ajuste log-log em $L^1$, $L^2$ e $L^\\infty$) e desvio no balanço de massa $|\\Delta M|$.}}\n"
        )
        f.write("    \\label{tab:resumo_refinamento_bl_item_b}\n")
        f.write("\\end{table}\n")


def exportar_tabelas_parametro_m(
    linhas_fisicas: list[dict],
    linhas_refinamento: list[dict],
    valores_m: list[float],
    malhas: list[int],
    tf: float,
    cfl: float,
    pasta_tab: str,
    pasta_dados: str,
):
    """Exporta CSVs e tabelas LaTeX (grandezas físicas exatas e desempenho numérico LF vs Q-LF) do estudo em M."""
    os.makedirs(pasta_tab, exist_ok=True)
    os.makedirs(pasta_dados, exist_ok=True)

    def _fmt_v(val: float, dec: int = 3) -> str:
        return f"{val:.{dec}f}".replace(".", "{,}")

    def _fmt_m(val: float) -> str:
        if np.isclose(val, 112.0 / 13.0, atol=1e-4):
            return "$112/13 \\approx 8{,}62$"
        s = f"{val:g}".replace(".", "{,}")
        return f"${s}$"

    def _fmt_p(val: float) -> str:
        if not np.isfinite(val):
            return "---"
        if abs(val) < 0.005:
            val = 0.0
        s = f"{val:.2f}".replace(".", "{,}")
        return f"${s}$"

    # 1. CSV e Tabela LaTeX das grandezas físicas e cinemáticas exatas
    csv_fis = os.path.join(pasta_dados, "resumo_fisico_bl_m.csv")
    with open(csv_fis, "w", encoding="utf-8") as f:
        f.write("M,regime,S_infl,S_estrela,salto_choque,f_SR,f_Sestrela,vel_frente,xs_tf,t_bt,rf_bt,amax\n")
        for r in linhas_fisicas:
            f.write(
                f"{r['M']:.6f},{r['regime']},{r['S_infl']:.6f},{r['S_estrela']:.6f},"
                f"{r['salto']:.6f},{r['f_SR']:.6f},{r['f_Sestrela']:.6f},{r['s']:.6f},"
                f"{r['xs_tf']:.6f},{r['t_bt']:.6f},{r['rf_bt']:.6f},{r['amax']:.6f}\n"
            )

    tex_fis = os.path.join(pasta_tab, "resumo_fisico_bl_m.tex")
    with open(tex_fis, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("    \\centering\n")
        f.write("    \\scriptsize\n")
        f.write("    \\setlength{\\tabcolsep}{4.0pt}\n")
        f.write("    \\renewcommand{\\arraystretch}{1.08}\n")
        f.write("    \\begin{tabular}{llccccccc}\n")
        f.write("        \\toprule\n")
        f.write(
            "        $M = \\mu_o/\\mu_w$ & Regime da onda & $S_{\\mathrm{infl}}$ & $S^*$ & "
            "$\\Delta S$ & $f_w(S_R)\\!\\to\\! f_w(S^*)$ & $s$ & $x_s(0{,}25)$ & $\\mathrm{RF}_{\\mathrm{bt}}$ \\\\\n"
        )
        f.write("        \\midrule\n")
        for r in linhas_fisicas:
            trans_f = (
                f"${_fmt_v(r['f_SR'])}$ (cont.)"
                if r["salto"] < 1e-8
                else f"${_fmt_v(r['f_SR'])} \\to {_fmt_v(r['f_Sestrela'])}$"
            )
            f.write(
                f"        {_fmt_m(r['M'])} & {r['regime_tex']} & "
                f"${_fmt_v(r['S_infl'])}$ & ${_fmt_v(r['S_estrela'])}$ & ${_fmt_v(r['salto'])}$ & "
                f"{trans_f} & ${_fmt_v(r['s'])}$ & ${_fmt_v(r['xs_tf'])}$ & "
                f"${_fmt_v(100.0 * r['rf_bt'], 1)}\\%$ \\\\\n"
            )
        f.write("        \\bottomrule\n")
        f.write("    \\end{tabular}\n")
        f.write(
            "    \\caption{Grandezas exatas da injeção em Buckley--Leverett ($S_L = 1{,}0$, $S_R = 0{,}2$, "
            "$x_0 = 0{,}05$) em função da razão de viscosidades $M$: ponto de inflexão $S_{\\mathrm{infl}}$, "
            "estado pós-choque $S^*$, salto frontal $\\Delta S = S^* - S_R$, velocidade da frente $s$, "
            "posição em $t = 0{,}25$ e fração do óleo inicial recuperada até a irrupção de água em $x = 1$ "
            "($\\mathrm{RF}_{\\mathrm{bt}}$).}\n"
        )
        f.write("    \\label{tab:resumo_fisico_bl_m}\n")
        f.write("\\end{table}\n")

    # 2. CSV completo do refinamento e Tabela LaTeX comparativa LF vs Q-LF
    csv_num = os.path.join(pasta_dados, "resumo_refinamento_bl_m.csv")
    with open(csv_num, "w", encoding="utf-8") as f:
        f.write("M,metodo,N,dx,tf,cfl,L1,L2,Linf,Sw_contorno,massa_final,massa_esperada,erro_massa\n")
        for r in linhas_refinamento:
            f.write(
                f"{r['M']:.6f},{r['metodo']},{r['N']},{r['dx']:.8e},{tf:.6f},{cfl},"
                f"{r['L1']:.8e},{r['L2']:.8e},{r['Linf']:.8e},{r['Sw_contorno']:.8f},"
                f"{r['massa_final']:.10f},{r['massa_esperada']:.10f},{r['erro_massa']:.8e}\n"
            )

    n_grossa, n_fina = malhas[0], malhas[-1]
    tex_num = os.path.join(pasta_tab, "resumo_numerico_bl_m.tex")
    with open(tex_num, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[!htbp]\n")
        f.write("    \\centering\n")
        f.write("    \\scriptsize\n")
        f.write("    \\setlength{\\tabcolsep}{3.3pt}\n")
        f.write("    \\renewcommand{\\arraystretch}{1.08}\n")
        f.write("    \\begin{tabular}{r ccccc ccccc c}\n")
        f.write("        \\toprule\n")
        f.write(
            "        & \\multicolumn{5}{c}{Lax--Friedrichs (LF)} "
            "& \\multicolumn{5}{c}{Q-Forma (Q-LF)} & \\\\\n"
        )
        f.write("        \\cmidrule(lr){2-6} \\cmidrule(lr){7-11}\n")
        f.write(
            f"        $M$ & $L^1_{{{n_grossa}}}$ & $L^1_{{{n_fina}}}$ & $\\bar{{p}}_{{L^1}}$ & $\\bar{{p}}_{{L^\\infty}}$ & $|\\Delta M|_{{{n_grossa}}}$ "
            f"& $L^1_{{{n_grossa}}}$ & $L^1_{{{n_fina}}}$ & $\\bar{{p}}_{{L^1}}$ & $\\bar{{p}}_{{L^\\infty}}$ & $|\\Delta M|_{{{n_grossa}}}$ "
            f"& $\\dfrac{{L^1_{{\\mathrm{{LF}}}}}}{{L^1_{{\\mathrm{{Q}}}}}}\\Big|_{{{n_fina}}}$ \\\\\n"
        )
        f.write("        \\midrule\n")

        for m in valores_m:
            regs_lf = sorted(
                [r for r in linhas_refinamento if np.isclose(r["M"], m) and r["metodo"] == "LF"],
                key=lambda r: r["N"],
            )
            regs_q = sorted(
                [r for r in linhas_refinamento if np.isclose(r["M"], m) and r["metodo"] == "Q-LF"],
                key=lambda r: r["N"],
            )
            rl_g, rl_f = regs_lf[0], regs_lf[-1]
            rq_g, rq_f = regs_q[0], regs_q[-1]

            p1_lf = calcular_ordem_global([r["N"] for r in regs_lf], [r["L1"] for r in regs_lf])
            pi_lf = calcular_ordem_global([r["N"] for r in regs_lf], [r["Linf"] for r in regs_lf])
            p1_q = calcular_ordem_global([r["N"] for r in regs_q], [r["L1"] for r in regs_q])
            pi_q = calcular_ordem_global([r["N"] for r in regs_q], [r["Linf"] for r in regs_q])
            razao_f = rl_f["L1"] / rq_f["L1"]

            f.write(
                f"        {_fmt_m(m)} "
                f"& {rl_g['L1']:.2e} & {rl_f['L1']:.2e} & {_fmt_p(p1_lf)} & {_fmt_p(pi_lf)} & {rl_g['erro_massa']:.1e} "
                f"& {rq_g['L1']:.2e} & {rq_f['L1']:.2e} & {_fmt_p(p1_q)} & {_fmt_p(pi_q)} & {rq_g['erro_massa']:.1e} "
                f"& ${_fmt_v(razao_f, 1)}\\times$ \\\\\n"
            )

        f.write("        \\bottomrule\n")
        f.write("    \\end{tabular}\n")
        malhas_tex = ", ".join(str(n) for n in malhas)
        tf_tex = f"{tf:g}".replace(".", "{,}")
        cfl_tex = f"{cfl:g}".replace(".", "{,}")
        f.write(
            f"    \\caption{{Desempenho numérico de LF e Q-LF em função de $M$ ($t = {tf_tex}$, "
            f"$\\mathrm{{CFL}} = {cfl_tex}$, $N \\in \\{{{malhas_tex}\\}}$): erros $L^1$ em $N = {n_grossa}$ "
            f"e $N = {n_fina}$, ordens empíricas globais $\\bar{{p}}_{{L^1}}$ e $\\bar{{p}}_{{L^\\infty}}$, "
            f"desvio de massa $|\\Delta M|$ em $N = {n_grossa}$ e razão de precisão $L^1$ em $N = {n_fina}$.}}\n"
        )
        f.write("    \\label{tab:resumo_numerico_bl_m}\n")
        f.write("\\end{table}\n")


