import os
import unicodedata
import numpy as np


def _slug(texto: str) -> str:
    norm = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    return norm.lower().replace(" ", "_").replace("-", "_")


def resolver(metodo, prob, N: int, tf: float, cfl: float = 0.9):
    """Executa o esquema numérico e devolve (x, u, stats)."""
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
    # Enquanto as ondas não atingem xL e xR, o fluxo líquido pelas fronteiras é (f(uL) - f(uR)) * tf
    f = prob.lei.f
    massa_esperada = massa_inicial + float(f(np.array(prob.uL)) - f(np.array(prob.uR))) * tf
    return {
        "massa_inicial": massa_inicial,
        "massa_final": massa_final,
        "massa_esperada": massa_esperada,
        "erro_massa": abs(massa_final - massa_esperada),
    }


def exportar_dados_perfil(prob, x: np.ndarray, tf: float, u_lf: np.ndarray, u_qlf: np.ndarray, pasta_dados: str):
    """Salva os perfis espaciais (inicial, exato, LF e Q-LF) em CSV."""
    os.makedirs(pasta_dados, exist_ok=True)
    caminho = os.path.join(pasta_dados, f"perfil_{_slug(prob.nome)}.csv")
    u0 = prob.u0(x)
    u_ex = prob.solucao_exata(x, tf)
    dados = np.column_stack([x, u0, u_ex, u_lf, u_qlf])
    cabecalho = "x,u0,u_exata,u_lf,u_qlf"
    np.savetxt(caminho, dados, delimiter=",", header=cabecalho, comments="", fmt="%.10f")


def exportar_resumo_item_a(linhas: list[dict], N: int, tf: float, cfl: float, pasta_tab: str, pasta_dados: str):
    """Imprime no console e exporta tabela resumo (CSV e LaTeX) dos problemas de Riemann."""
    os.makedirs(pasta_tab, exist_ok=True)
    os.makedirs(pasta_dados, exist_ok=True)

    print(f"\n--- Resumo Item (a) | N = {N}, tf = {tf}, CFL = {cfl} ---")
    print(
        f"{'Caso':<16} | {'Método':<8} | {'Passos':>6} | {'Erro L1':>10} | "
        f"{'Erro L2':>10} | {'Erro Linf':>10} | {'|ΔMassa|':>10}"
    )
    print("-" * 88)
    for r in linhas:
        print(
            f"{r['caso']:<16} | {r['metodo']:<8} | {r['passos']:>6d} | "
            f"{r['L1']:>10.3e} | {r['L2']:>10.3e} | {r['Linf']:>10.3e} | {r['erro_massa']:>10.3e}"
        )

    caminho_csv = os.path.join(pasta_dados, "resumo_riemann_item_a.csv")
    with open(caminho_csv, "w", encoding="utf-8") as f:
        f.write("caso,metodo,N,tf,cfl,passos,cpu_ms,L1,L2,Linf,massa_final,massa_esperada,erro_massa\n")
        for r in linhas:
            f.write(
                f"{r['caso']},{r['metodo']},{N},{tf},{cfl},{r['passos']},{r['cpu_ms']:.4f},"
                f"{r['L1']:.8e},{r['L2']:.8e},{r['Linf']:.8e},"
                f"{r['massa_final']:.10f},{r['massa_esperada']:.10f},{r['erro_massa']:.8e}\n"
            )

    caminho_tex = os.path.join(pasta_tab, "resumo_riemann_item_a.tex")
    with open(caminho_tex, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[H]\n")
        f.write("    \\centering\n")
        f.write("    \\begin{tabular}{llccccc}\n")
        f.write("        \\toprule\n")
        f.write("        Caso & Esquema & Passos & Erro $L^1$ & Erro $L^2$ & Erro $L^\\infty$ & $|\\Delta M|$ \\\\\n")
        f.write("        \\midrule\n")
        for r in linhas:
            f.write(
                f"        {r['caso']} & {r['metodo']} & {r['passos']} & "
                f"{r['L1']:.3e} & {r['L2']:.3e} & {r['Linf']:.3e} & {r['erro_massa']:.2e} \\\\\n"
            )
        f.write("        \\bottomrule\n")
        f.write("    \\end{tabular}\n")
        f.write(
            f"    \\caption{{Erros discretos e conservação de massa nos problemas de Riemann de Burgers "
            f"($N = {N}$, $t = {tf}$, $\\text{{CFL}} = {cfl}$).}}\n"
        )
        f.write("    \\label{tab:resumo_riemann_item_a}\n")
        f.write("\\end{table}\n")

