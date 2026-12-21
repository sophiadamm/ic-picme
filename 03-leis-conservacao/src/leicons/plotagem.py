from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


ESTILO = {
    "inicial": {"color": "#7f7f7f", "linestyle": ":", "lw": 1.3, "zorder": 1},
    "exata": {"color": "black", "linestyle": "-", "lw": 1.9, "zorder": 2},
    "lf": {
        "color": "#1f77b4",
        "linestyle": "--",
        "lw": 1.4,
        "marker": "o",
        "ms": 3.8,
        "zorder": 3,
    },
    "qlf": {
        "color": "#d62728",
        "linestyle": "-.",
        "lw": 1.5,
        "marker": "s",
        "ms": 3.6,
        "zorder": 4,
    },
}

def configurar_estilo():
    plt.rcParams.update({
        "figure.figsize": (6.5, 4.5),
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.bbox": "tight",
    })


def _salvar(fig, caminho: str | Path):
    base = Path(caminho)
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=200)
    plt.close(fig)

def _passo_marcadores(x: np.ndarray, xlim: tuple[float, float], densidade: int = 24) -> int:
    visiveis = int(np.sum((x >= xlim[0]) & (x <= xlim[1])))
    return max(1, round(visiveis / max(1, densidade)))


def _limites_u(prob) -> tuple[float, float]:
    if hasattr(prob, "uL") and hasattr(prob, "uR"):
        return min(prob.uL, prob.uR), max(prob.uL, prob.uR)
    amostra = prob.u0(np.linspace(prob.x_lim[0], prob.x_lim[1], 1000))
    return float(np.min(amostra)), float(np.max(amostra))


def _configurar_ticks_pi(ax, xlim: tuple[float, float]):
    if np.isclose(xlim[0], 0.0) and np.isclose(xlim[1], 2.0 * np.pi):
        ax.set_xticks([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi])
        ax.set_xticklabels(["$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])


def _desenhar_perfis(
    ax,
    prob,
    x: np.ndarray,
    u_lf: np.ndarray,
    u_qlf: np.ndarray,
    tf: float,
    xlim: tuple[float, float],
    titulo: str,
    mostrar_inicial: bool = True,
    mostrar_ylabel: bool = True,
    densidade: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Desenha as curvas padrão (dado inicial, solução exata, LF e Q-LF) e formata os eixos."""
    # Malha fina na janela visível para representar saltos e quinas da solução exata com nitidez
    x_fino = np.linspace(xlim[0], xlim[1], 1200)
    u_ex = prob.solucao_exata(x_fino, tf)

    if mostrar_inicial:
        ax.plot(x_fino, prob.u0(x_fino), label="dado inicial $u_0(x)$", **ESTILO["inicial"])
    ax.plot(x_fino, u_ex, label="solução exata", **ESTILO["exata"])

    passo = _passo_marcadores(x, xlim, densidade=densidade)
    ax.plot(
        x,
        u_lf,
        markevery=(0, passo),
        label="Lax-Friedrichs (LF)",
        **ESTILO["lf"],
    )
    ax.plot(
        x,
        u_qlf,
        markevery=(passo // 2, passo),
        label="Q-Forma (Q-LF)",
        **ESTILO["qlf"],
    )

    u_min, u_max = _limites_u(prob)
    margem = 0.16 * max(1.0, u_max - u_min)

    ax.axhline(0.0, color="gray", lw=0.7, alpha=0.6, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(u_min - margem, u_max + margem)
    _configurar_ticks_pi(ax, xlim)
    ax.set_xlabel("$x$")
    if mostrar_ylabel:
        ax.set_ylabel("$u(x, t)$")
    ax.set_title(titulo)

    return x_fino, u_ex


def _desenhar_riemann(
    ax,
    prob,
    x: np.ndarray,
    u_lf: np.ndarray,
    u_qlf: np.ndarray,
    tf: float,
    xlim: tuple[float, float],
    titulo: str,
    mostrar_inicial: bool = True,
    anotar_ondas: bool = False,
    loc_legenda: str | None = "best",
):
    _desenhar_perfis(
        ax,
        prob,
        x,
        u_lf,
        u_qlf,
        tf=tf,
        xlim=xlim,
        titulo=titulo,
        mostrar_inicial=mostrar_inicial,
    )

    if anotar_ondas:
        if prob.uL > prob.uR:
            s = 0.5 * (prob.uL + prob.uR)
            xs = prob.x0 + s * tf
            ax.axvline(xs, color="#2ca02c", linestyle=":", lw=1.3, zorder=1, label=f"$x_s = {xs:.2f}$")
        else:
            x_esq = prob.x0 + prob.uL * tf
            x_dir = prob.x0 + prob.uR * tf
            ax.axvline(x_esq, color="#2ca02c", linestyle=":", lw=1.1, alpha=0.8, zorder=1)
            ax.axvline(x_dir, color="#2ca02c", linestyle=":", lw=1.1, alpha=0.8, zorder=1)
            if prob.uL < 0.0 < prob.uR:
                ax.plot(
                    prob.x0,
                    0.0,
                    marker="D",
                    linestyle="None",
                    color="#ff7f0e",
                    mec="black",
                    ms=5.8,
                    zorder=5,
                    label="ponto sônico ($u=0$)",
                )

    if loc_legenda is not None:
        ax.legend(loc=loc_legenda, fontsize=9.2)


def _desenhar_suave(
    ax,
    prob,
    x: np.ndarray,
    u_lf: np.ndarray,
    u_qlf: np.ndarray,
    tf: float,
    xlim: tuple[float, float],
    titulo: str,
    mostrar_inicial: bool = True,
    anotar_ondas: bool = False,
    mostrar_ylabel: bool = True,
    loc_legenda: str | None = "best",
    densidade: int = 24,
):
    x_fino, u_ex = _desenhar_perfis(
        ax,
        prob,
        x,
        u_lf,
        u_qlf,
        tf=tf,
        xlim=xlim,
        titulo=titulo,
        mostrar_inicial=mostrar_inicial,
        mostrar_ylabel=mostrar_ylabel,
        densidade=densidade,
    )

    if anotar_ondas and prob.t_quebra is not None and tf >= prob.t_quebra - 1e-9:
        idx = int(np.argmin(np.diff(u_ex)))
        x_onda = 0.5 * (x_fino[idx] + x_fino[idx + 1])
        if xlim[0] <= x_onda <= xlim[1]:
            eh_quebra = np.isclose(tf, prob.t_quebra, rtol=1e-2, atol=1e-3)
            simbolo = "x_b" if eh_quebra else "x_s"
            ax.axvline(
                x_onda,
                color="#2ca02c",
                linestyle=":",
                lw=1.3,
                zorder=1,
                label=f"${simbolo} \\approx {x_onda:.2f}$",
            )

    if loc_legenda is not None:
        ax.legend(loc=loc_legenda, fontsize=9.2)


def plot_caso_riemann(
    prob,
    x: np.ndarray,
    u_lf: np.ndarray,
    u_qlf: np.ndarray,
    tf: float,
    N: int,
    caminho: str | Path,
    zoom_xlim: tuple[float, float] | None = None,
):
    """Gera figura individual no intervalo inteiro ou com zoom na região ativa da onda."""
    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    eh_zoom = zoom_xlim is not None
    xlim = zoom_xlim if eh_zoom else prob.x_lim
    titulo = f"{prob.nome} ($u_L={prob.uL:g},\\, u_R={prob.uR:g}$, $N={N}$, $t={tf}$)"
    if eh_zoom:
        titulo += f" — Zoom em $[{zoom_xlim[0]:g}, {zoom_xlim[1]:g}]$"

    loc_legenda = "lower left" if prob.uL > prob.uR else "upper left"
    _desenhar_riemann(
        ax,
        prob,
        x,
        u_lf,
        u_qlf,
        tf=tf,
        xlim=xlim,
        titulo=titulo,
        mostrar_inicial=not eh_zoom,
        anotar_ondas=eh_zoom,
        loc_legenda=loc_legenda,
    )

    _salvar(fig, caminho)


def plot_caso_bl(
    prob,
    x: np.ndarray,
    u_lf: np.ndarray,
    u_qlf: np.ndarray,
    tf: float,
    N: int,
    caminho: str | Path,
    zoom_xlim: tuple[float, float] | None = None,
):
    """Figura do Problema de Riemann de Buckley-Leverett (onda composta), completa ou com zoom."""
    from leicons.problemas import envoltoria_convexa_fluxo

    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    eh_zoom = zoom_xlim is not None
    xlim = zoom_xlim if eh_zoom else prob.x_lim
    titulo = f"{prob.nome} ($S_L={prob.uL:g},\\, S_R={prob.uR:g}$, $N={N}$, $t={tf:g}$)"
    if eh_zoom:
        titulo += f" — Zoom em $[{zoom_xlim[0]:g}, {zoom_xlim[1]:g}]$"

    _desenhar_perfis(
        ax, prob, x, u_lf, u_qlf, tf=tf, xlim=xlim, titulo=titulo, mostrar_inicial=not eh_zoom
    )
    ax.set_ylabel("$S_w(x, t)$")

    # Marcos da onda composta: estado pós-choque S*, frente do choque e cabeça da rarefação
    env = envoltoria_convexa_fluxo(prob.lei, u_min=prob.uR, u_max=prob.uL)
    u_star, s = env["u_estrela"], env["vel_choque"]
    if u_star is not None and s is not None:
        x_s = prob.x0 + s * tf
        x_cabeca = prob.x0 + float(prob.lei.df(np.array([prob.uL]))[0]) * tf
        if xlim[0] <= x_s <= xlim[1]:
            ax.axvline(
                x_s, color="#2ca02c", linestyle=":", lw=1.3, zorder=1,
                label=f"frente do choque $x_s={x_s:.3f}$",
            )
        if xlim[0] <= x_cabeca <= xlim[1] and x_cabeca > prob.x0 + 1e-9:
            ax.axvline(x_cabeca, color="#9467bd", linestyle=":", lw=1.1, zorder=1)
        ax.axhline(
            u_star, color="#ff7f0e", linestyle="--", lw=1.1, alpha=0.85, zorder=1,
            label=f"$S^*={u_star:.3f}$",
        )

    ax.legend(loc="upper right", fontsize=9.0)
    _salvar(fig, caminho)


def plot_caso_suave(
    prob,
    x: np.ndarray,
    u_lf: np.ndarray,
    u_qlf: np.ndarray,
    tf: float,
    N: int,
    caminho: str | Path,
    zoom_xlim: tuple[float, float] | None = None,
):
    """Gera figura individual (domínio completo ou zoom) para problema com dado inicial suave."""
    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    eh_zoom = zoom_xlim is not None
    xlim = zoom_xlim if eh_zoom else prob.x_lim
    info_tb = f"$t_b={prob.t_quebra:.3g}$, " if prob.t_quebra is not None else ""
    titulo = f"{prob.nome} ({info_tb}$N={N}$, $t={tf:.3g}$)"
    if eh_zoom:
        titulo += f" — Zoom em $[{zoom_xlim[0]:g}, {zoom_xlim[1]:g}]$"

    _desenhar_suave(
        ax,
        prob,
        x,
        u_lf,
        u_qlf,
        tf=tf,
        xlim=xlim,
        titulo=titulo,
        mostrar_inicial=not eh_zoom,
        anotar_ondas=eh_zoom,
        loc_legenda="best",
    )

    _salvar(fig, caminho)


def plot_evolucao_suave(
    prob,
    instantaneos: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    N: int,
    caminho: str | Path,
):
    """Plota painéis evidenciando a transição suave -> wave breaking -> limite do decaimento -> pós-decaimento."""
    n_paineis = len(instantaneos)
    if n_paineis == 4:
        fig, axes_2d = plt.subplots(2, 2, figsize=(10.6, 7.6), sharey=True)
        axes = axes_2d.ravel()
    else:
        fig, axes_raw = plt.subplots(1, n_paineis, figsize=(4.5 * n_paineis, 4.2), sharey=True)
        axes = [axes_raw] if n_paineis == 1 else list(axes_raw)

    tb = getattr(prob, "t_quebra", None)
    td = getattr(prob, "t_decaimento", None)

    def _rel(val: float) -> str:
        return "=" if np.isclose(val, round(val, 2), atol=1e-9) else "\\approx"

    for idx, (ax, (t_inst, x, u_lf, u_qlf)) in enumerate(zip(axes, instantaneos)):
        if tb is not None and np.isclose(t_inst, tb, rtol=1e-2, atol=1e-3):
            estagio = f"2. Wave breaking ($t = t_b {_rel(t_inst)} {t_inst:.3g}$)"
        elif td is not None and np.isclose(t_inst, td, rtol=1e-2, atol=1e-3):
            estagio = f"3. Limite antes do decaimento ($t = t_d {_rel(t_inst)} {t_inst:.3g}$)"
        elif tb is not None and t_inst < tb:
            estagio = f"1. Pré-quebra ($t = {t_inst:.3g} < t_b$)"
        elif td is not None and t_inst > td:
            estagio = f"4. Pós-decaimento ($t = {t_inst:.3g} > t_d$)"
        elif tb is not None:
            estagio = f"Pós-choque ($t = {t_inst:.3g} > t_b$)"
        else:
            estagio = f"$t = {t_inst:.3g}$"

        mostrar_ylabel = (idx % 2 == 0) if n_paineis == 4 else (idx == 0)
        _desenhar_suave(
            ax,
            prob,
            x,
            u_lf,
            u_qlf,
            tf=t_inst,
            xlim=prob.x_lim,
            titulo=estagio,
            mostrar_inicial=True,
            anotar_ondas=False,
            mostrar_ylabel=mostrar_ylabel,
            loc_legenda=None,
            densidade=18,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    info_tempos = ""
    if tb is not None:
        info_tempos += f", $t_b {_rel(tb)} {tb:.3g}$"
    if td is not None:
        info_tempos += f", $t_d {_rel(td)} {td:.3g}$"

    fig.suptitle(
        f"{prob.nome} — Evolução em 4 Fases ($N={N}${info_tempos})",
        fontsize=12.5,
        y=0.99,
    )
    if n_paineis == 4:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=len(labels),
            fontsize=9.5,
            frameon=True,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    else:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=len(labels),
            fontsize=9.2,
            frameon=True,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))

    _salvar(fig, caminho)


def plot_painel_refinamento(
    colunas: list[dict],
    malhas_painel: tuple[int, int],
    caminho: str | Path,
):
    """Plota painel comparativo 2xN_casos com zoom fixo por coluna (ex.: N=100 em cima e N=1000 em baixo).

    Cada item de `colunas` deve conter:
        - "prob": instância de Riemann ou PVI
        - "tf": instante avaliado
        - "zoom_xlim": tupla (x_min, x_max) fixa para todas as malhas daquele problema
        - "titulo_curto": rótulo compacto da coluna
        - "perfis": dict {N: (x, u_lf, u_qlf)}
    """
    n_linhas = len(malhas_painel)
    n_cols = len(colunas)
    fig, axes = plt.subplots(
        n_linhas,
        n_cols,
        figsize=(14.2, 5.9),
        sharex="col",
        squeeze=False,
    )

    estilo_lf_painel = {**ESTILO["lf"], "lw": 1.25, "ms": 2.9}
    estilo_qlf_painel = {**ESTILO["qlf"], "lw": 1.35, "ms": 2.8}
    estilo_ex_painel = {**ESTILO["exata"], "lw": 1.65}

    tem_ponto_sonico = False
    tem_frente = False

    for col_idx, item in enumerate(colunas):
        prob = item["prob"]
        tf = item["tf"]
        xlim = item["zoom_xlim"]
        x_fino = np.linspace(xlim[0], xlim[1], 1200)
        u_ex = prob.solucao_exata(x_fino, tf)

        u_min, u_max = _limites_u(prob)
        margem = 0.16 * max(0.8, u_max - u_min)
        eh_riemann = hasattr(prob, "uL") and hasattr(prob, "uR")

        for row_idx, N in enumerate(malhas_painel):
            ax = axes[row_idx, col_idx]
            x, u_lf, u_qlf = item["perfis"][N]

            ax.plot(x_fino, u_ex, label="solução exata", **estilo_ex_painel)

            visiveis = int(np.sum((x >= xlim[0]) & (x <= xlim[1])))
            passo = 1 if visiveis <= 32 else _passo_marcadores(x, xlim, densidade=15)
            offset_q = 0 if passo == 1 else (passo // 2)

            ax.plot(
                x,
                u_lf,
                markevery=(0, passo),
                label="Lax-Friedrichs (LF)",
                **estilo_lf_painel,
            )
            ax.plot(
                x,
                u_qlf,
                markevery=(offset_q, passo),
                label="Q-Forma (Q-LF)",
                **estilo_qlf_painel,
            )

            # Anotações discretas das ondas/frentes para guiar a comparação visual entre malhas
            if eh_riemann:
                if prob.uL > prob.uR:
                    xs = prob.x0 + 0.5 * (prob.uL + prob.uR) * tf
                    ax.axvline(xs, color="#2ca02c", linestyle=":", lw=1.2, zorder=1)
                    tem_frente = True
                else:
                    ax.axvline(prob.x0 + prob.uL * tf, color="#2ca02c", linestyle=":", lw=1.1, alpha=0.85, zorder=1)
                    ax.axvline(prob.x0 + prob.uR * tf, color="#2ca02c", linestyle=":", lw=1.1, alpha=0.85, zorder=1)
                    tem_frente = True
                    if prob.uL < 0.0 < prob.uR:
                        ax.plot(
                            prob.x0,
                            0.0,
                            marker="D",
                            linestyle="None",
                            color="#ff7f0e",
                            mec="black",
                            ms=4.6,
                            zorder=5,
                        )
                        tem_ponto_sonico = True
            elif getattr(prob, "t_quebra", None) is not None and tf >= prob.t_quebra - 1e-9:
                idx_f = int(np.argmin(np.diff(u_ex)))
                x_onda = 0.5 * (x_fino[idx_f] + x_fino[idx_f + 1])
                if xlim[0] <= x_onda <= xlim[1]:
                    ax.axvline(x_onda, color="#2ca02c", linestyle=":", lw=1.2, zorder=1)
                    tem_frente = True

            ax.axhline(0.0, color="gray", lw=0.6, alpha=0.55, zorder=0)
            ax.set_xlim(*xlim)
            ax.set_ylim(u_min - margem, u_max + margem)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.yaxis.set_major_locator(plt.MaxNLocator(5))
            ax.tick_params(labelsize=9.5)

            if row_idx == 0:
                ax.set_title(item["titulo_curto"], fontsize=10.8, pad=7)
            if row_idx == n_linhas - 1:
                ax.set_xlabel(f"$x \\in [{xlim[0]:g},\\, {xlim[1]:g}]$", fontsize=10.0)
            if col_idx == 0:
                ax.set_ylabel(f"$\\mathbf{{N = {N}}}$\n$u(x, t)$", fontsize=10.5)

            # Selo discreto identificando N em canto livre da curva
            canto_inferior = float(u_ex[0]) > 0.5 * (u_min + u_max)
            y_selo = 0.08 if canto_inferior else 0.92
            va_selo = "bottom" if canto_inferior else "top"
            ax.text(
                0.04,
                y_selo,
                f"$N={N}$",
                transform=ax.transAxes,
                va=va_selo,
                ha="left",
                fontsize=8.8,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.88},
            )

    from matplotlib.lines import Line2D

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if tem_frente:
        handles.append(Line2D([0], [0], color="#2ca02c", linestyle=":", lw=1.3))
        labels.append("frente / bordas do leque")
    if tem_ponto_sonico:
        handles.append(
            Line2D([0], [0], marker="D", linestyle="None", color="#ff7f0e", mec="black", ms=5.0)
        )
        labels.append("ponto sônico ($u=0$)")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=len(labels),
        fontsize=10.2,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), w_pad=0.7, h_pad=0.8)
    _salvar(fig, caminho)


def plot_convergencia_refinamento(
    linhas_resumo: list[dict],
    ordem_casos: list[tuple[str, str]],
    malhas: list[int],
    caminho: str | Path,
):
    """Plota curvas log-log dos erros L1, L2 e Linf em função de N para os 5 experimentos."""
    fig, axes_2d = plt.subplots(2, 3, figsize=(12.6, 7.2))
    axes = axes_2d.ravel()

    estilos_norma = {
        "L1": {"linestyle": "-", "lw": 1.8, "alpha": 1.0},
        "L2": {"linestyle": "--", "lw": 1.35, "alpha": 0.88},
        "Linf": {"linestyle": ":", "lw": 1.35, "alpha": 0.82},
    }
    cores_metodo = {
        "LF": {"color": ESTILO["lf"]["color"], "marker": "o", "ms": 4.8},
        "Q-LF": {"color": ESTILO["qlf"]["color"], "marker": "s", "ms": 4.5},
    }

    n_arr = np.asarray(malhas, dtype=float)

    for idx, (nome_caso, titulo_painel) in enumerate(ordem_casos):
        ax = axes[idx]
        vals_l1 = []

        for metodo in ("LF", "Q-LF"):
            registros = [
                r for r in linhas_resumo if r["caso"] == nome_caso and r["metodo"] == metodo
            ]
            registros.sort(key=lambda r: r["N"])
            ns = np.array([r["N"] for r in registros], dtype=float)

            for norma in ("L1", "L2", "Linf"):
                ys = np.array([r[norma] for r in registros], dtype=float)
                if norma == "L1":
                    vals_l1.extend(ys)
                ax.loglog(
                    ns,
                    ys,
                    color=cores_metodo[metodo]["color"],
                    marker=cores_metodo[metodo]["marker"],
                    ms=cores_metodo[metodo]["ms"] if norma == "L1" else 3.4,
                    **estilos_norma[norma],
                )

        # Retas de referência O(N^-1) e O(N^-1/2) ancoradas na escala do subgráfico
        if vals_l1:
            y_base = min(vals_l1) * 0.72
            ref_1 = y_base * (n_arr[-1] / n_arr) ** 1.0
            y_top = max(vals_l1) * 1.35
            ref_meio = y_top * (n_arr[0] / n_arr) ** 0.5
            ax.loglog(n_arr, ref_1, color="#555555", linestyle=(0, (5, 3)), lw=1.0, alpha=0.65, zorder=1)
            ax.loglog(n_arr, ref_meio, color="#888888", linestyle=(0, (2, 2)), lw=1.0, alpha=0.65, zorder=1)

        ax.set_title(titulo_painel, fontsize=10.8)
        ax.set_xlim(malhas[0] * 0.88, malhas[-1] * 1.14)
        ax.set_xticks(malhas)
        ax.set_xticklabels([str(n) for n in malhas], fontsize=8.8)
        # Evita colisão horizontal entre os rótulos próximos 800 e 1000 em escala log
        rotulos_x = ax.get_xticklabels()
        if len(rotulos_x) >= 2 and malhas[-1] / malhas[-2] < 1.35:
            rotulos_x[-2].set_horizontalalignment("right")
            rotulos_x[-1].set_horizontalalignment("left")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        # Garante ao menos duas marcas principais legíveis no eixo y logarítmico
        ymin_ax, ymax_ax = ax.get_ylim()
        if np.log10(ymax_ax / ymin_ax) < 1.7:
            from matplotlib.ticker import LogLocator, FuncFormatter
            ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, which="both", alpha=0.28)
        if idx >= 3:
            ax.set_xlabel("Número de células $N$", fontsize=10.3)
        else:
            ax.set_xlabel("$N$", fontsize=9.8)
        if idx % 3 == 0:
            ax.set_ylabel("Erro discreto", fontsize=10.5)

    # 6º painel dedicado à legenda estruturada (esquemas, normas e inclinações de referência)
    ax_leg = axes[5]
    ax_leg.axis("off")
    from matplotlib.lines import Line2D

    itens_legenda = [
        Line2D([0], [0], color=cores_metodo["LF"]["color"], marker="o", lw=1.8, ms=5.5, label="Lax-Friedrichs (LF)"),
        Line2D([0], [0], color=cores_metodo["Q-LF"]["color"], marker="s", lw=1.8, ms=5.2, label="Q-Forma (Q-LF)"),
        Line2D([0], [0], color="none", label=""),
        Line2D([0], [0], color="#222222", linestyle="-", lw=1.8, label="Norma $L^1$ (linha cheia)"),
        Line2D([0], [0], color="#222222", linestyle="--", lw=1.4, label="Norma $L^2$ (tracejada)"),
        Line2D([0], [0], color="#222222", linestyle=":", lw=1.4, label="Norma $L^\\infty$ (pontilhada)"),
        Line2D([0], [0], color="none", label=""),
        Line2D([0], [0], color="#555555", linestyle=(0, (5, 3)), lw=1.1, label="Referência $\\mathcal{O}(N^{-1})$"),
        Line2D([0], [0], color="#888888", linestyle=(0, (2, 2)), lw=1.1, label="Referência $\\mathcal{O}(N^{-1/2})$"),
    ]
    ax_leg.legend(
        handles=itens_legenda,
        loc="center",
        fontsize=10.2,
        frameon=True,
        title="Esquemas, Normas e Ordens",
        title_fontsize=10.8,
    )

    fig.tight_layout()
    _salvar(fig, caminho)


def plot_fluxo_envoltoria_bl(
    lei,
    env: dict,
    caminho: str | Path,
    uL: float = 1.0,
    uR: float = 0.2,
    mostrar_inferior: bool = False,
    titulo: str | None = None,
):
    """Plota o fluxo fracionário de Buckley-Leverett e sua envoltória convexa/côncava (Oleinik).

    Segue o estilo visual do projeto (paleta ESTILO, grid suave, salvamento em PNG 200 dpi).
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    # Curva completa do fluxo fracionário em [0, 1]
    u_dom = np.linspace(0.0, 1.0, 600)
    f_dom = np.asarray(lei.f(u_dom), dtype=float)
    ax.plot(
        u_dom,
        f_dom,
        color=ESTILO["lf"]["color"],
        linestyle="-",
        lw=2.1,
        zorder=2,
        label="Fluxo fracionário $f_w(S_w)$",
    )

    # Envoltória côncava superior (relevante para injeção u_L > u_R)
    ax.plot(
        env["u_sup"],
        env["f_sup"],
        color=ESTILO["qlf"]["color"],
        linestyle="--",
        lw=2.0,
        zorder=3,
        label="Envoltória côncava superior (Oleinik)",
    )

    if mostrar_inferior:
        ax.plot(
            env["u_inf"],
            env["f_inf"],
            color="#7f7f7f",
            linestyle="-.",
            lw=1.5,
            alpha=0.85,
            zorder=2,
            label="Envoltória convexa inferior",
        )

    # Ponto de inflexão exato de f_w(S_w) em [0, 1]
    u_infl = env["u_infl"]
    f_infl = env["f_infl"]
    ax.plot(
        u_infl,
        f_infl,
        marker="D",
        linestyle="None",
        color="#ff7f0e",
        mec="black",
        ms=6.0,
        zorder=5,
        label=f"Ponto de inflexão ($S_{{\\mathrm{{infl}}}} \\approx {u_infl:.3f}$)",
    )

    # Estado intermediário de choque u* (tangência de Welge)
    u_star = env.get("u_estrela")
    f_star = env.get("f_estrela")
    vel_choque = env.get("vel_choque")
    if u_star is not None and f_star is not None:
        ax.plot(
            u_star,
            f_star,
            marker="o",
            linestyle="None",
            color="#2ca02c",
            mec="black",
            ms=6.4,
            zorder=6,
            label=f"Estado de choque ($S^* \\approx {u_star:.3f},\\, s \\approx {vel_choque:.3f}$)",
        )
        # Guia vertical discreta até S*
        ax.vlines(u_star, 0.0, f_star, color="#2ca02c", linestyle=":", lw=1.1, alpha=0.8, zorder=1)
        ax.annotate(
            f"Tangência de Welge\n$S^* \\approx {u_star:.3f}$",
            xy=(u_star, f_star),
            xytext=(min(0.68, u_star + 0.08), max(0.22, f_star - 0.28)),
            arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.2},
            fontsize=9.2,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#2ca02c", "alpha": 0.9},
        )

    # Destaque dos estados extremos S_R e S_L quando o intervalo é subconjunto de [0, 1]
    if uR > 0.0 or uL < 1.0:
        fR = float(lei.f(np.array([uR]))[0])
        fL = float(lei.f(np.array([uL]))[0])
        ax.plot(
            [uR, uL],
            [fR, fL],
            marker="s",
            linestyle="None",
            color="black",
            ms=5.2,
            zorder=6,
            label=f"Estados de Riemann ($S_R={uR:g},\\, S_L={uL:g}$)",
        )

    # Anotação do ponto de inflexão posicionada sem sobrepor a curva
    ax.annotate(
        f"Inflexão\n($S_w \\approx {u_infl:.3f}$)",
        xy=(u_infl, f_infl),
        xytext=(max(0.03, u_infl - 0.27), min(0.86, f_infl + 0.25)),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.1},
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    if titulo is None:
        titulo = f"{lei.nome} — Fluxo Fracionário e Envoltória Convexa ($S_L={uL:g},\\, S_R={uR:g}$)"

    ax.set_title(titulo, fontsize=11.0)
    ax.set_xlabel("Saturação da água $S_w$")
    ax.set_ylabel("Fluxo fracionário $f_w(S_w)$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.03)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)

    fig.tight_layout()
    _salvar(fig, caminho)


def plot_painel_refinamento_bl(
    prob,
    perfis: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    malhas_painel: list[int] | tuple[int, ...],
    tf: float,
    caminho: str | Path,
):
    """Plota painel 2x2 comparando os perfis completos (sem zoom) para malhas refinadas (ex.: N=200, 400, 800, 1000)."""
    from leicons.problemas import envoltoria_convexa_fluxo
    from matplotlib.lines import Line2D

    n_paineis = len(malhas_painel)
    if n_paineis == 4:
        fig, axes_2d = plt.subplots(2, 2, figsize=(10.6, 7.4), sharex=True, sharey=True)
        axes = axes_2d.ravel()
    else:
        fig, axes_raw = plt.subplots(1, n_paineis, figsize=(3.6 * n_paineis, 3.8), sharey=True)
        axes = [axes_raw] if n_paineis == 1 else list(axes_raw)

    xlim = prob.x_lim
    x_fino = np.linspace(xlim[0], xlim[1], 1400)
    u0_fino = prob.u0(x_fino)
    u_ex = prob.solucao_exata(x_fino, tf)

    env = envoltoria_convexa_fluxo(prob.lei, u_min=prob.uR, u_max=prob.uL)
    u_star = env["u_estrela"]
    s_choque = env["vel_choque"]
    xs = (prob.x0 + s_choque * tf) if s_choque is not None else None

    u_min, u_max = _limites_u(prob)
    margem = 0.14 * max(0.8, u_max - u_min)

    estilo_lf_p = {**ESTILO["lf"], "lw": 1.3, "ms": 3.1}
    estilo_qlf_p = {**ESTILO["qlf"], "lw": 1.4, "ms": 3.0}

    for idx, (ax, N) in enumerate(zip(axes, malhas_painel)):
        x, u_lf, u_qlf = perfis[N]
        passo = _passo_marcadores(x, xlim, densidade=22)

        ax.plot(x_fino, u0_fino, label="dado inicial $S_w(x,0)$", **ESTILO["inicial"])
        ax.plot(x_fino, u_ex, label="solução exata", **ESTILO["exata"])
        ax.plot(x, u_lf, markevery=(0, passo), label="Lax-Friedrichs (LF)", **estilo_lf_p)
        ax.plot(x, u_qlf, markevery=(passo // 2, passo), label="Q-Forma (Q-LF)", **estilo_qlf_p)

        if xs is not None:
            ax.axvline(xs, color="#2ca02c", linestyle=":", lw=1.25, zorder=1)
        if u_star is not None:
            ax.axhline(u_star, color="#ff7f0e", linestyle="--", lw=1.05, alpha=0.85, zorder=1)

        ax.set_xlim(*xlim)
        ax.set_ylim(max(0.0, u_min - margem), u_max + margem)
        ax.set_title(f"$N = {N}$ ($\\Delta x = {(xlim[1] - xlim[0]) / N:.4g}$)", fontsize=10.8)

        if n_paineis == 4:
            if idx >= 2:
                ax.set_xlabel("$x$")
            if idx % 2 == 0:
                ax.set_ylabel("$S_w(x, t)$")
        else:
            ax.set_xlabel("$x$")
            if idx == 0:
                ax.set_ylabel("$S_w(x, t)$")

    handles, labels = axes[0].get_legend_handles_labels()
    if xs is not None:
        handles.append(Line2D([0], [0], color="#2ca02c", linestyle=":", lw=1.3))
        labels.append(f"frente $x_s = {xs:.3f}$")
    if u_star is not None:
        handles.append(Line2D([0], [0], color="#ff7f0e", linestyle="--", lw=1.1))
        labels.append(f"$S^* = {u_star:.3f}$")

    fig.suptitle(
        f"Buckley–Leverett ($M=2$) — Evolução dos Perfis com o Refinamento de Malha ($t={tf:g}$)",
        fontsize=12.2,
        y=0.99,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        fontsize=9.2,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.885))
    _salvar(fig, caminho)


def plot_convergencia_bl(
    linhas_resumo: list[dict],
    malhas: list[int],
    caminho: str | Path,
):
    """Plota o decaimento log-log dos erros L1, L2 e Linf em função de N para Buckley-Leverett."""
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.4, 4.9))

    estilos_norma = {
        "L1": {"linestyle": "-", "lw": 1.9, "alpha": 1.0},
        "L2": {"linestyle": "--", "lw": 1.45, "alpha": 0.9},
        "Linf": {"linestyle": ":", "lw": 1.45, "alpha": 0.85},
    }
    cores_metodo = {
        "LF": {"color": ESTILO["lf"]["color"], "marker": "o", "ms": 5.2},
        "Q-LF": {"color": ESTILO["qlf"]["color"], "marker": "s", "ms": 4.9},
    }

    n_arr = np.asarray(malhas, dtype=float)
    vals_l1 = []
    vals_l2 = []

    for metodo in ("LF", "Q-LF"):
        registros = [r for r in linhas_resumo if r["metodo"] == metodo]
        registros.sort(key=lambda r: r["N"])
        ns = np.array([r["N"] for r in registros], dtype=float)

        for norma in ("L1", "L2", "Linf"):
            ys = np.array([r[norma] for r in registros], dtype=float)
            if norma == "L1":
                vals_l1.extend(ys)
            elif norma == "L2":
                vals_l2.extend(ys)
            ax.loglog(
                ns,
                ys,
                color=cores_metodo[metodo]["color"],
                marker=cores_metodo[metodo]["marker"],
                ms=cores_metodo[metodo]["ms"] if norma == "L1" else 3.8,
                **estilos_norma[norma],
            )

    # Retas de referência O(N^-1) ancorada abaixo de L1 e O(N^-1/2) ancorada junto a L2
    if vals_l1:
        y_base = min(vals_l1) * 0.72
        ref_1 = y_base * (n_arr[-1] / n_arr) ** 1.0
        ax.loglog(n_arr, ref_1, color="#555555", linestyle=(0, (5, 3)), lw=1.15, alpha=0.72, zorder=1)
    if vals_l2:
        y_top = max(vals_l2) * 1.25
        ref_meio = y_top * (n_arr[0] / n_arr) ** 0.5
        ax.loglog(n_arr, ref_meio, color="#888888", linestyle=(0, (2, 2)), lw=1.15, alpha=0.72, zorder=1)

    ax.set_title("Buckley–Leverett ($M=2$, $t=0.25$) — Convergência dos Erros Discretos", fontsize=11.3)
    ax.set_xlim(malhas[0] * 0.88, malhas[-1] * 1.14)
    if vals_l1:
        ymin_cur, ymax_cur = ax.get_ylim()
        ax.set_ylim(min(vals_l1) * 0.17, ymax_cur * 1.15)
    ax.set_xticks(malhas)
    ax.set_xticklabels([str(n) for n in malhas], fontsize=9.5)
    rotulos_x = ax.get_xticklabels()
    if len(rotulos_x) >= 2 and malhas[-1] / malhas[-2] < 1.35:
        rotulos_x[-2].set_horizontalalignment("right")
        rotulos_x[-1].set_horizontalalignment("left")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(True, which="both", alpha=0.28)
    ax.set_xlabel("Número de células $N$")
    ax.set_ylabel("Erro discreto")

    itens_legenda = [
        Line2D([0], [0], color=cores_metodo["LF"]["color"], marker="o", lw=1.8, ms=5.2, label="Lax-Friedrichs (LF)"),
        Line2D([0], [0], color=cores_metodo["Q-LF"]["color"], marker="s", lw=1.8, ms=4.9, label="Q-Forma (Q-LF)"),
        Line2D([0], [0], color="#222222", linestyle="-", lw=1.8, label="Norma $L^1$"),
        Line2D([0], [0], color="#222222", linestyle="--", lw=1.4, label="Norma $L^2$"),
        Line2D([0], [0], color="#222222", linestyle=":", lw=1.4, label="Norma $L^\\infty$"),
        Line2D([0], [0], color="#555555", linestyle=(0, (5, 3)), lw=1.15, label="Referência $\\mathcal{O}(N^{-1})$"),
        Line2D([0], [0], color="#888888", linestyle=(0, (2, 2)), lw=1.15, label="Referência $\\mathcal{O}(N^{-1/2})$"),
    ]
    ax.legend(handles=itens_legenda, loc="lower left", ncol=2, fontsize=8.7, frameon=True)

    fig.tight_layout()
    _salvar(fig, caminho)


def plot_fluxos_regimes_m(
    valores_m: list[float],
    caminho: str | Path,
    uL: float = 1.0,
    uR: float = 0.2,
    m_crit: float | None = None,
):
    """Plota em 1x2: (a) família de curvas f_w(S_w; M) e tangências de Welge; (b) diagramas exatos vs M."""
    from leicons.problemas import criar_buckley_leverett, envoltoria_convexa_fluxo
    from matplotlib.lines import Line2D

    fig, (ax_f, ax_r) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    cmap = plt.cm.viridis(np.linspace(0.08, 0.93, len(valores_m)))
    u_dom = np.linspace(0.0, 1.0, 700)

    # Lugar geométrico dos pontos de inflexão (paramétrico em r = S / (1 - S))
    s_infl_curva = np.linspace(0.04, 0.96, 400)
    r_curva = s_infl_curva / (1.0 - s_infl_curva)
    m_infl_curva = (3.0 * r_curva + 1.0) / ((r_curva ** 2) * (r_curva + 3.0))
    f_infl_curva = (m_infl_curva * s_infl_curva ** 2) / (
        m_infl_curva * s_infl_curva ** 2 + (1.0 - s_infl_curva) ** 2
    )
    ax_f.plot(
        s_infl_curva,
        f_infl_curva,
        color="#666666",
        linestyle=":",
        lw=1.3,
        alpha=0.85,
        zorder=2,
        label="Lugar das inflexões $(S_{\\mathrm{infl}}, f_w)$",
    )
    ax_f.axvline(uR, color="#888888", linestyle="--", lw=1.0, alpha=0.7, zorder=1)

    for cor, M in zip(cmap, valores_m):
        lei = criar_buckley_leverett(mu_w=1.0, mu_o=M)
        f_dom = np.asarray(lei.f(u_dom), dtype=float)
        env = envoltoria_convexa_fluxo(lei, u_min=uR, u_max=uL, n_pontos=2000)
        u_star = env["u_estrela"]
        fR = float(lei.f(np.array([uR]))[0])

        ax_f.plot(u_dom, f_dom, color=cor, lw=1.95, zorder=3, label=f"$M = {M:g}$")
        ax_f.plot(uR, fR, marker="s", color=cor, mec="black", ms=4.2, zorder=5)

        if u_star is not None:
            f_star = float(lei.f(np.array([u_star]))[0])
            ax_f.plot(
                [uR, u_star],
                [fR, f_star],
                color=cor,
                linestyle="--",
                lw=1.35,
                alpha=0.95,
                zorder=4,
            )
            ax_f.plot(u_star, f_star, marker="o", color=cor, mec="black", ms=5.2, zorder=6)

    ax_f.text(
        uR + 0.015,
        0.93,
        f"$S_R = {uR:g}$",
        fontsize=9.0,
        color="#444444",
        va="top",
    )
    ax_f.set_title("(a) Fluxo fracionário $f_w(S_w; M)$ e cordas de Welge", fontsize=10.9)
    ax_f.set_xlabel("Saturação de água $S_w$")
    ax_f.set_ylabel("Fluxo fracionário $f_w(S_w)$")
    ax_f.set_xlim(0.0, 1.0)
    ax_f.set_ylim(0.0, 1.03)
    handles_f, labels_f = ax_f.get_legend_handles_labels()
    handles_f.append(
        Line2D([0], [0], color="#444444", linestyle="--", marker="o", mec="black", ms=4.8, lw=1.3)
    )
    labels_f.append("Corda de choque e $S^*(M)$")
    ax_f.legend(handles=handles_f, labels=labels_f, loc="lower right", fontsize=8.3, frameon=True)

    # ---- Painel (b): variação contínua de S*, S_infl, RF_bt e velocidade s(M) ----
    m_grade = np.logspace(np.log10(0.15), np.log10(16.0), 320)
    if m_crit is None and 0.0 < uR < 0.5:
        m_crit = 1.0 / ((uR ** 2) * (3.0 - 2.0 * uR)) - 1.0

    # S_infl(M) invertido por interpolação monótona
    ordem_m = np.argsort(m_infl_curva)
    s_infl_g = np.interp(m_grade, m_infl_curva[ordem_m], s_infl_curva[ordem_m])

    if uR < 0.5:
        disc = uR ** 2 + (1.0 - 2.0 * uR) / (m_grade + 1.0)
        s_star_raw = (-uR + np.sqrt(np.maximum(0.0, disc))) / (1.0 - 2.0 * uR)
        s_star_g = np.maximum(uR, np.minimum(uL, s_star_raw))
    else:
        s_star_g = np.full_like(m_grade, uR)

    fR_g = (m_grade * uR ** 2) / (m_grade * uR ** 2 + (1.0 - uR) ** 2)
    dfR_g = (2.0 * m_grade * uR * (1.0 - uR)) / ((m_grade * uR ** 2 + (1.0 - uR) ** 2) ** 2)
    f_star_g = (m_grade * s_star_g ** 2) / (m_grade * s_star_g ** 2 + (1.0 - s_star_g) ** 2)
    vel_g = np.where(
        s_star_g > uR + 1e-10,
        (f_star_g - fR_g) / np.maximum(1e-12, s_star_g - uR),
        dfR_g,
    )
    rf_bt_g = (1.0 - fR_g) / (vel_g * (1.0 - uR))

    ax_vel = ax_r.twinx()
    ax_vel.grid(False)

    if m_crit is not None:
        ax_r.axvspan(m_crit, m_grade[-1], color="#fde8e8", alpha=0.45, zorder=0)
        ax_r.axvline(m_crit, color="#b22222", linestyle="-.", lw=1.35, zorder=2)
        ax_r.text(
            m_crit * 0.94,
            0.96,
            f"$M_{{\\mathrm{{crit}}}} = \\frac{{112}}{{13}} \\approx {m_crit:.2f}$\n(fim do choque)",
            fontsize=8.3,
            color="#8b0000",
            ha="right",
            va="top",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#d9a0a0", "alpha": 0.9},
        )

    (l_sstar,) = ax_r.semilogx(
        m_grade, s_star_g, color="#2ca02c", lw=2.1, zorder=4, label="Estado pós-choque $S^*(M)$"
    )
    (l_sinfl,) = ax_r.semilogx(
        m_grade, s_infl_g, color="#ff7f0e", linestyle="--", lw=1.7, zorder=3, label="Inflexão $S_{\\mathrm{infl}}(M)$"
    )
    (l_rf,) = ax_r.semilogx(
        m_grade, rf_bt_g, color="#1f77b4", linestyle="-", lw=1.9, zorder=4, label="Recuperação $\\mathrm{RF}_{\\mathrm{bt}}$"
    )
    ax_r.axhline(uR, color="#7f7f7f", linestyle=":", lw=1.2, zorder=1)
    ax_r.text(12.2, uR - 0.025, f"$S_R = {uR:g}$", fontsize=8.3, color="#555555", ha="center", va="top")

    (l_vel,) = ax_vel.semilogx(
        m_grade, vel_g, color="#d62728", linestyle="-.", lw=1.95, zorder=4, label="Velocidade da frente $s(M)$"
    )

    # Marca os valores discretos de M simulados
    m_pts = np.asarray(valores_m, dtype=float)
    s_pts = np.interp(m_pts, m_grade, s_star_g)
    rf_pts = np.interp(m_pts, m_grade, rf_bt_g)
    v_pts = np.interp(m_pts, m_grade, vel_g)
    ax_r.plot(m_pts, s_pts, "o", color="#2ca02c", mec="black", ms=4.8, zorder=6)
    ax_r.plot(m_pts, rf_pts, "s", color="#1f77b4", mec="black", ms=4.4, zorder=6)
    ax_vel.plot(m_pts, v_pts, "^", color="#d62728", mec="black", ms=4.8, zorder=6)

    ax_r.set_title("(b) Regimes de onda, velocidade frontal e eficiência vs. $M$", fontsize=10.9)
    ax_r.set_xlabel("Razão de viscosidades $M = \\mu_o / \\mu_w$")
    ax_r.set_ylabel("Saturação / Fração de óleo recuperada")
    ax_vel.set_ylabel("Velocidade adimensional da frente $s$", color="#b22222")
    ax_vel.tick_params(axis="y", labelcolor="#b22222")
    ax_r.set_xlim(m_grade[0], m_grade[-1])
    ax_r.set_ylim(-0.02, 1.04)
    ax_vel.set_ylim(0.55, 3.35)
    ax_r.set_xticks([0.25, 0.5, 1, 2, 5, 10])
    ax_r.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10"])
    ax_r.xaxis.set_minor_formatter(plt.NullFormatter())

    linhas_leg = [
        Line2D([0], [0], color="#2ca02c", marker="o", mec="black", ms=4.6, lw=2.0, label="Pós-choque $S^*(M)$"),
        Line2D([0], [0], color="#ff7f0e", linestyle="--", lw=1.7, label="Inflexão $S_{\\mathrm{infl}}(M)$"),
        Line2D([0], [0], color="#1f77b4", marker="s", mec="black", ms=4.3, lw=1.9, label="Recuperação $\\mathrm{RF}_{\\mathrm{bt}}(M)$"),
        Line2D([0], [0], color="#d62728", linestyle="-.", marker="^", mec="black", ms=4.6, lw=1.9, label="Velocidade $s(M)$ (eixo dir.)"),
    ]
    ax_r.legend(handles=linhas_leg, loc="lower left", fontsize=8.1, frameon=True)

    fig.tight_layout()
    _salvar(fig, caminho)


def plot_painel_perfis_m(
    casos_m: list[dict],
    N: int,
    tf: float,
    caminho: str | Path,
):
    """Plota painel 2x3 comparando os perfis S_w(x, t_f) (Exata, LF e Q-LF) para 6 valores de M."""
    from leicons.problemas import envoltoria_convexa_fluxo
    from matplotlib.lines import Line2D

    n_casos = len(casos_m)
    n_cols = 3
    n_linhas = int(np.ceil(n_casos / n_cols))
    fig, axes_2d = plt.subplots(
        n_linhas, n_cols, figsize=(12.6, 3.65 * n_linhas), sharex=True, sharey=True, squeeze=False
    )
    axes = axes_2d.ravel()

    estilo_lf_p = {**ESTILO["lf"], "lw": 1.3, "ms": 3.0}
    estilo_qlf_p = {**ESTILO["qlf"], "lw": 1.4, "ms": 2.9}

    for idx, item in enumerate(casos_m):
        ax = axes[idx]
        M = item["M"]
        prob = item["prob"]
        x, u_lf, u_qlf = item["x"], item["u_lf"], item["u_qlf"]
        xlim = prob.x_lim

        x_fino = np.linspace(xlim[0], xlim[1], 1400)
        u0_fino = prob.u0(x_fino)
        u_ex = prob.solucao_exata(x_fino, tf)

        env = envoltoria_convexa_fluxo(prob.lei, u_min=prob.uR, u_max=prob.uL, n_pontos=2000)
        u_star = env["u_estrela"]
        s_vel = env["vel_choque"]
        if u_star is None or s_vel is None:
            s_eff = float(prob.lei.df(np.array([prob.uR]))[0])
            xs = prob.x0 + s_eff * tf
            subtitulo = f"$M = {M:g}$ — Rarefação pura ($x_s = {xs:.3f}$)"
        else:
            xs = prob.x0 + s_vel * tf
            subtitulo = f"$M = {M:g}$ ($S^* = {u_star:.3f},\\; x_s = {xs:.3f}$)"

        passo = _passo_marcadores(x, xlim, densidade=20)
        ax.plot(x_fino, u0_fino, label="dado inicial $S_w(x,0)$", **ESTILO["inicial"])
        ax.plot(x_fino, u_ex, label="solução exata", **ESTILO["exata"])
        ax.plot(x, u_lf, markevery=(0, passo), label="Lax-Friedrichs (LF)", **estilo_lf_p)
        ax.plot(x, u_qlf, markevery=(passo // 2, passo), label="Q-Forma (Q-LF)", **estilo_qlf_p)

        ax.axvline(xs, color="#2ca02c", linestyle=":", lw=1.25, zorder=1)
        if u_star is not None:
            ax.axhline(u_star, color="#ff7f0e", linestyle="--", lw=1.05, alpha=0.85, zorder=1)

        ax.set_xlim(*xlim)
        ax.set_ylim(0.08, 1.12)
        ax.set_title(subtitulo, fontsize=10.3)
        if idx >= (n_linhas - 1) * n_cols:
            ax.set_xlabel("$x$")
        if idx % n_cols == 0:
            ax.set_ylabel("$S_w(x, t)$")

    for idx_extra in range(n_casos, len(axes)):
        axes[idx_extra].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#2ca02c", linestyle=":", lw=1.3))
    labels.append("frente $x_s$")
    handles.append(Line2D([0], [0], color="#ff7f0e", linestyle="--", lw=1.1))
    labels.append("platô pós-choque $S^*$")

    fig.suptitle(
        f"Buckley–Leverett — Perfis Espaciais em Função da Razão de Viscosidades $M$ ($N={N}$, $t={tf:g}$)",
        fontsize=12.2,
        y=0.99,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=len(labels),
        fontsize=9.2,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    _salvar(fig, caminho)


def plot_erros_convergencia_m(
    linhas_refinamento: list[dict],
    valores_m: list[float],
    malhas: list[int],
    caminho: str | Path,
    m_crit: float = 112.0 / 13.0,
):
    """Plota em 1x2: (a) erro L1 vs M em N=100 e N=1000; (b) ordens empíricas globais p_barra vs M."""
    from leicons.uteis import calcular_ordem_global
    from matplotlib.lines import Line2D

    fig, (ax_e, ax_p) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    m_arr = np.asarray(valores_m, dtype=float)
    n_grossa, n_fina = malhas[0], malhas[-1]

    cores = {"LF": ESTILO["lf"]["color"], "Q-LF": ESTILO["qlf"]["color"]}
    marcas = {"LF": "o", "Q-LF": "s"}

    # ---- Painel (a): Erro L1 vs M para malha grossa e refinada ----
    for metodo in ("LF", "Q-LF"):
        e_grossa = [
            next(r["L1"] for r in linhas_refinamento if np.isclose(r["M"], m) and r["N"] == n_grossa and r["metodo"] == metodo)
            for m in valores_m
        ]
        e_fina = [
            next(r["L1"] for r in linhas_refinamento if np.isclose(r["M"], m) and r["N"] == n_fina and r["metodo"] == metodo)
            for m in valores_m
        ]
        ax_e.loglog(
            m_arr, e_grossa, color=cores[metodo], marker=marcas[metodo], linestyle="-", lw=1.9, ms=5.2,
            label=f"{metodo} ($N={n_grossa}$)",
        )
        ax_e.loglog(
            m_arr, e_fina, color=cores[metodo], marker=marcas[metodo], linestyle="--", lw=1.7, ms=4.8, mfc="white",
            label=f"{metodo} ($N={n_fina}$)",
        )

    ax_e.axvline(m_crit, color="#b22222", linestyle="-.", lw=1.25, alpha=0.85, zorder=1)
    ax_e.text(
        m_crit * 0.93, 2.2e-2, "$M_{\\mathrm{crit}} \\approx 8.62$",
        color="#8b0000", fontsize=8.4, ha="right", va="center",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#d9a0a0", "alpha": 0.88},
    )
    ax_e.set_title(f"(a) Erro discreto $L^1$ vs. $M$ ($N={n_grossa}$ e $N={n_fina}$)", fontsize=10.8)
    ax_e.set_xlabel("Razão de viscosidades $M = \\mu_o / \\mu_w$")
    ax_e.set_ylabel("Erro na norma $L^1$")
    ax_e.set_xticks(valores_m)
    ax_e.set_xticklabels([f"{m:g}" for m in valores_m])
    ax_e.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_e.set_ylim(3.8e-4, 4.8e-2)
    ax_e.grid(True, which="both", alpha=0.28)
    ax_e.legend(loc="lower left", fontsize=8.5, ncol=2, frameon=True)

    # ---- Painel (b): Ordem empírica global p_barra vs M ----
    estilos_norma = {
        "L1": {"linestyle": "-", "lw": 1.9},
        "L2": {"linestyle": "--", "lw": 1.45},
        "Linf": {"linestyle": ":", "lw": 1.5},
    }
    for metodo in ("LF", "Q-LF"):
        for norma in ("L1", "L2", "Linf"):
            ordens = []
            for m in valores_m:
                regs = [r for r in linhas_refinamento if np.isclose(r["M"], m) and r["metodo"] == metodo]
                regs.sort(key=lambda r: r["N"])
                ordens.append(calcular_ordem_global([r["N"] for r in regs], [r[norma] for r in regs]))
            ax_p.semilogx(
                m_arr,
                ordens,
                color=cores[metodo],
                marker=marcas[metodo],
                ms=5.0 if norma == "L1" else 3.9,
                **estilos_norma[norma],
            )

    ax_p.axhline(0.0, color="gray", lw=0.8, alpha=0.65, zorder=0)
    ax_p.axvline(m_crit, color="#b22222", linestyle="-.", lw=1.25, alpha=0.85, zorder=1)
    ax_p.set_title("(b) Ordem empírica global $\\bar{p}$ vs. $M$ ($N \\in [100, 1000]$)", fontsize=10.8)
    ax_p.set_xlabel("Razão de viscosidades $M = \\mu_o / \\mu_w$")
    ax_p.set_ylabel("Ordem empírica global $\\bar{p}$")
    ax_p.set_xticks(valores_m)
    ax_p.set_xticklabels([f"{m:g}" for m in valores_m])
    ax_p.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_p.set_ylim(-0.40, 1.16)
    ax_p.grid(True, which="both", alpha=0.28)

    itens_p = [
        Line2D([0], [0], color=cores["LF"], marker="o", lw=1.8, ms=5.0, label="LF"),
        Line2D([0], [0], color=cores["Q-LF"], marker="s", lw=1.8, ms=4.8, label="Q-LF"),
        Line2D([0], [0], color="#222222", linestyle="-", lw=1.8, label="$\\bar{p}_{L^1}$"),
        Line2D([0], [0], color="#222222", linestyle="--", lw=1.45, label="$\\bar{p}_{L^2}$"),
        Line2D([0], [0], color="#222222", linestyle=":", lw=1.5, label="$\\bar{p}_{L^\\infty}$"),
    ]
    ax_p.legend(handles=itens_p, loc="upper left", ncol=3, fontsize=8.4, frameon=True)

    fig.tight_layout()
    _salvar(fig, caminho)
