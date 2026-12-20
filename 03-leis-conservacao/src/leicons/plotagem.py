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
