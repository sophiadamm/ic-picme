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
    # Malha fina na janela visível para representar saltos e quinas da solução exata com nitidez
    x_fino = np.linspace(xlim[0], xlim[1], 1200)
    if mostrar_inicial:
        ax.plot(x_fino, prob.u0(x_fino), label="dado inicial $u_0(x)$", **ESTILO["inicial"])
    ax.plot(x_fino, prob.solucao_exata(x_fino, tf), label="solução exata", **ESTILO["exata"])

    passo = _passo_marcadores(x, xlim, densidade=24)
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

    u_min = min(prob.uL, prob.uR)
    u_max = max(prob.uL, prob.uR)
    margem = 0.16 * max(1.0, u_max - u_min)

    ax.axhline(0.0, color="gray", lw=0.7, alpha=0.6, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(u_min - margem, u_max + margem)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x, t)$")
    ax.set_title(titulo)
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
