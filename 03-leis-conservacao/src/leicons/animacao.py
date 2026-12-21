from pathlib import Path
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np

from leicons.plotagem import (
    ESTILO,
    _configurar_ticks_pi,
    _limites_u,
    _passo_marcadores,
)


def _ponto_quebra(prob) -> float | None:
    """Calcula a posição euleriana x_b onde ocorre o wave breaking em t = t_b."""
    if prob.t_quebra is None:
        return None

    xL, xR = prob.x_lim
    h = 1e-4 * max(1.0, xR - xL)

    def alpha(y: np.ndarray | float) -> np.ndarray:
        return np.asarray(prob.lei.df(prob._u0_estendido(np.asarray(y, dtype=float))), dtype=float)

    def d_alpha(y: np.ndarray | float, passo: float = h) -> np.ndarray:
        return (
            -alpha(y + 2.0 * passo)
            + 8.0 * alpha(y + passo)
            - 8.0 * alpha(y - passo)
            + alpha(y - 2.0 * passo)
        ) / (12.0 * passo)

    n_grade = 4000
    xs = np.linspace(xL, xR, n_grade + 1)
    dx = (xR - xL) / n_grade
    k = int(np.argmin(d_alpha(xs)))

    a = max(xL, float(xs[k]) - 2.0 * dx)
    b = min(xR, float(xs[k]) + 2.0 * dx)
    razao_aurea = 0.5 * (np.sqrt(5.0) - 1.0)
    c = b - razao_aurea * (b - a)
    d = a + razao_aurea * (b - a)
    fc = float(d_alpha(c))
    fd = float(d_alpha(d))

    for _ in range(45):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - razao_aurea * (b - a)
            fc = float(d_alpha(c))
        else:
            a, c, fc = c, d, fd
            d = a + razao_aurea * (b - a)
            fd = float(d_alpha(d))

    x0_quebra = 0.5 * (a + b)
    a0_quebra = float(alpha(x0_quebra))
    x_b = x0_quebra + a0_quebra * prob.t_quebra
    if prob.bc == "wrap":
        x_b = xL + float(np.mod(x_b - xL, xR - xL))
    return float(x_b)


def _posicao_choque(
    prob,
    t: float,
    x_fino: np.ndarray,
    u_ex: np.ndarray,
    x_b: float | None = None,
) -> float:
    """Localiza com precisão sub-malha a frente de choque x_s(t) para t >= t_b."""
    if prob.t_quebra is not None and x_b is not None and np.isclose(t, prob.t_quebra, rtol=0.0, atol=1e-7):
        return float(x_b)

    idx = int(np.argmin(np.diff(u_ex)))
    i_esq = max(0, idx - 2)
    i_dir = min(len(x_fino) - 1, idx + 3)
    x_loc = np.linspace(x_fino[i_esq], x_fino[i_dir], 201)
    u_loc = prob.solucao_exata(x_loc, t)
    k = int(np.argmin(np.diff(u_loc)))
    return float(0.5 * (x_loc[k] + x_loc[k + 1]))


def animar_evolucao_suave(
    prob,
    quadros: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    N: int,
    caminho: str | Path,
    fps: int = 15,
    n_carac: int = 52,
    pausa_inicio: int = 6,
    pausa_quebra: int = 12,
    pausa_fim: int = 14,
):
    """Gera animação (.gif) em painel duplo:
    - Painel superior: evolução do perfil u(x, t) (Exata, LF e Q-LF).
    - Painel inferior: plano de características (x x t), ponto de quebra (x_b, t_b)
      e formação/propagação da trajetória do choque x_s(t).
    """
    if not quadros:
        raise ValueError("A lista 'quadros' não pode estar vazia.")

    xlim = prob.x_lim
    xL, xR = xlim
    largura = xR - xL
    tf_max = float(quadros[-1][0])
    tb = prob.t_quebra
    xb = _ponto_quebra(prob)

    # Pré-cálculo da solução exata e da posição do choque em cada quadro único
    x_fino = np.linspace(xL, xR, 1200)
    u0_fino = prob.u0(x_fino)
    u_ex_quadros = [prob.solucao_exata(x_fino, t_inst) for t_inst, _, _, _ in quadros]
    xs_quadros = [
        _posicao_choque(prob, t_inst, x_fino, u_ex, x_b=xb)
        if (tb is not None and t_inst >= tb - 1e-9)
        else None
        for (t_inst, _, _, _), u_ex in zip(quadros, u_ex_quadros)
    ]

    # Trajetória contínua de referência do choque x_s(tau) para tau in [t_b, tf_max]
    if tb is not None and tf_max >= tb:
        t_choque_grade = np.linspace(tb, tf_max, 140)
        x_choque_grade = np.empty_like(t_choque_grade)
        for i, tau in enumerate(t_choque_grade):
            if i == 0 and xb is not None:
                x_choque_grade[i] = xb
            else:
                u_tau = prob.solucao_exata(x_fino, float(tau))
                x_choque_grade[i] = _posicao_choque(prob, float(tau), x_fino, u_tau, x_b=xb)
    else:
        t_choque_grade = np.array([], dtype=float)
        x_choque_grade = np.array([], dtype=float)

    # Família de retas características x(t) = x_0 + f'(u_0(x_0)) * t
    amostra_u0 = prob.u0(np.linspace(xL, xR, 1025))
    a_max = float(np.max(np.abs(prob.lei.df(amostra_u0))))
    margem_x = a_max * tf_max
    n_total_carac = max(n_carac, int(round(n_carac * (largura + 2.0 * margem_x) / largura)))
    x0_carac = np.linspace(xL - margem_x, xR + margem_x, n_total_carac)
    a0_carac = np.asarray(prob.lei.df(prob._u0_estendido(x0_carac)), dtype=float)

    # Figura com dois painéis empilhados compartilhando o mesmo eixo espacial x
    fig, (ax_u, ax_xt) = plt.subplots(
        2,
        1,
        figsize=(7.8, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.14},
    )

    # ------------------- Painel superior: perfil u(x, t) -------------------
    t0, x_malha, u_lf_0, u_qlf_0 = quadros[0]
    passo = _passo_marcadores(x_malha, xlim, densidade=24)

    ax_u.plot(x_fino, u0_fino, label="dado inicial $u_0(x)$", **ESTILO["inicial"])
    (linha_ex,) = ax_u.plot(x_fino, u_ex_quadros[0], label="solução exata", **ESTILO["exata"])
    (linha_lf,) = ax_u.plot(
        x_malha,
        u_lf_0,
        markevery=(0, passo),
        label="Lax-Friedrichs (LF)",
        **ESTILO["lf"],
    )
    (linha_qlf,) = ax_u.plot(
        x_malha,
        u_qlf_0,
        markevery=(passo // 2, passo),
        label="Q-Forma (Q-LF)",
        **ESTILO["qlf"],
    )
    linha_xs_u = ax_u.axvline(
        xb if xb is not None else xL,
        color="#2ca02c",
        linestyle=":",
        lw=1.5,
        zorder=1,
        visible=False,
    )

    u_min, u_max = _limites_u(prob)
    margem_u = 0.16 * max(1.0, u_max - u_min)
    ax_u.axhline(0.0, color="gray", lw=0.7, alpha=0.6, zorder=0)
    ax_u.set_xlim(*xlim)
    ax_u.set_ylim(u_min - margem_u, u_max + margem_u)
    ax_u.set_ylabel("$u(x, t)$")
    ax_u.tick_params(labelbottom=False)

    # ----------- Painel inferior: características no plano (x x t) ---------
    t_topo = tf_max * 1.045
    seg_fundo = np.stack(
        [
            np.column_stack([x0_carac, np.zeros_like(x0_carac)]),
            np.column_stack([x0_carac + a0_carac * t_topo, np.full_like(x0_carac, t_topo)]),
        ],
        axis=1,
    )
    ax_xt.add_collection(
        LineCollection(seg_fundo, colors="#b0b7c0", linewidths=0.7, alpha=0.38, zorder=1)
    )

    seg_ativas = np.stack(
        [
            np.column_stack([x0_carac, np.zeros_like(x0_carac)]),
            np.column_stack([x0_carac + a0_carac * t0, np.full_like(x0_carac, t0)]),
        ],
        axis=1,
    )
    colecao_ativas = LineCollection(
        seg_ativas,
        colors="#3b5b84",
        linewidths=1.0,
        alpha=0.78,
        zorder=2,
        label=r"características $x_0 + f'(u_0(x_0))\,t$",
    )
    ax_xt.add_collection(colecao_ativas)

    if tb is not None:
        rel_tb = "=" if np.isclose(tb, round(tb, 2), atol=1e-9) else "\\approx"
        ax_xt.axhline(
            tb,
            color="#ff7f0e",
            linestyle="--",
            lw=1.15,
            alpha=0.9,
            zorder=3,
            label=f"tempo de quebra $t_b {rel_tb} {tb:.3g}$",
        )
        if xb is not None and xL <= xb <= xR:
            ax_xt.plot(
                xb,
                tb,
                marker="o",
                linestyle="None",
                color="#ff7f0e",
                mec="black",
                ms=5.8,
                zorder=6,
            )

    if t_choque_grade.size > 0:
        x_prev = x_choque_grade.copy()
        t_prev = t_choque_grade.copy()
        saltos_prev = np.where(np.abs(np.diff(x_prev)) > 0.5 * largura)[0]
        if saltos_prev.size > 0:
            x_prev = np.insert(x_prev, saltos_prev + 1, np.nan)
            t_prev = np.insert(t_prev, saltos_prev + 1, np.nan)
        ax_xt.plot(
            x_prev,
            t_prev,
            color="#2ca02c",
            linestyle=":",
            lw=1.4,
            alpha=0.75,
            zorder=3,
        )

    (linha_choque_xt,) = ax_xt.plot(
        [],
        [],
        color="#2ca02c",
        linestyle="-",
        lw=2.2,
        zorder=5,
        label="choque $x_s(t)$",
    )
    (ponto_choque_xt,) = ax_xt.plot(
        [],
        [],
        marker="o",
        linestyle="None",
        color="#2ca02c",
        mec="black",
        ms=5.5,
        zorder=7,
    )
    linha_tempo_xt = ax_xt.axhline(
        t0,
        color="#111111",
        linestyle="-",
        lw=1.35,
        zorder=4,
        label="instante atual $t$",
    )

    ax_xt.set_xlim(*xlim)
    ax_xt.set_ylim(0.0, t_topo)
    _configurar_ticks_pi(ax_xt, xlim)
    ax_xt.set_xlabel("$x$")
    ax_xt.set_ylabel("$t$")
    ax_xt.legend(loc="upper left", fontsize=8.4, framealpha=0.9)

    # Título geral e legenda superior unificada das curvas de u(x, t)
    if tb is not None:
        rel_tb = "=" if np.isclose(tb, round(tb, 2), atol=1e-9) else "\\approx"
        info_tb = f", $t_b {rel_tb} {tb:.3g}$"
    else:
        info_tb = ""

    fig.suptitle(
        f"{prob.nome} — Evolução Temporal e Características ($N={N}${info_tb})",
        fontsize=12.2,
        y=0.985,
    )
    handles_u, labels_u = ax_u.get_legend_handles_labels()
    fig.legend(
        handles_u,
        labels_u,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=len(labels_u),
        fontsize=9.0,
        frameon=True,
    )
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.08, top=0.855, hspace=0.15)

    def _rotulo_estagio(t_inst: float, xs_val: float | None) -> str:
        if tb is None:
            return f"$t = {t_inst:.3f}$"
        if np.isclose(t_inst, tb, rtol=0.0, atol=1e-3):
            rel = "=" if np.isclose(tb, round(tb, 2), atol=1e-9) else "\\approx"
            return f"Wave breaking — cruzamento das características ($t = t_b {rel} {t_inst:.3f}$)"
        if t_inst < tb:
            return f"Pré-quebra — perfil suave ($t = {t_inst:.3f} < t_b$)"
        info_xs = f", $x_s \\approx {xs_val:.2f}$" if xs_val is not None else ""
        return f"Pós-choque — propagação e dissipação ($t = {t_inst:.3f} > t_b${info_xs})"

    # Roteiro de índices com pausas curtas em t = 0, t = t_b e t = tf_max
    roteiro: list[int] = [0] * max(0, pausa_inicio)
    idx_quebra = None
    if tb is not None:
        tempos_arr = np.array([q[0] for q in quadros], dtype=float)
        cand = int(np.argmin(np.abs(tempos_arr - tb)))
        if np.isclose(tempos_arr[cand], tb, rtol=0.0, atol=1e-3):
            idx_quebra = cand

    for idx in range(len(quadros)):
        roteiro.append(idx)
        if idx == idx_quebra:
            roteiro.extend([idx] * max(0, pausa_quebra))
    roteiro.extend([len(quadros) - 1] * max(0, pausa_fim))

    def _atualizar(idx_quadro: int):
        t_inst, _, u_lf, u_qlf = quadros[idx_quadro]
        u_ex = u_ex_quadros[idx_quadro]
        xs_val = xs_quadros[idx_quadro]

        linha_ex.set_ydata(u_ex)
        linha_lf.set_ydata(u_lf)
        linha_qlf.set_ydata(u_qlf)
        ax_u.set_title(_rotulo_estagio(t_inst, xs_val), fontsize=10.5)

        # Atualiza segmentos ativos das características até o tempo atual t_inst
        seg_ativas[:, 1, 0] = x0_carac + a0_carac * t_inst
        seg_ativas[:, 1, 1] = t_inst
        colecao_ativas.set_segments(seg_ativas)
        linha_tempo_xt.set_ydata([t_inst, t_inst])

        if tb is not None and xs_val is not None and t_inst >= tb - 1e-9:
            if xL <= xs_val <= xR:
                linha_xs_u.set_xdata([xs_val, xs_val])
                linha_xs_u.set_visible(True)
            else:
                linha_xs_u.set_visible(False)

            mascara = t_choque_grade <= t_inst + 1e-12
            t_curva = np.append(t_choque_grade[mascara], t_inst)
            x_curva = np.append(x_choque_grade[mascara], xs_val)
            # Evita traço horizontal espúrio caso o choque atravesse fronteira periódica
            saltos = np.where(np.abs(np.diff(x_curva)) > 0.5 * largura)[0]
            if saltos.size > 0:
                x_curva = np.insert(x_curva, saltos + 1, np.nan)
                t_curva = np.insert(t_curva, saltos + 1, np.nan)

            linha_choque_xt.set_data(x_curva, t_curva)
            ponto_choque_xt.set_data([xs_val], [t_inst])
            ponto_choque_xt.set_visible(True)
        else:
            linha_xs_u.set_visible(False)
            linha_choque_xt.set_data([], [])
            ponto_choque_xt.set_data([], [])
            ponto_choque_xt.set_visible(False)

        return (
            linha_ex,
            linha_lf,
            linha_qlf,
            linha_xs_u,
            colecao_ativas,
            linha_tempo_xt,
            linha_choque_xt,
            ponto_choque_xt,
        )

    _atualizar(0)
    anim = FuncAnimation(
        fig,
        _atualizar,
        frames=roteiro,
        interval=round(1000 / max(1, fps)),
        blit=False,
    )

    destino = Path(caminho).with_suffix(".gif")
    destino.parent.mkdir(parents=True, exist_ok=True)
    # Desativa savefig.bbox='tight' durante a gravação para manter dimensões fixas em todos os quadros
    with plt.rc_context({"savefig.bbox": None}):
        anim.save(destino, writer=PillowWriter(fps=fps), dpi=140)
    plt.close(fig)
    return destino


def animar_evolucao_bl(
    prob,
    quadros: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    N: int,
    caminho: str | Path,
    t_destaque: float | None = 0.25,
    fps: int = 15,
    n_carac_fundo: int = 26,
    n_carac_leque: int = 18,
    pausa_inicio: int = 6,
    pausa_destaque: int = 10,
    pausa_fim: int = 14,
):
    """Gera animação (.gif) em painel duplo para o Problema de Riemann de Buckley-Leverett:
    - Painel superior: evolução da onda composta S_w(x, t) (Exata, LF e Q-LF), platô S* e frente x_s(t).
    - Painel inferior: diagrama (x x t) com leque de rarefação centrado em x_0, características do
      reservatório absorvidas pelo choque e trajetória da frente x_s(t) = x_0 + s t.
    """
    from leicons.problemas import envoltoria_convexa_fluxo

    if not quadros:
        raise ValueError("A lista 'quadros' não pode estar vazia.")

    xlim = prob.x_lim
    xL, xR = xlim
    tf_max = float(quadros[-1][0])
    dx_malha = (xR - xL) / N

    env = envoltoria_convexa_fluxo(prob.lei, u_min=prob.uR, u_max=prob.uL)
    u_star = float(env["u_estrela"])
    s_choque = float(env["vel_choque"])
    a_L = float(prob.lei.df(np.array([prob.uL]))[0])
    a_R = float(prob.lei.df(np.array([prob.uR]))[0])

    # Pré-cálculo da solução exata (malha fina para o gráfico e centros celulares para erro L1 ao vivo)
    x_fino = np.linspace(xL, xR, 1200)
    u0_fino = prob.u0(x_fino)
    x_malha = quadros[0][1]
    u_ex_quadros = [prob.solucao_exata(x_fino, t_inst) for t_inst, _, _, _ in quadros]
    erros_l1 = [
        (
            float(np.sum(np.abs(u_lf - prob.solucao_exata(x_malha, t_inst))) * dx_malha),
            float(np.sum(np.abs(u_qlf - prob.solucao_exata(x_malha, t_inst))) * dx_malha),
        )
        for t_inst, _, u_lf, u_qlf in quadros
    ]

    # Famílias de características no plano (x, t):
    # 1) Características do estado inicial (x0_i < x0 com vel. a_L; x0_i > x0 com vel. a_R até colidir com o choque)
    n_esq = max(3, int(round(n_carac_fundo * (prob.x0 - xL) / (xR - xL))))
    x0_esq = np.linspace(xL, prob.x0, n_esq, endpoint=False)
    x0_dir = np.linspace(prob.x0 + 0.02 * (xR - xL), xR, n_carac_fundo)
    x0_amb = np.concatenate([x0_esq, x0_dir])
    a_amb = np.where(x0_amb < prob.x0, a_L, a_R)
    # Tempo em que cada característica à direita atinge o choque x0 + s*t = x0_i + a_R*t
    t_colisao = np.where(
        (x0_amb > prob.x0) & (s_choque > a_R + 1e-12),
        (x0_amb - prob.x0) / (s_choque - a_R),
        np.inf,
    )

    # 2) Leque de rarefação centrado em x0: saturações S in [S*, S_L] com velocidades f'_w(S) in [a_L, s]
    s_leque = np.linspace(u_star, prob.uL, n_carac_leque)
    a_leque = np.asarray(prob.lei.df(s_leque), dtype=float)

    # Figura em painel duplo compartilhando x
    fig, (ax_u, ax_xt) = plt.subplots(
        2,
        1,
        figsize=(7.8, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.14},
    )

    # ------------------- Painel superior: perfil S_w(x, t) ------------------
    t0, _, u_lf_0, u_qlf_0 = quadros[0]
    passo = _passo_marcadores(x_malha, xlim, densidade=25)

    ax_u.plot(x_fino, u0_fino, label="dado inicial $S_w(x,0)$", **ESTILO["inicial"])
    (linha_ex,) = ax_u.plot(x_fino, u_ex_quadros[0], label="solução exata", **ESTILO["exata"])
    (linha_lf,) = ax_u.plot(
        x_malha,
        u_lf_0,
        markevery=(0, passo),
        label="Lax-Friedrichs (LF)",
        **ESTILO["lf"],
    )
    (linha_qlf,) = ax_u.plot(
        x_malha,
        u_qlf_0,
        markevery=(passo // 2, passo),
        label="Q-Forma (Q-LF)",
        **ESTILO["qlf"],
    )
    ax_u.axhline(
        u_star,
        color="#ff7f0e",
        linestyle="--",
        lw=1.15,
        alpha=0.88,
        zorder=1,
        label=f"$S^* \\approx {u_star:.3f}$",
    )
    linha_xs_u = ax_u.axvline(
        prob.x0 + s_choque * t0,
        color="#2ca02c",
        linestyle=":",
        lw=1.5,
        zorder=1,
        label="frente $x_s(t)$",
    )

    u_min, u_max = _limites_u(prob)
    margem_u = 0.14 * max(0.8, u_max - u_min)
    ax_u.set_xlim(*xlim)
    ax_u.set_ylim(max(0.0, u_min - margem_u), u_max + margem_u)
    ax_u.set_ylabel("$S_w(x, t)$")
    ax_u.tick_params(labelbottom=False)

    # ----------- Painel inferior: características no plano (x x t) ----------
    t_topo = tf_max * 1.05

    # Guia de fundo (cinza claro) até t_topo truncada na colisão com o choque
    t_fim_amb_fundo = np.minimum(t_topo, t_colisao)
    seg_amb_fundo = np.stack(
        [
            np.column_stack([x0_amb, np.zeros_like(x0_amb)]),
            np.column_stack([x0_amb + a_amb * t_fim_amb_fundo, t_fim_amb_fundo]),
        ],
        axis=1,
    )
    ax_xt.add_collection(
        LineCollection(seg_amb_fundo, colors="#b8bfc7", linewidths=0.75, alpha=0.45, zorder=1)
    )

    seg_leque_fundo = np.stack(
        [
            np.column_stack([np.full_like(a_leque, prob.x0), np.zeros_like(a_leque)]),
            np.column_stack([prob.x0 + a_leque * t_topo, np.full_like(a_leque, t_topo)]),
        ],
        axis=1,
    )
    ax_xt.add_collection(
        LineCollection(seg_leque_fundo, colors="#f2c49b", linewidths=0.8, alpha=0.42, zorder=1)
    )

    # Coleções ativas (crescem até o instante atual t)
    t_fim_amb_0 = np.minimum(t0, t_colisao)
    seg_amb_ativas = np.stack(
        [
            np.column_stack([x0_amb, np.zeros_like(x0_amb)]),
            np.column_stack([x0_amb + a_amb * t_fim_amb_0, t_fim_amb_0]),
        ],
        axis=1,
    )
    colecao_amb = LineCollection(
        seg_amb_ativas,
        colors="#3b5b84",
        linewidths=1.0,
        alpha=0.78,
        zorder=2,
        label=r"características de $S_L$ e $S_R$",
    )
    ax_xt.add_collection(colecao_amb)

    seg_leque_ativas = np.stack(
        [
            np.column_stack([np.full_like(a_leque, prob.x0), np.zeros_like(a_leque)]),
            np.column_stack([prob.x0 + a_leque * t0, np.full_like(a_leque, t0)]),
        ],
        axis=1,
    )
    colecao_leque = LineCollection(
        seg_leque_ativas,
        colors="#d95f02",
        linewidths=1.1,
        alpha=0.85,
        zorder=3,
        label=r"leque de rarefação ($S \in [S^*, S_L]$)",
    )
    ax_xt.add_collection(colecao_leque)

    # Trajetória de referência do choque e destaque opcional em t_destaque
    ax_xt.plot(
        [prob.x0, prob.x0 + s_choque * t_topo],
        [0.0, t_topo],
        color="#2ca02c",
        linestyle=":",
        lw=1.4,
        alpha=0.75,
        zorder=3,
    )
    if t_destaque is not None and 0.0 < t_destaque <= tf_max:
        xs_dest = prob.x0 + s_choque * t_destaque
        ax_xt.axhline(
            t_destaque,
            color="#7f7f7f",
            linestyle="--",
            lw=1.05,
            alpha=0.8,
            zorder=2,
            label=f"instante do Item a ($t = {t_destaque:g}$)",
        )
        ax_xt.plot(
            xs_dest,
            t_destaque,
            marker="s",
            linestyle="None",
            color="#2ca02c",
            mec="black",
            ms=5.0,
            zorder=6,
        )

    (linha_choque_xt,) = ax_xt.plot(
        [],
        [],
        color="#2ca02c",
        linestyle="-",
        lw=2.3,
        zorder=5,
        label=f"choque $x_s(t)$ ($s \\approx {s_choque:.3f}$)",
    )
    (ponto_choque_xt,) = ax_xt.plot(
        [],
        [],
        marker="o",
        linestyle="None",
        color="#2ca02c",
        mec="black",
        ms=5.6,
        zorder=7,
    )
    linha_tempo_xt = ax_xt.axhline(
        t0,
        color="#111111",
        linestyle="-",
        lw=1.35,
        zorder=4,
        label="instante atual $t$",
    )

    ax_xt.set_xlim(*xlim)
    ax_xt.set_ylim(0.0, t_topo)
    ax_xt.set_xlabel("$x$")
    ax_xt.set_ylabel("$t$")
    ax_xt.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    fig.suptitle(
        f"Buckley–Leverett ($M=2$) — Evolução da Onda Composta ($S_L={prob.uL:g},\\, S_R={prob.uR:g},\\, N={N}$)",
        fontsize=12.0,
        y=0.985,
    )
    handles_u, labels_u = ax_u.get_legend_handles_labels()
    fig.legend(
        handles_u,
        labels_u,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.944),
        ncol=3,
        fontsize=8.8,
        frameon=True,
    )
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.08, top=0.835, hspace=0.15)

    # Roteiro de quadros com pausas em t = 0, t = t_destaque e t = tf_max
    roteiro: list[int] = [0] * max(0, pausa_inicio)
    idx_destaque = None
    if t_destaque is not None:
        tempos_arr = np.array([q[0] for q in quadros], dtype=float)
        cand = int(np.argmin(np.abs(tempos_arr - t_destaque)))
        if np.isclose(tempos_arr[cand], t_destaque, rtol=0.0, atol=1e-4) and 0 < cand < len(quadros) - 1:
            idx_destaque = cand

    for idx in range(len(quadros)):
        roteiro.append(idx)
        if idx == idx_destaque:
            roteiro.extend([idx] * max(0, pausa_destaque))
    roteiro.extend([len(quadros) - 1] * max(0, pausa_fim))

    def _atualizar(idx_quadro: int):
        t_inst, _, u_lf, u_qlf = quadros[idx_quadro]
        u_ex = u_ex_quadros[idx_quadro]
        e1_lf, e1_qlf = erros_l1[idx_quadro]
        xs_val = prob.x0 + s_choque * t_inst

        linha_ex.set_ydata(u_ex)
        linha_lf.set_ydata(u_lf)
        linha_qlf.set_ydata(u_qlf)
        linha_xs_u.set_xdata([xs_val, xs_val])

        if t_inst <= 1e-12:
            titulo_quadro = f"Condição inicial ($t = 0{','}000,\\; x_0 = {prob.x0:g}$)"
        else:
            selo = " [instante do Item a]" if (idx_destaque is not None and idx_quadro == idx_destaque) else ""
            titulo_quadro = (
                f"$t = {t_inst:.3f}${selo} — $x_s = {xs_val:.3f}$  |  "
                f"$\\|e\\|_{{L^1}}$: LF $= {e1_lf:.2e}$, Q-LF $= {e1_qlf:.2e}$"
            )
        ax_u.set_title(titulo_quadro, fontsize=10.0)

        # Atualiza características até t_inst (truncando na colisão com o choque)
        t_fim_amb = np.minimum(t_inst, t_colisao)
        seg_amb_ativas[:, 1, 0] = x0_amb + a_amb * t_fim_amb
        seg_amb_ativas[:, 1, 1] = t_fim_amb
        colecao_amb.set_segments(seg_amb_ativas)

        seg_leque_ativas[:, 1, 0] = prob.x0 + a_leque * t_inst
        seg_leque_ativas[:, 1, 1] = t_inst
        colecao_leque.set_segments(seg_leque_ativas)

        linha_tempo_xt.set_ydata([t_inst, t_inst])
        linha_choque_xt.set_data([prob.x0, xs_val], [0.0, t_inst])
        ponto_choque_xt.set_data([xs_val], [t_inst])

        return (
            linha_ex,
            linha_lf,
            linha_qlf,
            linha_xs_u,
            colecao_amb,
            colecao_leque,
            linha_tempo_xt,
            linha_choque_xt,
            ponto_choque_xt,
        )

    _atualizar(0)
    anim = FuncAnimation(
        fig,
        _atualizar,
        frames=roteiro,
        interval=round(1000 / max(1, fps)),
        blit=False,
    )

    destino = Path(caminho).with_suffix(".gif")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": None}):
        anim.save(destino, writer=PillowWriter(fps=fps), dpi=140)
    plt.close(fig)
    return destino

