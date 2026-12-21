import numpy as np


def _velocidade_maxima(df, u: np.ndarray) -> float:
    """Maior |f'(u)| no intervalo [min(u), max(u)] (CFL robusto para fluxos não convexos).

    Em fluxos com ponto de inflexão, o máximo de |f'| pode estar no interior do intervalo de
    estados e não nas células; amostrar apenas os valores da malha violaria a CFL. Para fluxos
    convexos (ex.: Burgers) o resultado coincide com o máximo sobre as células.
    """
    u_min, u_max = float(np.min(u)), float(np.max(u))
    amostra = np.concatenate((u, np.linspace(u_min, u_max, 513)))
    return float(np.max(np.abs(df(amostra))))


def lax_friedrichs(prob, N: int, tf: float, cfl: float = 0.9):
    """Método de Lax-Friedrichs clássico (Ex10.12e)."""
    f = prob.lei.f
    df = prob.lei.df
    xL, xR = prob.x_lim

    # Malha uniforme de volumes finitos (centros das células)
    dx = (xR - xL) / N
    x = xL + (np.arange(N) + 0.5) * dx
    u = prob.u0(x).astype(float)

    t = 0.0

    while t < tf:
        # Passo de tempo adaptativo via condição CFL (Ex10.12i)
        a_max = _velocidade_maxima(df, u)
        dt = (cfl * dx / a_max) if a_max > 1e-14 else (tf - t)
        ultimo_passo = (t + dt >= tf)
        if ultimo_passo:
            dt = tf - t

        # Células fantasmas conforme condição de contorno do problema ("edge" ou "wrap")
        u_ext = np.pad(u, pad_width=1, mode=prob.bc)
        u_esq = u_ext[:-2]  # u_{i-1}^n
        u_dir = u_ext[2:]   # u_{i+1}^n

        # Atualização explícita (Ex10.12e)
        f_ext = f(u_ext)
        u = 0.5 * (u_esq + u_dir) - (dt / (2.0 * dx)) * (f_ext[2:] - f_ext[:-2])

        t = tf if ultimo_passo else (t + dt)

    return x, u, dx


def lax_friedrichs_q(prob, N: int, tf: float, cfl: float = 0.9):
    """Método de Lax-Friedrichs na Q-forma escalar (Ex10.12c, g, h)."""
    f = prob.lei.f
    df = prob.lei.df
    xL, xR = prob.x_lim

    # Malha uniforme de volumes finitos (centros das células)
    dx = (xR - xL) / N
    x = xL + (np.arange(N) + 0.5) * dx
    u = prob.u0(x).astype(float)

    t = 0.0

    while t < tf:
        # Passo de tempo adaptativo via condição CFL (Ex10.12i)
        a_max = _velocidade_maxima(df, u)
        dt = (cfl * dx / a_max) if a_max > 1e-14 else (tf - t)
        ultimo_passo = (t + dt >= tf)
        if ultimo_passo:
            dt = tf - t

        # Células fantasmas -> N + 1 interfaces entre células adjacentes (i, i+1)
        u_ext = np.pad(u, pad_width=1, mode=prob.bc)
        f_ext = f(u_ext)

        u_L = u_ext[:-1]  # estado à esquerda da interface i+1/2
        u_R = u_ext[1:]   # estado à direita da interface i+1/2
        f_L = f_ext[:-1]
        f_R = f_ext[1:]

        # Velocidade média de Roe na interface (Ex10.12g)
        du = u_R - u_L
        a_til = np.divide(
            f_R - f_L,
            du,
            out=np.array(df(u_L), dtype=float, copy=True),
            where=np.abs(du) > 1e-14,
        )

        # Fluxo numérico Q-LF nas N + 1 interfaces (Ex10.12h)
        fluxo = 0.5 * (f_L + f_R) - 0.5 * np.abs(a_til) * du

        # Balanço conservativo em volumes finitos (Ex10.12c)
        u = u - (dt / dx) * (fluxo[1:] - fluxo[:-1])

        t = tf if ultimo_passo else (t + dt)

    return x, u, dx