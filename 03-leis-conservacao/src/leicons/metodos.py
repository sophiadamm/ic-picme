import time
import numpy as np


def lax_friedrichs(prob, N: int, tf: float, cfl: float = 0.9):
    """Método de Lax-Friedrichs clássico (Ex10.12e)."""
    t0_cpu = time.perf_counter()

    f = prob.lei.f
    df = prob.lei.df
    xL, xR = prob.x_lim

    # Malha uniforme de volumes finitos (centros das células)
    dx = (xR - xL) / N
    x = xL + (np.arange(N) + 0.5) * dx
    u = prob.u0(x).astype(float)

    t = 0.0
    passos = 0
    nfev = 0

    while t < tf:
        # Passo de tempo adaptativo via condição CFL (Ex10.12i)
        a_max = float(np.max(np.abs(df(u))))
        dt = (cfl * dx / a_max) if a_max > 1e-14 else (tf - t)
        ultimo_passo = (t + dt >= tf)
        if ultimo_passo:
            dt = tf - t

        # Células fantasmas (extrapolação de ordem zero nas bordas)
        u_ext = np.pad(u, pad_width=1, mode="edge")
        u_esq = u_ext[:-2]  # u_{i-1}^n
        u_dir = u_ext[2:]   # u_{i+1}^n

        # Atualização explícita (Ex10.12e)
        f_ext = f(u_ext)    # 1 avaliação vetorial de f por passo
        nfev += 1
        u = 0.5 * (u_esq + u_dir) - (dt / (2.0 * dx)) * (f_ext[2:] - f_ext[:-2])

        t = tf if ultimo_passo else (t + dt)
        passos += 1

    stats = {
        "passos": passos,
        "nfev": nfev,
        "runtime": time.perf_counter() - t0_cpu,
        "dx": dx,
    }
    return x, u, stats


def lax_friedrichs_q(prob, N: int, tf: float, cfl: float = 0.9):
    """Método de Lax-Friedrichs na Q-forma escalar (Ex10.12c, g, h)."""
    t0_cpu = time.perf_counter()

    f = prob.lei.f
    df = prob.lei.df
    xL, xR = prob.x_lim

    # Malha uniforme de volumes finitos (centros das células)
    dx = (xR - xL) / N
    x = xL + (np.arange(N) + 0.5) * dx
    u = prob.u0(x).astype(float)

    t = 0.0
    passos = 0
    nfev = 0

    while t < tf:
        # Passo de tempo adaptativo via condição CFL (Ex10.12i)
        a_max = float(np.max(np.abs(df(u))))
        dt = (cfl * dx / a_max) if a_max > 1e-14 else (tf - t)
        ultimo_passo = (t + dt >= tf)
        if ultimo_passo:
            dt = tf - t

        # Células fantasmas -> N + 1 interfaces entre células adjacentes (i, i+1)
        u_ext = np.pad(u, pad_width=1, mode="edge")
        f_ext = f(u_ext)
        nfev += 1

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
        passos += 1

    stats = {
        "passos": passos,
        "nfev": nfev,
        "runtime": time.perf_counter() - t0_cpu,
        "dx": dx,
    }
    return x, u, stats