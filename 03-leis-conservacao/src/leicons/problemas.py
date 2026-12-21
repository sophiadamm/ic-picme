from dataclasses import dataclass, field
from collections.abc import Callable
import numpy as np


@dataclass
class Lei:
    """Lei de conservação escalar u_t + f(u)_x = 0."""
    f: Callable[[np.ndarray], np.ndarray]    # fluxo físico
    df: Callable[[np.ndarray], np.ndarray]   # velocidade característica a(u) = f'(u)
    nome: str

burgers = Lei(f=lambda u: 0.5 * u**2, df=lambda u: u, nome="Burgers")


def criar_buckley_leverett(mu_w: float = 1.0, mu_o: float = 2.0) -> Lei:
    """Cria a lei de conservação de Buckley-Leverett para escoamento bifásico em meios porosos.

    Com mobilidades relativas quadráticas k_rw = u^2 e k_ro = (1 - u)^2,
    a razão de viscosidades é M = mu_o / mu_w e o fluxo fracionário resulta em:
        f_w(u) = (M u^2) / (M u^2 + (1 - u)^2).
    """
    M = mu_o / mu_w

    def f_bl(u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        lam_w = (u_arr ** 2) / mu_w
        lam_o = ((1.0 - u_arr) ** 2) / mu_o
        return lam_w / (lam_w + lam_o)

    def df_bl(u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        denom = M * (u_arr ** 2) + (1.0 - u_arr) ** 2
        return (2.0 * M * u_arr * (1.0 - u_arr)) / (denom ** 2)

    return Lei(f=f_bl, df=df_bl, nome=f"Buckley-Leverett (M={M:g})")


buckley_leverett = criar_buckley_leverett(mu_w=1.0, mu_o=2.0)


def envoltoria_convexa_fluxo(
    lei: Lei,
    u_min: float = 0.0,
    u_max: float = 1.0,
    n_pontos: int = 500,
) -> dict:
    """Calcula o fecho convexo (via scipy.spatial.ConvexHull) da curva (u, f(u)) em [u_min, u_max].

    Separa explicitamente a envoltória côncava superior (relevante para u_L > u_R)
    e a envoltória convexa inferior (relevante para u_L < u_R), além de localizar
    o ponto de inflexão (máximo de f'(u)) e o estado intermediário de choque u*
    pela condição de entropia de Oleinik (tangência de Welge).
    """
    from scipy.spatial import ConvexHull

    u = np.linspace(u_min, u_max, n_pontos)
    f = np.asarray(lei.f(u), dtype=float)
    df = np.asarray(lei.df(u), dtype=float)
    points = np.column_stack((u, f))

    hull = ConvexHull(points)
    verts = list(hull.vertices)  # ordem anti-horária (CCW)

    # Localiza os índices dos extremos esquerdo (u_min) e direito (u_max) no polígono do fecho
    i_esq = int(np.argmin(points[verts, 0]))
    i_dir = int(np.argmax(points[verts, 0]))
    n_v = len(verts)

    # Caminho CCW de i_esq até i_dir -> envoltória convexa inferior
    idx_inf = []
    k = i_esq
    while True:
        idx_inf.append(verts[k])
        if k == i_dir:
            break
        k = (k + 1) % n_v

    # Caminho CCW de i_dir até i_esq (invertido) -> envoltória côncava superior (u crescente)
    idx_sup = []
    k = i_dir
    while True:
        idx_sup.append(verts[k])
        if k == i_esq:
            break
        k = (k + 1) % n_v
    idx_sup.reverse()

    u_sup, f_sup = points[idx_sup, 0], points[idx_sup, 1]
    u_inf, f_inf = points[idx_inf, 0], points[idx_inf, 1]

    # Ponto de inflexão: máximo de f'(u) no interior do intervalo (refinado por seção áurea)
    k_infl = int(np.argmax(df))
    du_grid = (u_max - u_min) / max(1, n_pontos - 1)
    a = max(u_min, float(u[k_infl]) - 2.0 * du_grid)
    b = min(u_max, float(u[k_infl]) + 2.0 * du_grid)
    phi = 0.5 * (np.sqrt(5.0) - 1.0)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = float(lei.df(np.array([c]))[0])
    fd = float(lei.df(np.array([d]))[0])
    for _ in range(50):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = float(lei.df(np.array([c]))[0])
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = float(lei.df(np.array([d]))[0])
    u_infl = 0.5 * (a + b)
    f_infl = float(lei.f(np.array([u_infl]))[0])

    # Estado de tangência u* na envoltória côncava superior (corda a partir de u_min)
    # No polígono superior, o segundo vértice u_sup[1] é o ponto de tangência quando há corda de choque
    u_estrela = None
    f_estrela = None
    vel_choque = None
    if len(u_sup) >= 2 and (u_sup[1] - u_sup[0]) > 2.5 * du_grid:
        # Refina u* resolvendo g(u) = f'(u) - (f(u) - f(u_min)) / (u - u_min) = 0 por bisseção
        f_min_val = float(lei.f(np.array([u_min]))[0])
        lo = max(u_infl, u_min + 1e-9)
        hi = min(u_max, float(u_sup[1]) + 3.0 * du_grid)

        def _residuo_tangente(val: float) -> float:
            fv = float(lei.f(np.array([val]))[0])
            dfv = float(lei.df(np.array([val]))[0])
            return dfv - (fv - f_min_val) / (val - u_min)

        g_lo = _residuo_tangente(lo)
        g_hi = _residuo_tangente(hi)
        if g_lo * g_hi <= 0.0:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if g_lo * _residuo_tangente(mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    g_lo = _residuo_tangente(lo)
            u_estrela = 0.5 * (lo + hi)
        else:
            u_estrela = float(u_sup[1])

        f_estrela = float(lei.f(np.array([u_estrela]))[0])
        vel_choque = (f_estrela - f_min_val) / (u_estrela - u_min)

    return {
        "u": u,
        "f": f,
        "hull": hull,
        "u_sup": u_sup,
        "f_sup": f_sup,
        "u_inf": u_inf,
        "f_inf": f_inf,
        "u_infl": u_infl,
        "f_infl": f_infl,
        "u_estrela": u_estrela,
        "f_estrela": f_estrela,
        "vel_choque": vel_choque,
    }

@dataclass
class PVI:
    """Problema de valor inicial (Cauchy) para uma lei de conservação escalar 1D."""
    lei: Lei
    dado_inicial: Callable[[np.ndarray], np.ndarray] | None = field(default=None, kw_only=True)
    x_lim: tuple[float, float] = field(default=(-2.0, 2.0), kw_only=True)
    bc: str = field(default="edge", kw_only=True)  # "edge" (ordem zero) ou "wrap" (periódica)
    nome: str = field(default="", kw_only=True)
    t_quebra: float | None = field(default=None, kw_only=True)
    t_decaimento: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.t_quebra is None and self.dado_inicial is not None:
            self.t_quebra = self.calcular_tempo_quebra()
        if self.t_decaimento is None and self.dado_inicial is not None:
            self.t_decaimento = self.calcular_tempo_decaimento()

    def u0(self, x: np.ndarray) -> np.ndarray:
        """Avalia a condição inicial u(x, 0) = u_0(x) nos pontos da malha."""
        if self.dado_inicial is None:
            raise NotImplementedError("Condição inicial 'dado_inicial' não definida.")
        x = np.asarray(x, dtype=float)
        return np.asarray(self.dado_inicial(x), dtype=float)

    def _u0_estendido(self, y: np.ndarray) -> np.ndarray:
        """Estende o dado inicial para toda a reta real respeitando a condição de contorno."""
        xL, xR = self.x_lim
        if self.bc == "wrap":
            return self.u0(xL + np.mod(y - xL, xR - xL))
        return self.u0(np.clip(y, xL, xR))

    def calcular_tempo_quebra(self) -> float | None:
        """Calcula o tempo de quebra t_b = -1 / min_x [d/dx f'(u_0(x))] para dados suaves."""
        xL, xR = self.x_lim
        h = 1e-4 * max(1.0, xR - xL)

        def alpha(y: np.ndarray | float) -> np.ndarray:
            return np.asarray(self.lei.df(self._u0_estendido(np.asarray(y, dtype=float))), dtype=float)

        def d_alpha(y: np.ndarray | float, passo: float = h) -> np.ndarray:
            return (
                -alpha(y + 2.0 * passo)
                + 8.0 * alpha(y + passo)
                - 8.0 * alpha(y - passo)
                + alpha(y - 2.0 * passo)
            ) / (12.0 * passo)

        # Busca inicial em malha fina seguida de refinamento por seção áurea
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

        x_min = 0.5 * (a + b)
        min_deriv = float(d_alpha(x_min, passo=h))
        min_deriv_2h = float(d_alpha(x_min, passo=2.0 * h))

        # Sem compressão de características ou dado inicial já descontínuo em t = 0
        if min_deriv >= -1e-12 or not np.isclose(min_deriv, min_deriv_2h, rtol=1e-2):
            return None

        return float(-1.0 / min_deriv)

    def calcular_tempo_decaimento(self) -> float | None:
        """Calcula o instante t_d em que o choque alcança a característica de amplitude máxima
        (início do decaimento de max |u(x,t)|) para Burgers via condição de Hopf-Lax:
            t_d^+ = inf_{a > a_max} (a - a_max)^2 / (2 * int_{a_max}^a (u_0(a_max) - u_0(s)) ds)
        e expressão simétrica para o mínimo global negativo.
        """
        if self.lei.nome != "Burgers" or self.t_quebra is None:
            return None

        xL, xR = self.x_lim
        largura = xR - xL
        n_grade = 4000
        xs = np.linspace(xL, xR, n_grade + 1)
        dx = largura / n_grade
        vals = self.u0(xs)

        u_max = float(np.max(vals))
        u_min = float(np.min(vals))
        amp = max(abs(u_max), abs(u_min))
        if amp <= 1e-12:
            return None

        razao_aurea = 0.5 * (np.sqrt(5.0) - 1.0)

        def _refinar_extremo(k_idx: int, sinal: float) -> tuple[float, float]:
            """Refina o ponto de máximo (sinal=+1) ou mínimo (sinal=-1) por seção áurea."""
            a = max(xL, float(xs[k_idx]) - 2.0 * dx)
            b = min(xR, float(xs[k_idx]) + 2.0 * dx)
            c = b - razao_aurea * (b - a)
            d = a + razao_aurea * (b - a)
            fc = sinal * float(self._u0_estendido(np.array([c]))[0])
            fd = sinal * float(self._u0_estendido(np.array([d]))[0])
            for _ in range(45):
                if fc > fd:
                    b, d, fd = d, c, fc
                    c = b - razao_aurea * (b - a)
                    fc = sinal * float(self._u0_estendido(np.array([c]))[0])
                else:
                    a, c, fc = c, d, fd
                    d = a + razao_aurea * (b - a)
                    fd = sinal * float(self._u0_estendido(np.array([d]))[0])
            x_ext = 0.5 * (a + b)
            u_ext = float(self._u0_estendido(np.array([x_ext]))[0])
            return x_ext, u_ext

        def _buscar_td(a_ext: float, u_ext: float, direcao: float) -> float | None:
            """Minimiza y^2 / (2 * int_0^y direcao*(u_ext - u0(a_ext + direcao*s)) ds) para y > 0."""
            n_sub = 8000
            y_max = largura
            ys = np.linspace(0.0, y_max, n_sub + 1)
            dy = y_max / n_sub
            ym = 0.5 * (ys[:-1] + ys[1:])
            h = 0.5 * dy
            raiz = np.sqrt(3.0 / 5.0)

            def integrando(y_arr: np.ndarray) -> np.ndarray:
                return direcao * (u_ext - self._u0_estendido(a_ext + direcao * y_arr))

            d_int = h * (
                (5.0 / 9.0) * integrando(ym - raiz * h)
                + (8.0 / 9.0) * integrando(ym)
                + (5.0 / 9.0) * integrando(ym + raiz * h)
            )
            integral = np.concatenate(([0.0], np.cumsum(d_int)))

            # Ignora y = 0 e regiões onde o integrando é praticamente nulo
            validos = (ys > 1e-9) & (integral > 1e-14)
            if not np.any(validos):
                return None

            razoes = np.full_like(ys, np.inf)
            razoes[validos] = (ys[validos] ** 2) / (2.0 * integral[validos])
            k_min = int(np.argmin(razoes))
            if not np.isfinite(razoes[k_min]):
                return None

            # Refinamento parabólico local em torno de k_min (se interior)
            if 0 < k_min < n_sub and np.all(np.isfinite(razoes[k_min - 1 : k_min + 2])):
                y0, y1, y2 = razoes[k_min - 1], razoes[k_min], razoes[k_min + 1]
                denom = y0 - 2.0 * y1 + y2
                if denom > 1e-15:
                    delta = 0.5 * (y0 - y2) / denom
                    return float(y1 - 0.25 * (y0 - y2) * delta)

            return float(razoes[k_min])

        candidatos: list[float] = []
        if abs(u_max) >= amp * (1.0 - 1e-6) and u_max > u_min + 1e-12:
            a_max, u_max_ref = _refinar_extremo(int(np.argmax(vals)), +1.0)
            td_pos = _buscar_td(a_max, u_max_ref, +1.0)
            if td_pos is not None:
                candidatos.append(td_pos)

        if abs(u_min) >= amp * (1.0 - 1e-6) and u_max > u_min + 1e-12:
            a_min, u_min_ref = _refinar_extremo(int(np.argmin(vals)), -1.0)
            td_neg = _buscar_td(a_min, u_min_ref, -1.0)
            if td_neg is not None:
                candidatos.append(td_neg)

        return float(min(candidatos)) if candidatos else None

    def solucao_exata(self, x: np.ndarray, t: float) -> np.ndarray:
        """Solução de entropia exata para Burgers via transformada de abertura (Hopf-Lax)
        com busca binária por monotonicidade da função lagrangiana inversa a(x).
        """
        if self.lei.nome != "Burgers":
            raise NotImplementedError(
                f"Solução exata não implementada para o problema '{self.nome}'."
            )

        x_arr = np.asarray(x, dtype=float)
        if t <= 0.0:
            return self.u0(x_arr)

        x_1d = x_arr.ravel()
        if x_1d.size == 0:
            return x_arr.copy()

        # Ordena as coordenadas eulerianas x para explorar a monotonicidade [a(x) - a(x')](x - x') >= 0
        ordem = np.argsort(x_1d)
        x_ord = x_1d[ordem]

        xL, xR = self.x_lim
        largura = xR - xL
        u_max = float(np.max(np.abs(self.u0(np.linspace(xL, xR, 2049)))))

        # Janela lagrangiana [a_min, a_max] cobrindo |x - a(x)| <= t * u_max
        margem = u_max * t + 0.25 * largura
        a_min = float(x_ord[0]) - margem
        a_max = float(x_ord[-1]) + margem

        # Potencial de velocidade inicial psi(a, 0) = -\int u_0(s) ds (pois u = -\partial_x psi)
        # Calculado por quadratura de Gauss-Legendre de 3 pontos
        n_sub = 8000
        a_grid = np.linspace(a_min, a_max, n_sub + 1)
        da = (a_max - a_min) / n_sub
        am = 0.5 * (a_grid[:-1] + a_grid[1:])
        h = 0.5 * da
        raiz = np.sqrt(3.0 / 5.0)

        d_psi = -h * (
            (5.0 / 9.0) * self._u0_estendido(am - raiz * h)
            + (8.0 / 9.0) * self._u0_estendido(am)
            + (5.0 / 9.0) * self._u0_estendido(am + raiz * h)
        )
        psi0 = np.concatenate(([0.0], np.cumsum(d_psi)))

        def _buscar_max_discreto(x_val: float, idx_esq: int, idx_dir: int) -> int:
            """Maximiza a transformada de abertura psi(a, 0) - (x - a)^2 / (2t) em [idx_esq, idx_dir]."""
            fatia_a = a_grid[idx_esq : idx_dir + 1]
            fatia_psi = psi0[idx_esq : idx_dir + 1]
            funcional = fatia_psi - (x_val - fatia_a) ** 2 / (2.0 * t)
            return idx_esq + int(np.argmax(funcional))

        # (Noullez & Vergassola): travessia inorder com pilha dupla (j, a_idx[j])
        m = x_ord.size
        a_idx = np.empty(m, dtype=int)
        a_idx[0] = _buscar_max_discreto(float(x_ord[0]), 0, n_sub)

        if m > 1:
            a_idx[-1] = _buscar_max_discreto(float(x_ord[-1]), int(a_idx[0]), n_sub)
            pilha = [(m - 1, int(a_idx[-1]))]
            x_ult, a_ult = 0, int(a_idx[0])

            for j in range(1, m - 1):
                while pilha[-1][0] > j:
                    x_topo, a_topo = pilha[-1]
                    x_meio = (x_ult + x_topo) // 2
                    a_meio = _buscar_max_discreto(float(x_ord[x_meio]), a_ult, a_topo)
                    pilha.append((x_meio, a_meio))

                x_j, a_j = pilha.pop()
                a_idx[j] = a_j
                x_ult, a_ult = x_j, a_j

        # Refinamento contínuo de a(x) pela equação da característica: a + t * u_0(a) - x = 0
        idx_esq_ref = np.maximum(0, a_idx - 2)
        idx_dir_ref = np.minimum(n_sub, a_idx + 2)
        a_lo = a_grid[idx_esq_ref]
        a_hi = a_grid[idx_dir_ref]

        # Para máximo local de psi(a,0) - (x-a)^2/(2t), a derivada u_0(a) + (x-a)/t troca de + para -
        # Logo g(a) = a + t*u_0(a) - x passa de <= 0 para >= 0
        g_lo = a_lo + t * self._u0_estendido(a_lo) - x_ord
        g_hi = a_hi + t * self._u0_estendido(a_hi) - x_ord
        tem_raiz = (g_lo <= 0.0) & (g_hi >= 0.0)

        a_k = a_grid[a_idx]
        lo = np.where(tem_raiz, a_lo, a_k)
        hi = np.where(tem_raiz, a_hi, a_k)

        for _ in range(40):
            mid = 0.5 * (lo + hi)
            g_mid = mid + t * self._u0_estendido(mid) - x_ord
            lo = np.where(g_mid <= 0.0, mid, lo)
            hi = np.where(g_mid <= 0.0, hi, mid)

        a_x = np.where(tem_raiz, 0.5 * (lo + hi), a_k)

        # Recupera a velocidade diretamente da função lagrangiana inversa: u(x, t) = (x - a(x)) / t
        u_ord = (x_ord - a_x) / t
        u_out = np.empty_like(x_1d)
        u_out[ordem] = u_ord

        return u_out.reshape(x_arr.shape)
    def fluxo_fronteira(self) -> tuple[float, float]:
        """Retorna (f(u_esq), f(u_dir)) nas bordas do domínio para balanço de massa."""
        if self.bc == "wrap":
            return 0.0, 0.0
        u_esq = self.u0(np.array([self.x_lim[0]]))[0]
        u_dir = self.u0(np.array([self.x_lim[1]]))[0]
        return float(self.lei.f(u_esq)), float(self.lei.f(u_dir))


@dataclass
class Riemann(PVI):
    """Problema de Riemann para lei de conservação escalar."""
    uL: float
    uR: float
    x0: float = 0.0  # Localização da descontinuidade inicial

    def __post_init__(self):
        if self.dado_inicial is None:
            self.dado_inicial = lambda x: np.where(x < self.x0, self.uL, self.uR)

    def solucao_exata(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if t <= 0.0:
            return self.u0(x)

        dx = x - self.x0  # distância ao ponto de descontinuidade

        if self.lei.nome == "Burgers":
            # Caso 1: Choque (uL > uR)
            if self.uL > self.uR:
                s = 0.5 * (self.uL + self.uR)  # Velocidade de choque - Rankine-Hugoniot
                return np.where(dx < s * t, self.uL, self.uR)

            # Caso 2: Rarefação (uL <= uR)
            xi = dx / t
            return np.clip(xi, self.uL, self.uR)

        if self.lei.nome.startswith("Buckley-Leverett"):
            xi = dx / t
            if np.isclose(self.uL, self.uR):
                return np.full_like(x, self.uL, dtype=float)

            if self.uL > self.uR:
                # Injeção (uL > uR): envoltória côncava superior em [uR, uL]
                env = envoltoria_convexa_fluxo(self.lei, u_min=self.uR, u_max=self.uL)
                u_star = env["u_estrela"]
                s = env["vel_choque"]

                if u_star is None or s is None:
                    # Sem corda de choque interior: rarefação pura em [uR, uL]
                    u_star = self.uR
                    s = float(self.lei.df(np.array([self.uR]))[0])

                df_L = float(self.lei.df(np.array([self.uL]))[0])
                u_out = np.where(xi >= s, self.uR, self.uL)

                # Região de rarefação: df(uL) < xi < s, onde f'(u) é estritamente decrescente em [u*, uL]
                na_raref = (xi > df_L) & (xi < s)
                if np.any(na_raref):
                    xi_r = xi[na_raref]
                    lo = np.full_like(xi_r, u_star, dtype=float)
                    hi = np.full_like(xi_r, self.uL, dtype=float)
                    for _ in range(55):
                        mid = 0.5 * (lo + hi)
                        # f'(mid) >= xi_r -> u está à direita de mid (pois f' decresce na parte côncava)
                        lo = np.where(self.lei.df(mid) >= xi_r, mid, lo)
                        hi = np.where(self.lei.df(mid) < xi_r, mid, hi)
                    u_out[na_raref] = 0.5 * (lo + hi)

                return u_out

        raise NotImplementedError(
            f"Solução exata de Riemann não implementada para '{self.lei.nome}' com uL={self.uL}, uR={self.uR}."
        )



