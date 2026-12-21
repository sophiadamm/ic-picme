## Animações das Simulações

As animações em GIF das simulações numéricas estão reunidas neste hub — ideal para acompanhar a evolução temporal que não entra diretamente no PDF do relatório. Para cada experimento, o índice abaixo leva direto ao bloco correspondente e aos links avulsos dos arquivos.

> **Índice rápido:** [Exercício 1 — Item b (Seno)](#exercício-1--item-b-perfil-senoidal) · [Exercício 1 — Item b (Gaussiana)](#exercício-1--item-b-pulso-gaussiano) · [Exercício 2 — Item a (Injeção de Água)](#exercício-2--item-a-injeção-de-água) · [Tabela de links diretos](#links-diretos)

---

### Exercício 1 — Item b (Perfil Senoidal)

| Parâmetro | Valor |
| :--- | :--- |
| **Dado inicial** | $u_0(x) = \sin(x)$ |
| **Tempo de quebra** | $T_b = 1{,}0$ |
| **Comparação** | Lax–Friedrichs / Q-forma vs. solução de entropia exata (Hopf–Lax) |
| **Arquivo** | `resultados/item_1b/animacoes/ex1b_seno_evolucao.gif` |

<p align="center">
  <img src="resultados/item_1b/animacoes/ex1b_seno_evolucao.gif" alt="Simulação Exercício 1 item b - perfil senoidal" width="88%" />
</p>

---

### Exercício 1 — Item b (Pulso Gaussiano)

| Parâmetro | Valor |
| :--- | :--- |
| **Dado inicial** | $u_0(x) = \exp\!\big(-10(x-\pi)^2\big)$ |
| **Tempo de quebra** | $T_b \approx 0{,}3687$ |
| **Comparação** | Lax–Friedrichs / Q-forma vs. solução de entropia exata (Hopf–Lax) |
| **Arquivo** | `resultados/item_1b/animacoes/ex1b_exponencial_evolucao.gif` |

<p align="center">
  <img src="resultados/item_1b/animacoes/ex1b_exponencial_evolucao.gif" alt="Simulação Exercício 1 item b - pulso gaussiano" width="88%" />
</p>

---

### Exercício 2 — Item a (Injeção de Água)

| Parâmetro | Valor |
| :--- | :--- |
| **Modelo** | Buckley–Leverett ($M = 2{,}0$, $S_{\mathrm{infl}} \approx 0{,}387$) |
| **Dado inicial** | $S_L = 1{,}0$ ($x \le 0{,}05$) e $S_R = 0{,}2$ ($x > 0{,}05$) em $[0, 1]$ |
| **Onda composta** | Rarefação + choque frontal ($S^* \approx 0{,}483$, $s \approx 1{,}854$, destaque em $t = 0{,}25$) |
| **Comparação** | Lax–Friedrichs / Q-forma vs. solução de entropia exata (Oleinik / Welge) |
| **Arquivo** | `resultados/item_2a/animacoes/ex2a_injecao_evolucao.gif` |

<p align="center">
  <img src="resultados/item_2a/animacoes/ex2a_injecao_evolucao.gif" alt="Simulação Exercício 2 item a - injeção de água em Buckley-Leverett" width="88%" />
</p>

---

### Links Diretos

| Simulação | Referência no Relatório | Link Direto |
| :--- | :--- | :--- |
| Senoidal | Exercício 1 — Item b | [ex1b_seno_evolucao.gif](resultados/item_1b/animacoes/ex1b_seno_evolucao.gif) |
| Gaussiana | Exercício 1 — Item b | [ex1b_exponencial_evolucao.gif](resultados/item_1b/animacoes/ex1b_exponencial_evolucao.gif) |
| Injeção de água (Buckley–Leverett) | Exercício 2 — Item a | [ex2a_injecao_evolucao.gif](resultados/item_2a/animacoes/ex2a_injecao_evolucao.gif) |