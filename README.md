# PINN para Escoamento de Vento no Telescópio Gigante de Magalhães (GMT)

> **Trabalho de Conclusão de Curso** — Ciência da Computação e Engenharia de Controle e Automação, Centro Universitário do Instituto Mauá de Tecnologia (IMT)
>
> **Autores:** Konrad Souza Friedrich · Taynah Tamie Masunaga Saito · Thiago Correa e Silva de Moraes · Yasmin Pacheco Gil Bonilha
> **Orientadores:** Prof. Dr. Eduardo Lobo Lustosa Cabral · Prof. Dr. Rodrigo Alvite Romano

Avaliação de **Physics-Informed Neural Networks (PINNs)** como modelo substituto (*surrogate*) de simulações CFD para o escoamento de vento sobre a estrutura do GMT. A rede recebe `(x, y, z, t)` e retorna seis campos — `(u, v, w, P, k, ω)` — treinando simultaneamente com dados de uma simulação URANS **k-ω SST** e com os resíduos das equações governantes.

---

## Sumário

- [Visão Geral](#visão-geral)
- [Resultados Principais](#resultados-principais)
- [Evolução do Projeto: do Laminar ao Turbulento](#evolução-do-projeto-do-laminar-ao-turbulento)
- [Caso de Referência (CFD k-ω SST)](#caso-de-referência-cfd-k-ω-sst)
- [Formulação Física](#formulação-física)
- [Arquitetura da PINN](#arquitetura-da-pinn)
- [Função de Custo](#função-de-custo)
- [Modelo EMA](#modelo-ema-média-móvel-exponencial-dos-pesos)
- [Treinamento](#treinamento)
- [Custo Computacional: CFD vs. PINN](#custo-computacional-cfd-vs-pinn)
- [Estrutura do Repositório](#estrutura-do-repositório)
- [Como Reproduzir](#como-reproduzir)
- [Acesso aos Dados](#acesso-aos-dados)
- [Limitações Conhecidas](#limitações-conhecidas)
- [Trabalhos Futuros](#trabalhos-futuros)
- [Fase 1 — Validação Laminar (arquivo)](#fase-1--validação-laminar-arquivo)
- [Referências](#referências)

---

## Visão Geral

O Telescópio Gigante de Magalhães (GMT), em construção no Observatório Las Campanas (Chile), depende de sistemas de controle mecânico e óptico que mantêm a precisão de apontamento mesmo sob perturbações externas. Uma das principais é o vento ao redor da estrutura e da cúpula, que induz vibrações, variações de carga aerodinâmica e distúrbios no apontamento. Simulações CFD por volumes finitos capturam esses efeitos com alta fidelidade, mas com custo computacional elevado — cada nova geometria ou condição de vento exige uma nova simulação.

Este repositório avalia **PINNs** como modelo substituto dessas simulações. A rede aprende com duas fontes ao mesmo tempo: os dados de uma simulação URANS e os **resíduos das equações governantes** (continuidade, quantidade de movimento, transporte de `k` e de `ω`), nos pontos de colocação. Uma vez treinada, a inferência leva **segundos**, contra dias de uma simulação CFD.

**O que há de novo nesta versão (2º semestre — fase final):**

| | Fase 1 — laminar (1º sem.) | **Fase 2 — turbulenta (2º sem., versão final)** |
|---|---|---|
| Física do CFD | Navier-Stokes laminar (escolha metodológica) | **URANS + k-ω SST** com funções de parede |
| Saídas da rede | `u, v, w, P` | **`u, v, w, P, ln k, ln ω`** |
| Resíduos na loss | Continuidade + 3 de momento | Continuidade + 3 de momento URANS (μ_ef = μ + μ_t) + **transporte de k e ω** |
| Ativação | `tanh` (MLP residual) | **SIREN** — `sin(ω₀(Wx+b))`, ω₀ = 10 |
| Estimador final | Pesos da rede de treino | **Média móvel exponencial dos pesos (EMA, β = 0,999)** |
| Hard constraints | Com artefato na aresta do cilindro | **Com correção da aresta** (`CYL_RIM_FIX`) e BC de `k`, `ω` no inlet |
| Treino | ~1.000 épocas | **50.000 épocas × 100 passos (~20,5 dias, 1× A40)** |
| Erro em t = 100 s (validação) | r(P) = 0,996; MAE(\|V\|) = 0,41 m/s | **r(P) = 0,9996; MAE(\|V\|) = 0,24 m/s; MAP 1,4–9,7%** |

---

## Resultados Principais

Avaliação no instante **t = 100 s** — que pertence ao conjunto de validação (não visto no treino) — sobre **todas as 211.579 células** da malha. Modelo: **EMA no melhor checkpoint (época 49.200)**.

A métrica principal é o **MAP** (erro absoluto médio percentual): o MAE dividido pela média de |variável| no CFD. Diferente do MAPE ponto a ponto, não degenera em variáveis com média próxima de zero (`u`, `w`, pressão manométrica).

| Variável | MAE (EMA) | MAP (EMA) | MAP (rede de treino) | R² | r |
|---|---|---|---|---|---|
| `u` | 0,132 m/s | 5,0 % | 5,0 % | 0,9964 | 0,9982 |
| `v` | 0,233 m/s | 1,5 % | 1,5 % | 0,9958 | 0,9979 |
| `w` | 0,108 m/s | 9,7 % | 9,3 % | 0,9879 | 0,9941 |
| \|V\| | 0,237 m/s | 1,4 % | 1,5 % | 0,9920 | 0,9961 |
| `P` | 1,44 Pa | 2,7 % | 2,8 % | 0,9992 | 0,9996 |
| `k` | 0,106 m²/s² | 7,2 % | 6,8 % | 0,9907 | 0,9954 |
| `ω` | 1,21 s⁻¹ | 5,2 % | 5,1 % | 0,9965 | 0,9983 |

<sub>MAP da rede de treino no seu próprio melhor checkpoint (época 49.850). Métricas completas, incluindo escalas log₁₀ para k, ω e ν_t, em `2o semestre/.../inferencia_ema1_ema/summary/final_metrics_snapshot.csv`.</sub>

**Leitura dos números:**

- Erro absoluto médio percentual entre **1,4 % e 9,7 %** para velocidade e pressão, e **abaixo de 7,5 %** para `k` e `ω` — resultado-resumo do trabalho.
- O maior erro relativo é o de `w` (9,7 %), por ter magnitude típica pequena: em termos absolutos, seu MAE (0,11 m/s) é o **menor** entre as componentes de velocidade.
- A pressão tem MAE de 1,44 Pa numa faixa de aproximadamente −460 a +200 Pa (r = 0,9996).
- Entre os melhores checkpoints das duas redes, o MAP difere em **menos de 0,5 ponto percentual** em todas as variáveis. **O ganho do EMA está na estabilidade, não no melhor valor alcançado.**

### Estabilidade: EMA × rede de treino

- O modelo EMA tem erro de validação menor que o da rede de treino **em todas as validações a partir da época 100** — em média **33 % menor**.
- Nas últimas 10 mil épocas, a validação da rede de treino oscilou entre 0,024 e 0,064 (desvio de 19 % da média); a do EMA ficou entre 0,019 e 0,022 (3 %). **Na prática, o resultado deixa de depender da época de parada.**
- Os termos de dados e de física caem mais de duas ordens de grandeza: de 11,4 e 97,6 na primeira época para 0,031 e 0,33 nas últimas mil.

Figuras em `2o semestre/.../inferencia_ema1_best/`: scatter PINN × CFD, histogramas de erro, slices (y = 0 … 700 m; t = 10, 30, 58, 100 s), e slices da diferença EMA − rede de treino.

---

## Evolução do Projeto: do Laminar ao Turbulento

O projeto avançou em duas fases, e o repositório preserva ambas.

1. **Fase 1 — validação metodológica laminar** (raiz: `CFD/`, `pinn_codes/`, `pinn_results/`, `scripts/`). O CFD foi rodado propositalmente em regime laminar para isolar e validar a pipeline (normalização, hard constraints, amostragem estratificada, resíduos) sem a interferência de um modelo de turbulência. Essa fase resolveu as patologias de normalização da primeira versão (modo trivial em `u` e `w`, bias em `v`, cilindro deformado no espaço normalizado). Resumo em [Fase 1](#fase-1--validação-laminar-arquivo).

2. **Fase 2 — escoamento turbulento k-ω SST** (pasta `2o semestre/`). O CFD passou a URANS k-ω SST; a PINN foi estendida para seis saídas e para os resíduos do SST na forma do Fluent; entraram as camadas SIREN e o modelo EMA. **Esta é a versão final do trabalho.**

A transição foi feita como uma **sequência de rodadas de uma variável por vez**, documentada em `HANDOFF_treino_29-10_ema1.md`:

| Rodada | Variável introduzida |
|---|---|
| `sst2` → `sst3` | CFD turbulento + teto de μ_t/μ elevado de 10⁵ para 10⁷ |
| `sst3` → `siren1` | Camadas SIREN no lugar de `tanh` (só a ativação muda) |
| `siren1` → `ema1` | Modelo EMA dos pesos para a inferência (só o estimador muda) |

Principais decisões técnicas:

- **ln k e ln ω como saídas.** `k` e `ω` variam várias ordens de grandeza (`ω` de O(1) no interior a O(10³–10⁴) junto às paredes). Prever o logaritmo deixa a saída numa escala tratável e garante positividade por construção.
- **SIREN no lugar de `tanh`.** Ativações senoidais representam bem variações espaciais rápidas e têm derivadas suaves de qualquer ordem — necessário para as segundas derivadas dos termos difusivos do SST. `ω₀ = 10` (na versão laminar, `ω₀ = 30` fez o gradiente explodir).
- **Teto de μ_t/μ elevado de 10⁵ para 10⁷ no CFD.** O teto padrão do Fluent era atingido em ~24 % das células da esteira — justamente onde a física interessa. A escala física da esteira (ν_t ≈ 4,6–9,2 m²/s, μ_t/μ ≈ 3–6×10⁵) fica acima do teto padrão. A simulação foi refeita com teto 10⁷, sem mudar mais nada.
- **Validação pelo modelo EMA.** Com taxa de aprendizado constante, os pesos continuam oscilando; a média exponencial fornece um estimador estável sem alterar a otimização.

---

## Caso de Referência (CFD k-ω SST)

### Geometria e escoamento

O GMT é idealizado como um cilindro vertical sobre superfície horizontal, dentro de um domínio tipo túnel de vento.

| Parâmetro | Valor |
|---|---|
| Domínio (x × y × z) | 280 × 700 × 190 m (escoamento em +y) |
| Cilindro | D = 54 m, H = 65 m, base centrada em (140, 200, 0) m |
| Velocidade de entrada V∞ | 17 m/s (+y) |
| Fluido | ar, ρ = 1,225 kg/m³, μ = 1,7894×10⁻⁵ Pa·s |
| Reynolds Re_D = ρV∞D/μ | ≈ 6,3×10⁷ (turbulento) |
| Mach | < 0,3 (incompressível) |
| Malha | 211.579 células poliédricas; refino no entorno do cilindro (BOI_C) e na esteira (BOI_T, prisma triangular) |
| Tempo simulado | 100 s, Δt = 0,1 s (1.000 passos, ~2,4 travessias do domínio) |

### Solver

- **Software:** ANSYS Fluent 2025 R2, pressure-based, transiente implícito de 2ª ordem, acoplamento SIMPLE.
- **Turbulência:** k-ω SST com funções de parede (`wall-omega-treatment = correlation`) e teto de μ_t/μ = 10⁷.
- **Esquemas espaciais:** momento em MUSCL 3ª ordem; k e ω em Upwind de 2ª ordem.
- **Execução:** cluster Mauá HPC, via journal TUI gerado por script.

### Condições de contorno

| Fronteira | Posição | Condição |
|---|---|---|
| Inlet | y = 0 | V_y = 17 m/s, V_x = V_z = 0; k = 1,084 m²/s² (TI = 5 %); ω = 7.419 s⁻¹ (μ_t/μ = 10) |
| Faces laterais e topo | x = 0, x = 280, z = 190 | Paredes móveis: V_y = 17 m/s, V_x = V_z = 0 |
| Outlet | y = 700 | P = 0 (manométrica) |
| Solo | z = 0 | Não deslizamento |
| Cilindro (lateral e topo) | — | Não deslizamento |

### Dados exportados e convenções

Exportação a cada passo de tempo: `t_00001.csv` … `t_01000.csv` (índice × 0,1 s = tempo físico). Cada arquivo tem 11 colunas separadas por vírgula:

```
cellnumber, x-coordinate, y-coordinate, z-coordinate,
viscosity-turb, specific-diss-rate, turb-kinetic-energy,
pressure, z-velocity, y-velocity, x-velocity
```

Arquivos auxiliares: `static_mesh.csv` (coords, distância à parede, volume), `deriv/` (as 9 derivadas ∂u_i/∂x_j e `strain-rate-mag`), `wall/` (y⁺ e tensão de parede), `bc/` (k, ω, μ_t no inlet), `meta/` (transcript, report summary, `setup.cas.h5`).

> **Convenções medidas no dado.** Ignorá-las faz a PINN aprender a grandeza errada sem emitir erro:
> - `pressure` é a **pressão modificada** p̃ = p + ⅔ρk, não a estática.
> - `viscosity-turb` é a viscosidade turbulenta **dinâmica** μ_t [Pa·s], não ν_t.
> - O limitador de cisalhamento do SST usa a taxa de deformação **S**, não a vorticidade Ω.
> - `t_00001.csv` é a inicialização híbrida, não escoamento. A PINN pula esse arquivo e usa **999 instantes**.

Por instante, são amostrados **48 mil pontos** (~23 % das células), de forma estratificada (42 % no entorno do cilindro e na esteira).

---

## Formulação Física

Escoamento incompressível e isotérmico, modelado pelas equações médias de Reynolds transientes (URANS) com k-ω SST, na forma do Fluent:

$$\nabla \cdot \vec V = 0$$

$$\rho\left(\frac{\partial \vec V}{\partial t} + \vec V \cdot \nabla \vec V\right) = -\nabla \tilde P + \nabla \cdot \left[\mu_{ef}\left(\nabla \vec V + \nabla \vec V^{T}\right)\right]$$

$$\rho\left(\frac{\partial k}{\partial t} + \vec V \cdot \nabla k\right) = \tilde P_k - \beta^{*}\rho k\omega + \nabla \cdot \left[(\mu + \sigma_k \mu_t)\nabla k\right]$$

$$\rho\left(\frac{\partial \omega}{\partial t} + \vec V \cdot \nabla \omega\right) = \alpha\rho S^{2} - \beta\rho\omega^{2} + \nabla \cdot \left[(\mu + \sigma_\omega \mu_t)\nabla \omega\right] + 2(1-F_1)\frac{\rho\sigma_{\omega 2}}{\omega}\nabla k \cdot \nabla \omega$$

$$\mu_t = \min\left(\frac{\rho k/\omega}{\max\left(1,\ S F_2/(a_1\omega)\right)},\ 10^{7}\mu\right), \qquad \tilde P_k = \min\left(\mu_t S^{2},\ 10\beta^{*}\rho k\omega\right)$$

onde P̃ é a pressão manométrica modificada (inclui ⅔ρk), μ_ef = μ + μ_t, S é a magnitude da taxa de deformação, e F₁, F₂ são as funções de mistura do SST (dependem da distância à parede — na PINN, calculada analiticamente, com correlação 1,000000 contra o Fluent).

Os resíduos são calculados por diferenciação automática e adimensionalizados por escalas físicas (V∞/D para continuidade, ρV∞²/D para momento, escalas de referência de k e ω para o transporte). Na primeira camada de células junto às paredes, onde o CFD usa funções de parede, os resíduos são mascarados.

---

## Arquitetura da PINN

```
(x, y, z, t)  ──z-score──►  [SIREN 512] × 6  ──linear──►  (ũ, ṽ, w̃, P̃, ln k̃, ln ω̃)
                                                              │
                                                    HardConstraintLayer
                                                     (funções de distância)
                                                              │
                                                              ▼
                                               (u, v, w, P, k, ω) com BCs exatas
```

| Item | Configuração |
|---|---|
| Tipo | MLP totalmente conectado com ativações senoidais (SIREN) |
| Camadas ocultas | 6 × 512 neurônios, `sin(ω₀(Wx + b))`, ω₀ = 10, inicialização de Sitzmann et al. (2020) |
| Camada de saída | Linear, inicialização de Glorot |
| Parâmetros treináveis | ≈ 1,32 milhão (1.318.918) |
| Entradas | `x, y, z` com z-score **isotrópico** (σ comum ≈ 101,3 m, que preserva a geometria circular do cilindro); `t` com z-score |
| Saídas | `u, w`: escala fixa V_REF = 5 m/s · `v`, `P`: z-score · `ln(k + k_ε)` e `ln ω`: z-score |

As constantes de normalização são medidas automaticamente no próprio dataset (`AUTO_NORM_STATS`) e gravadas no metadata do treino.

### Imposição rígida das condições de contorno (hard constraints)

A saída bruta passa por uma `HardConstraintLayer`, que a transforma analiticamente por funções de distância às fronteiras (Sun et al., 2020), de modo que as BCs são satisfeitas **por construção**: não deslizamento no solo e no cilindro; V_y = 17 m/s no inlet e nas paredes móveis; P = 0 no outlet; k e ω do inlet.

**k e ω não são impostos nas paredes** — ali seus valores vêm do ajuste aos dados.

Em relação à fase laminar, a camada ganhou a correção **`CYL_RIM_FIX`**: substitui o `smooth_max` na aresta superior do cilindro por um máximo exato entre as duas folgas normalizadas na mesma escala. Antes, a função de distância valia ≈ 0,98 na quina — quase não restringia nada justamente onde o escoamento separa.

Tanto o treino quanto a inferência executam um **autoteste numérico** das BCs antes de qualquer passo; se a réplica da camada divergir da usada no treino, o script para.

---

## Função de Custo

$$\mathcal L(\theta) = \lambda_d\,\mathcal L_{data}(\theta) + \sum_i \lambda_{p,i}\,\mathcal L_{EDP,i}(\theta)$$

Cada termo é um erro quadrático médio (MSE).

- **Dados** (peso global 70): compara as seis saídas com o CFD, separadamente em cinco zonas:

  | Zona | Peso |
  |---|---|
  | Cilindro | 0,5 |
  | Demais fronteiras | 0,5 |
  | Entorno do cilindro (BOI_C) | 1,5 |
  | Esteira (BOI_T) | 1,0 |
  | Escoamento livre | 3,0 |

  As zonas de fronteira têm peso baixo porque as hard constraints já impõem as BCs. O componente `v` tem peso interno 0,3; os demais, 1,0.
- **Física** (peso 1 cada): continuidade, momento em x, y e z, transporte de k e de ω.

O termo de dados pesa mais que os de física, priorizando o ajuste ao CFD de referência.

---

## Modelo EMA (média móvel exponencial dos pesos)

Em paralelo à rede de treino, mantém-se uma segunda rede, de mesma arquitetura, cujos pesos são a média móvel exponencial dos pesos da rede de treino (Polyak; Juditsky, 1992):

$$\theta_{EMA}^{(n+1)} = \beta\,\theta_{EMA}^{(n)} + (1-\beta)\,\theta^{(n+1)}, \qquad \beta = 0{,}999 \ (\text{horizonte} \approx 1.000 \text{ passos})$$

- As duas redes partem dos **mesmos pesos**.
- Só a rede de treino recebe gradientes, então a média **não interfere na otimização** — a comparação EMA × rede de treino é de uma variável dentro da mesma rodada.
- **Validação, escolha do melhor checkpoint e inferência são feitas pelo modelo EMA.**

> O EMA não é uma regularização que muda a otimização; é um **estimador** diferente a partir da mesma trajetória de pesos. Com LR constante (3×10⁻⁵) e os pesos nunca "assentando", a média tira o ruído da trajetória sem mexer no LR.

---

## Treinamento

| Item | Configuração |
|---|---|
| Divisão treino/validação | Intercalada no tempo: a cada 20 instantes, 18 para treino e 2 para validação |
| Pontos de dados | 43,2 milhões (treino) + 4,75 milhões (validação); 48 mil por instante |
| Amostragem por instante | Cilindro 4.000 · BCs externas 12.000 · BOI_C 10.000 · BOI_T 6.000 · escoamento livre 16.000 |
| Pontos de colocação | Pool de 144 mil em 11 sub-regiões; 24 mil sorteados por passo |
| Lote | 48 mil pontos com dados (um instante) + 24 mil de colocação |
| Otimizador | Adam, taxa de aprendizado constante 3×10⁻⁵, gradient clipping 5,0 |
| Duração | 50.000 épocas × 100 passos |
| Hardware | 1× NVIDIA A40 48 GB (cluster Mauá HPC, nó gn01), ≈ 20,5 dias |
| Software | Python 3.11, TensorFlow 2.21, passo de treino compilado com XLA |
| Melhor checkpoint | EMA na época 49.200 (rede de treino: 49.850) |

> A rodada `ema1` foi **interrompida por manutenção do cluster** após o checkpoint da época 18.100, e **retomada** a partir desses pesos (`WARM_START_FROM` / `WARM_START_FROM_EMA`), mantendo o mesmo log e a mesma pasta de checkpoints.

---

## Custo Computacional: CFD vs. PINN

A comparação de custo entre o método tradicional (CFD por volumes finitos, com URANS k-ω SST) e o método avaliado (PINN com SIREN + EMA) é apresentada em um documento complementar:

**[Custo computacional: CFD (URANS k-ω SST) vs. PINN](custo_computacional_CFD_vs_PINN.md)**

O documento analisa separadamente o custo de simulação CFD, treinamento da PINN e inferência, usando notação assintótica (*big-O*) e os parâmetros efetivamente utilizados neste projeto. A síntese é:

| Etapa | Complexidade assintótica | Principal fator de escala |
|---|---|---|
| CFD — simulação | `O(k_it · N · T)` | Iterações do solver × células × passos de tempo |
| PINN — treinamento | `O(E · S · c · B · L · W²)` | Iterações de treino × pontos por iteração × tamanho da rede |
| PINN — inferência | `O(M · L · W²)` | Pontos avaliados × tamanho da rede |

No caso de referência, a simulação CFD levou aproximadamente **41 minutos em 32 processos**, enquanto o treinamento completo da PINN levou aproximadamente **20,5 dias em uma NVIDIA A40**. Em contrapartida, depois de treinada, a rede avalia novos campos por *forward pass*, em milissegundos a segundos, conforme o lote avaliado.

A comparação evidencia a troca entre um custo inicial elevado de treinamento e um custo marginal baixo de inferência. Portanto, a vantagem computacional da PINN depende da reutilização do modelo em múltiplas consultas; o treinamento não é mais barato que uma simulação CFD isolada. As hipóteses, estimativas de memória, parâmetros e ressalvas da análise estão detalhados no documento complementar.

---

## Estrutura do Repositório

```
TCCAnaliseGMTComIA/
├── README.md                                  ← este arquivo
├── custo_computacional_CFD_vs_PINN.md         ← análise de complexidade e custos CFD × PINN
│
├── 2o semestre/                               ← FASE 2: TURBULENTO (versão final)
│   ├── CFD/new_sim_turb/                      ← caso de referência k-ω SST (teto μt/μ = 1e7)
│   │   ├── HANDOFF_novo_cfd.md                ← motivação, convenções medidas, armadilhas
│   │   ├── make_solve_csv_journal.py          ← gera o journal TUI que resolve e exporta CSV
│   │   ├── solve_csv.slurm                    ← job de solve (teste de 20 passos → produção)
│   │   ├── check_journal.py / check_field.py  ← validação de journal e coerência física
│   │   ├── analise_esteira.py / esteira.png   ← verifica se o desprendimento de vórtices sobreviveu
│   │   ├── generate_movie_cfd.py / movie.slurm← vídeos do escoamento (CFD)
│   │   ├── geometria_malha/malha_simples_boi.msh.h5
│   │   └── Relatório/                         ← relatório do CFD, figuras, setup.cas.h5
│   │
│   └── treinos_resultados/10-29_ema/          ← rodada final da PINN (SIREN + EMA)
│       ├── pinn_ema_1029.py                   ← script de treino (Cells 1–16)
│       ├── pinn_ema_job.slurm                 ← job SLURM do treino
│       ├── inferencia_ema_sem_vis.py          ← inferência, métricas e figuras
│       └── inferencia_ema1_best/
│           ├── inferencia_ema1_ema/           ← resultados do modelo EMA (época 49.200)
│           ├── inferencia_ema1_siren/         ← resultados da rede de treino (época 49.850)
│           └── inferencia_ema1_comparacao/    ← EMA × rede de treino
│
├── CFD/                                       ← FASE 1: CFD laminar (ground-truth da validação)
│   ├── SIMULACAO_CFD.txt
│   ├── Dados/link zip dados.txt               ← link do dataset laminar (~8,4 GB)
│   ├── Prints Ansys/
│   └── escoamento vel e pressao 4k.mp4 / t100 escoamento final 4k.png
│
├── pinn_codes/                                ← FASE 1: código da PINN laminar
│   ├── pinn_c_pre_banca/PINN - Artigo.ipynb   ← versão antiga (min-max anisotrópico)
│   └── pinn_d_banca_sem1/pinn_normalizada.py  ← versão final laminar (z-score isotrópico)
│
├── pinn_results/                              ← FASE 1: resultados laminares
├── scripts/                                   ← FASE 1: ferramentas auxiliares
│   ├── Cálculo Média e Desvio Padrão Features/
│   ├── Classificação de Pontos no Domínio/
│   ├── Inferência e Plots Estatísticos/
│   ├── Resíduos [SI]/
│   └── Vídeo de Inferência/
│
├── HANDOFF_treino_29-10_ema1.md               ← rastreabilidade das rodadas (sst → siren → ema)
└── Material Suplementar Artigo/
    └── Materiais Suplementares.pdf            ← apêndices e verificações
```

---

## Como Reproduzir

### Pré-requisitos

```
Python 3.11
TensorFlow 2.21 (com CUDA/cuDNN; o treino usa XLA)
NumPy, Pandas, Matplotlib, SciPy
ANSYS Fluent 2025 R2 (somente para regenerar o CFD)
GPU com ≥ 40 GB (o treino de referência usou 1× NVIDIA A40 48 GB)
ffmpeg (somente para os vídeos)
```

> **Caminhos.** Os scripts foram escritos para o cluster Mauá HPC e usam caminhos absolutos. Antes de rodar, ajuste:
> - no treino, `CFD_DIR` e `TRAIN_DIR` (Cell 3 de `pinn_ema_1029.py`);
> - na inferência, `TREINO_DIR` e o dicionário `RUNS` (seção 1 de `inferencia_ema_sem_vis.py`);
> - nos `.slurm`, as linhas `cd` e `--output`.

### 1. Simulação CFD (opcional, se já tiver os CSVs)

```bash
cd "2o semestre/CFD/new_sim_turb"
sbatch probe_mesh.slurm                 # confere zonas, contagem e qualidade da malha
python make_solve_csv_journal.py        # gera o journal de solve + exportação
python check_journal.py JOURNAL_solve_csv
sbatch solve_csv.slurm 20               # TESTE: 20 passos → results_test/
sbatch solve_csv.slurm 1000             # PRODUÇÃO: só após o teste provar que o teto 1e7 pegou
python check_field.py results/csv/t_01000.csv   # o campo é fisicamente coerente?
python analise_esteira.py results               # o desprendimento de vórtices sobreviveu?
```

### 2. Treino da PINN

```bash
cd "2o semestre/treinos_resultados/10-29_ema"
mkdir -p logs                           # o SLURM precisa da pasta antes de abrir o .out
sbatch pinn_ema_job.slurm               # ou: python -u pinn_ema_1029.py
```

O modo é escolhido por `DEBUG_MODE` (Cell 15): `"fast"` (5 ép., teste), `"calibration"` (20 ép., mede tempo/época), `"intermediate"` (500), `"medium"` (1.000), `"full"` (50.000, produção). Use `TEST_MODE = True` (Cell 3) para uma amostra pequena dos snapshots. Para treinar do zero, desative o warm start na Cell 3.

Saídas em `saida/`: `historico/training_log_ema1.csv`; `pinn_ema1_checkpoints/` (checkpoints `_siren_` e `_ema_` a cada 100 épocas, mais os `_best`); `pinn_ema1.metadata.json` (normalização, arquitetura e flags — a inferência lê e confere).

### 3. Inferência, métricas e figuras

```bash
python inferencia_ema_sem_vis.py --list                     # lista checkpoints
python inferencia_ema_sem_vis.py --rede ambas               # EMA + rede de treino + comparação
python inferencia_ema_sem_vis.py --rede ema --checkpoint <arquivo>.weights.h5
python inferencia_ema_sem_vis.py --rede ambas --diff-slices # + slices da diferença EMA − treino
python inferencia_ema_sem_vis.py --times 10,30,58,100 --plane xz
python inferencia_ema_sem_vis.py --selftest-only            # só o autoteste das hard constraints
```

Gera, por rede: `slices/`, `scatter/`, `histograms/`, `loss_history/`, e `summary/final_metrics_snapshot.csv` (MAE, RMSE, bias, R², r e MAP, lineares e log). Com `--rede ambas`, gera também a pasta de comparação EMA × treino.

### Fase 1 (laminar)

Instruções completas em [Fase 1](#fase-1--validação-laminar-arquivo).

---

## Acesso aos Dados

- **Dataset turbulento (Fase 2):** 1.000 snapshots × 211.579 células, mais derivadas, dados de parede e metadata.
  > ⚠️ **TODO:** adicionar o link público do dataset turbulento (ex.: `2o semestre/CFD/new_sim_turb/Dados/link.txt`).
- **Dataset laminar (Fase 1):** 1.000 snapshots × 213.146 células, ~8,4 GB compactado. Link em `CFD/Dados/link zip dados.txt`.

Os arquivos `.cas.h5` e `.msh.h5` da rodada turbulenta estão no repositório e permitem regenerar o CFD com o Fluent.

---

## Limitações Conhecidas

1. **Geometria simplificada.** O GMT é representado por um cilindro sobre solo plano, sem detalhes estruturais, sem a abertura da cúpula e sem o relevo do sítio (Las Campanas).

2. **Validação mede interpolação, não extrapolação.** A divisão intercalada (18/2 a cada 20 instantes) deixa cada instante de validação a 0,1–0,2 s de um instante de treino. Mede a suavidade da solução no tempo, não a capacidade de prever instantes fora da janela simulada. O script já tem um modo de validação por blocos (`VAL_MODE`).

3. **Baixa sensibilidade a k muito pequeno.** A representação logarítmica de `k`, com piso que evita ln 0, torna a rede pouco sensível a k < 10⁻³ m²/s², onde a turbulência é praticamente nula.

4. **ν_t derivado tem erro relativo maior.** A rede não prevê ν_t: ele é calculado pela fórmula do SST a partir de k, ω e S. Em escala linear o ajuste é bom (MAP ≈ 8,5 %); em log₁₀ o R² cai para ≈ 0,70. A causa provável é o ramo do limitador de cisalhamento, sensível às derivadas da velocidade junto às paredes.

5. **Turbulência de entrada decai quase imediatamente.** Com TI = 5 % e μ_t/μ = 10, a turbulência imposta no inlet decai em fração de milímetro. Na prática, toda a turbulência é gerada pelo cilindro e pelo solo. Um sítio real exigiria um perfil de camada limite atmosférica no inlet.

6. **Funções de parede.** O CFD usa funções de parede (y⁺ ~ 10⁴, sem inflation layers). Os resíduos das EDPs são mascarados na primeira camada, e k e ω junto às paredes vêm apenas dos dados.

7. **Estudo formal de independência de malha não realizado.** Sem refinamento sistemático (GCI com três malhas) nem comparação de C_d, C_l, St.

8. **Velocidade de vento única.** Treinada só com V∞ = 17 m/s; não funciona como surrogate paramétrico.

9. **Validação contra CFD, não contra experimento.** A PINN herda as hipóteses e os erros do modelo URANS k-ω SST usado como referência.

10. **Custo de treino.** ~20,5 dias em uma A40 para um único caso. O ganho frente ao CFD aparece na inferência repetida ou num modelo paramétrico que substitua várias simulações. A análise assintótica e a discussão de amortização estão em [Custo Computacional: CFD vs. PINN](custo_computacional_CFD_vs_PINN.md).

---

## Trabalhos Futuros

- Incluir **V∞ como entrada da rede** e treinar com várias velocidades, para um único modelo representar diferentes condições de vento.
- Usar **geometrias mais próximas da real**, com a estrutura do telescópio e o relevo da montanha, e uma **entrada de vento com plano inclinado** (maior fidelidade ao relevo do GMT).
- **Validar por extrapolação temporal**, com blocos contíguos retidos ou simulações mais longas.
- Usar as derivadas exportadas (`deriv/`) para medir o **piso de resíduo do próprio CFD** (separar o erro de discretização do solver do erro da rede).
- Impor um **perfil de camada limite atmosférica** no inlet.

---

## Fase 1 — Validação Laminar (arquivo)

<details>
<summary><b>Clique para expandir: configuração, métricas e pipeline da fase laminar</b></summary>

### Propósito

O CFD foi rodado em regime **laminar**, mesmo com Re ≈ 6,3×10⁷ (fisicamente turbulento), como escolha metodológica: validar a pipeline da PINN (normalização, hard constraints, amostragem estratificada, resíduos e pós-processamento) sem a interferência de um modelo de turbulência. A fidelidade fenomenológica ficou para a Fase 2.

### CFD laminar

- **Software e malha:** ANSYS Fluent 2026 R1 (Student). 213.146 células poliédricas (Watertight Workflow), com refino por Bodies of Influence.
- **Solver:** Pressure-Based, transiente, laminar, Δt = 0,1 s, 1.000 passos.
- **Contornos:** os mesmos da Fase 2, sem as grandezas turbulentas.
- **Documentação:** setup completo em `CFD/SIMULACAO_CFD.txt`.

### Métricas finais — `pinn_d_banca_sem1` (t = 100 s, n = 213.146)

Arquitetura: MLP residual, 6 × 512, `tanh`.

| Var | MAE | RMSE | Bias | r | R² | Acc(10%) | Acc(20%) |
|---|---|---|---|---|---|---|---|
| u | 0,29 m/s | 0,67 m/s | +0,016 | 0,986 | 0,971 | 96,4 % | 99,2 % |
| v | 0,43 m/s | 0,89 m/s | +0,031 | 0,993 | 0,986 | 94,5 % | 98,5 % |
| w | 0,25 m/s | 0,60 m/s | −0,010 | 0,965 | 0,929 | 97,1 % | 99,4 % |
| \|V\| | 0,41 m/s | 0,80 m/s | +0,045 | 0,990 | 0,979 | 94,9 % | 99,0 % |
| P | 2,89 Pa | 6,66 Pa | +0,205 | 0,996 | 0,993 | 97,2 % | 99,3 % |

Acc(X%) é o percentual de pontos com erro absoluto menor que X% da escala física: V∞ para velocidades e ½ρV∞² ≈ 177 Pa para a pressão.

> As métricas da Fase 1 e da Fase 2 **não são diretamente comparáveis**: dados de referência, malhas e física são diferentes. Ainda assim, a PINN turbulenta reduz o MAE em todas as variáveis de escoamento.

### Evolução metodológica da fase laminar

| Versão | Normalização | Resultado |
|---|---|---|
| `pinn_c_pre_banca` | Min-max anisotrópico | r(u) ≈ 0, r(v) = 0,33, r(P) = 0,90, bias em v = −9,5 m/s |
| `pinn_d_banca_sem1` | z-score isotrópico + esquema híbrido nas saídas | r ≥ 0,965 em todas as variáveis, bias praticamente nulo |

A migração resolveu três problemas: **modo trivial em u e w** (a versão antiga colapsava para u ≈ 0 e w ≈ 0); **bias sistemático em v** (subestimava v em ~9 m/s); **cilindro deformado** (a normalização anisotrópica transformava o cilindro numa elipse de razão 3,16:1, comprometendo a `HardConstraintLayer`).

As evidências de aprendizado real (generalização temporal, loss de validação monotônica, resíduos em pontos sem rótulo, histogramas centrados, estruturas físicas emergentes) estão em `Material Suplementar Artigo/Materiais Suplementares.pdf`.

### Pipeline laminar

```bash
# 1. Estatísticas de normalização (o JSON já está no repositório)
cd "scripts/Cálculo Média e Desvio Padrão Features" && python calculo_media_dp_features.py

# 2. Treino (TEST_MODE = True para sanity-check rápido)
#    Atenção: o script está com n_neurons=256; use 512 para reproduzir as métricas acima
cd pinn_codes/pinn_d_banca_sem1 && python pinn_normalizada.py

# 3. Inferência e plots
cd "scripts/Inferência e Plots Estatísticos" && python inferencia_new_norm.py

# 4. Resíduos em unidades SI
cd "scripts/Resíduos [SI]" && python plot_residuos_si.py /caminho/para/training_log_segregated.csv

# 5. Vídeos comparativos CFD × PINN (requer ffmpeg)
cd "scripts/Vídeo de Inferência" && python generate_movie.py [--skip-cache] [--skip-inference] [--test-mode]
```

Os CSVs laminares (`timestep-NNNN.csv`) têm as colunas: `cellnumber, x-coordinate, y-coordinate, z-coordinate, pressure, x-velocity, y-velocity, z-velocity`. Após o download, ajuste `SNAPSHOT_DIR` nos scripts.

</details>

---

## Referências

- ABADI, M. et al. TensorFlow: a system for large-scale machine learning. *OSDI*, 2016.
- ANSYS, Inc. *Ansys Fluent Theory Guide*, Release 2025 R2, 2025.
- BAYDIN, A. G. et al. Automatic differentiation in machine learning: a survey. *JMLR*, v. 18, n. 153, 2018.
- GLOROT, X.; BENGIO, Y. Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, 2010.
- KARNIADAKIS, G. E. et al. Physics-informed machine learning. *Nature Reviews Physics*, v. 3, p. 422–440, 2021.
- KINGMA, D. P.; BA, J. Adam: a method for stochastic optimization. *ICLR*, 2015.
- MACMYNOWSKI, D. G.; ANDERSEN, T. Wind buffeting of large telescopes. *Applied Optics*, v. 49, n. 4, p. 625, 2010.
- POLYAK, B. T.; JUDITSKY, A. B. Acceleration of stochastic approximation by averaging. *SIAM J. Control Optim.*, v. 30, n. 4, p. 838–855, 1992.
- RAISSI, M.; PERDIKARIS, P.; KARNIADAKIS, G. E. Physics-informed neural networks. *J. Comput. Phys.*, v. 378, p. 686–707, 2019.
- SHARMA, P. et al. A review of physics-informed machine learning in fluid mechanics. *Energies*, v. 16, n. 5, 2023.
- SITZMANN, V. et al. Implicit neural representations with periodic activation functions. *NeurIPS*, 2020.
- SUN, L. et al. Surrogate modeling for fluid flows based on physics-constrained deep learning without simulation data. *CMAME*, v. 361, 112732, 2020.
- VOGIATZIS, K. et al. Computational fluid dynamics modeling of GMT. *Proc. SPIE*, 2018.

**Infraestrutura:** cluster Mauá HPC, nó gn01 (3× NVIDIA A40 48 GB).

---

## Citação

```bibtex
@misc{friedrich2026gmtpinn,
  title        = {An{\'a}lise de Escoamento do Ar no Telesc{\'o}pio Gigante de Magalh{\~a}es Usando IA},
  author       = {Friedrich, Konrad Souza and Saito, Taynah Tamie Masunaga and Moraes, Thiago Correa e Silva de and Bonilha, Yasmin Pacheco Gil},
  year         = {2026},
  howpublished = {Trabalho de Conclus{\~a}o de Curso, Centro Universit{\'a}rio do Instituto Mau{\'a} de Tecnologia},
  note         = {Orientadores: Eduardo Lobo Lustosa Cabral e Rodrigo Alvite Romano}
}
```

## Licença

Este repositório é parte de um Trabalho de Conclusão de Curso. O uso do código e dos dados está sujeito às políticas da instituição e aos termos das licenças ANSYS usadas na geração do CFD.

## Contato

Para questões técnicas ou colaborações, abra uma *issue* neste repositório. Trabalho relacionado às atividades do Núcleo de Sistemas Eletrônicos Embarcados (NSEE) do IMT, que participa de projetos associados ao GMT.
