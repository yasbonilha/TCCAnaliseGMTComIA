# Custo computacional: CFD (URANS k-ω SST) vs. PINN

*Material complementar ao artigo — análise de complexidade assintótica (notação big-O) do solver de CFD e da rede neural informada por física, segregada entre **treino** e **inferência**.*

---

## 1. Por que comparar por complexidade, e não só por tempo de parede

Os tempos medidos (41 min de CFD, ~20,5 dias de treino da PINN) dependem de *hardware*, de implementação e do caso específico. A notação **big-O** descreve como o custo **escala** quando o problema cresce — mais células, mais passos de tempo, uma rede maior ou mais pontos de avaliação. É isso que explica *por que* a PINN é cara para treinar uma vez e barata para usar milhares de vezes, que é o argumento central do trabalho: o CFD paga o custo **toda vez** que se quer o campo; a PINN paga quase tudo **uma vez** e depois entrega o campo praticamente de graça.

As duas abordagens resolvem o mesmo problema físico (Navier–Stokes incompressível + transporte de k e ω), mas têm estruturas de custo opostas.

| | **CFD (Fluent, MVF)** | **PINN (SIREN + EMA)** |
|---|---|---|
| Custo dominante | resolver o sistema linear a cada passo | treinar a rede (otimização) |
| Pago… | toda vez que se simula | uma única vez |
| Avaliar um campo novo | = refazer a simulação | *forward pass* (milissegundos) |
| Escala com | nº de células × nº de passos | nº de parâmetros × nº de iterações |

---

## 2. Parâmetros do caso (para fixar os símbolos)

**CFD**
- `N` = células da malha = **211.579** (poliedros)
- `T` = passos de tempo resolvidos e exportados = **1.000** (Δt = 0,1 s); desses, **999** são usados pela PINN (o 1º instante é descartado)
- `k_it` = iterações do solver por passo = **~13,2** em média (teto de 50, nunca atingido)
- `V` = variáveis por célula ≈ 6 (u, v, w, p, k, ω)

**PINN**
- `L` = camadas ocultas = **6** (blocos SIREN)
- `W` = largura (neurônios por camada) = **512**
- `P` = parâmetros treináveis = **1.318.918** (≈ `L·W²`)
- `E` = épocas = **50.000**; `S` = steps por época = **100** → **5×10⁶ iterações**
- `B` = pontos processados por step = **48.000** de dado (1 snapshot) + **24.000** de colocação (física) = **72.000**
- `d` = dimensão da entrada = 4 (x, y, z, t); `O` = saídas = 6

> **Pool × por step (ponto de atenção).** A colocação tem um **pool** de `144.000` pontos (`N_COLL`), mas a cada step entra apenas uma fração dele: `COLL_STEP_SCALE = 0,5` → **24.000 pontos de colocação por step** (`N_COLL_PER_STEP`). O pool é o reservatório do qual se reamostra; o número que importa para o custo de um step é o **por step** (24 k), não o pool (144 k). Portanto o lote efetivo por iteração é `B = 48.000 + 24.000 = 72.000`.
>
> **Treino × validação.** Os 999 instantes são divididos de forma intercalada — a cada 20 consecutivos, 18 para treino e 2 para validação (~43,2 M de pontos de treino, ~4,75 M de validação). O batch de dado de cada step é **um snapshot de treino**; a validação não entra no custo por iteração (roda a cada `VAL_EVERY` épocas, não a cada step).

---

## 3. CFD — complexidade

O Fluent resolve, a cada passo de tempo, um sistema de equações algébricas (uma equação por célula por variável) vindo da discretização por volumes finitos. Como o escoamento é transiente, isso se repete `T` vezes.

### 3.1 Custo de um passo de tempo

O gargalo é **resolver o sistema linear** `A·x = b`, com `A` de ordem `~N`. Em CFD com solver iterativo (multigrid algébrico, padrão do Fluent):

- Um solver linear **ideal** (multigrid bem condicionado) resolve o sistema em tempo **quase linear** no nº de incógnitas:
$$ \text{custo}_{\text{linear}} = O(N) \quad\text{(caso ideal, multigrid)} $$
- Na prática, com `k_it` iterações não-lineares (SIMPLE) por passo e multigrid por dentro, o custo por passo fica em
$$ O(k_{it} \cdot N) $$

> Para contraste: um solver **direto** (eliminação) custaria entre $O(N^{1.5})$ e $O(N^{2})$ por passo — inviável nessa escala. Multigrid é o que mantém o CFD tratável.

### 3.2 Custo da simulação completa

$$ \boxed{\; C_{\text{CFD}} = O(k_{it} \cdot N \cdot T) \;} $$

Substituindo: `~13,2 × 211.579 × 1.000 ≈ 2,8×10⁹` "atualizações de célula". É isso que dá os **41 minutos em 32 processos**.

### 3.3 O ponto importante

**O custo do CFD é pago inteiro toda vez.** Querer o campo numa condição nova (outro vento, outra geometria, outro instante não exportado) significa **rodar `C_CFD` de novo**. Não existe "inferência barata" no CFD: avaliar = simular.

### 3.4 Memória

$$ M_{\text{CFD}} = O(N \cdot V) $$
Linear no nº de células. Para `N ≈ 2×10⁵` isso é modesto; o custo do CFD é de **tempo**, não de memória.

---

## 4. PINN — complexidade do *forward pass* (bloco comum a treino e inferência)

Tudo na PINN se apoia no custo de **uma avaliação da rede** (um ponto entrando, seis campos saindo). Para uma rede densa de `L` camadas e largura `W`, a avaliação é dominada pelas multiplicações matriz–vetor camada a camada:

$$ \boxed{\; C_{\text{fwd}}(1 \text{ ponto}) = O(L \cdot W^2) \;} $$

- `L·W² ≈ 6 × 512² ≈ 1,6×10⁶` operações por ponto ≈ nº de parâmetros `P`.
- A ativação SIREN (`sin(ω₀·z)`) é `O(1)` por neurônio — **não muda a ordem** em relação a uma rede `tanh`. SIREN custa o mesmo que a rede antiga; o ganho dela é de **qualidade** (derivadas não saturam), não de custo.

Para um lote de `B` pontos: `O(B · L · W²)`.

**Memória do forward:** `O(P + B·W)` — os parâmetros mais as ativações do lote.

---

## 5. PINN — TREINO

Treinar é repetir, por `E·S` iterações, três coisas: (1) um *forward*, (2) o cálculo do resíduo físico (que exige **derivadas**), e (3) o *backward* (gradiente dos pesos). O custo de treino é o do *forward* multiplicado por três fatores: o lote, as derivadas e o número de iterações.

### 5.1 O multiplicador das derivadas físicas

A loss física (continuidade + momento URANS + transporte de k e de ω) contém **derivadas de 2ª ordem** dos campos em relação a x, y, z. Cada ordem de derivação por *autodiff* custa, em ordem de grandeza, **o mesmo que um forward**. Logo:

- forward: `1×`
- 1ª derivada (∂u/∂x etc.): `~1×` adicional
- 2ª derivada (∇²u, laplacianos de k e ω): mais `~1×`

Isso coloca um **fator constante `c` (≈ 3–5)** na frente do custo por ponto de colocação — é a razão de a PINN ser cara de treinar mesmo com uma rede modesta. (Foi também o que forçou a correção do XLA: a 3ª derivada implícita quebrava a compilação; ver §3.A do handoff.)

### 5.2 Custo de uma iteração de treino

$$ C_{\text{iter}} = O\big(c \cdot B \cdot L \cdot W^2\big) $$
com `B = 72.000` pontos por step (48 mil de dado + 24 mil de colocação; ver §2) e `c` o fator das 2ª-derivadas + *backward*.

### 5.3 Custo total do treino

$$ \boxed{\; C_{\text{treino}} = O\big(E \cdot S \cdot c \cdot B \cdot L \cdot W^2\big) \;} $$

Ordem de grandeza: `5×10⁶ iterações × 7,2×10⁴ pontos × ~1,6×10⁶ ops × c`. São os **~20,5 dias em 1× A40 (48 GB)**. O que domina aqui é o **número de iterações** (`E·S = 5×10⁶`): a otimização é um processo sequencial e longo, e é o verdadeiro "preço" da PINN.

### 5.4 O EMA não muda a ordem

O modelo EMA (média móvel exponencial dos pesos, β = 0,999) atualiza `θ_EMA ← β·θ_EMA + (1−β)·θ` a cada step: isso é `O(P)` por iteração, **desprezível** frente ao `O(c·B·L·W²)` do passo. O EMA melhora o resultado (erro de validação ~33% menor, estável) a **custo computacional praticamente nulo**.

### 5.5 Memória de treino

$$ M_{\text{treino}} = O\big(P + B \cdot W \cdot L\big) $$
O segundo termo são as **ativações intermediárias** que o *autodiff* precisa guardar para o *backward*, por todas as camadas e para todo o lote. O que mais pesa aqui não é o dado (48 mil pontos, que só precisam de *forward*), e sim os **24 mil pontos de colocação**: sobre eles é montado o grafo das **2ª-derivadas** da loss física, e cada ordem de derivação guardada multiplica as ativações retidas. É por isso que o lote de dado é **um snapshot por vez** e a colocação é subamostrada a metade do pool (`COLL_STEP_SCALE = 0,5`): é o grafo das 2ª-derivadas que consome os 48 GB da GPU — o gargalo do treino é **memória de GPU**, não de disco. (Daí também a observação do backend: o dado não cabe todo na GPU de uma vez.)

---

## 6. PINN — INFERÊNCIA

Inferir é **só o forward** (item §4). Nada de derivadas, nada de *backward*, nada de otimização. Para avaliar o campo em `M` pontos:

$$ \boxed{\; C_{\text{inf}}(M) = O\big(M \cdot L \cdot W^2\big) \;} $$

- **Independe de `E`, `S`, `c` e do número de snapshots de CFD.** Toda a informação dos 999 instantes de treino já está "congelada" nos 1,3 M de pesos.
- Avaliar um instante inteiro do domínio é um único *forward* em lote → **milissegundos a segundos**, contra os **minutos a dias** de refazer o CFD.
- É contínua em (x, y, z, t): dá para pedir o campo em **qualquer** ponto e **qualquer** instante, inclusive entre snapshots, sem reinterpolar malha.

**Memória de inferência:** `O(P + M·W)` — sem o grafo de *autodiff*, cabe folgado; `M` pode ser fatiado à vontade.

---

## 7. Síntese

| Fase | Complexidade | Escala com | Pago |
|---|---|---|---|
| **CFD (simular)** | `O(k_it · N · T)` | células × passos | **toda vez** |
| **PINN — treino** | `O(E · S · c · B · L · W²)` | iterações × pontos × tamanho da rede | **uma vez** |
| **PINN — inferência** | `O(M · L · W²)` | pontos avaliados × tamanho da rede | por consulta (barato) |

A troca é deliberada: **concentrar um custo de treino alto e único** (`~20,5 dias`) **para tornar a inferência quase gratuita** (`~segundos`). O CFD não tem essa assimetria — cada campo novo custa uma simulação inteira.

Em termos de amortização: a PINN "se paga" quando o nº de avaliações desejadas ultrapassa a razão `C_treino / C_CFD`. Para um uso em que se queira o campo em muitas condições, muitos instantes ou dentro de um laço (otimização de projeto, controle, análise em tempo quase real), a inferência `O(M·L·W²)` ganha do `O(k_it·N·T)` do CFD por ordens de grandeza — e esse é o cenário que justifica o surrogate.

---

### Notas sobre as hipóteses da análise

- `C_fwd = O(L·W²)` supõe camadas densas de largura uniforme `W`; com larguras distintas seria `O(Σ Wᵢ·Wᵢ₊₁)`. A forma `L·W²` vale aqui porque todas as 6 camadas têm 512 neurônios.
- O fator `c` das derivadas é tratado como constante (não altera a ordem assintótica), mas na prática é o que mais pesa no tempo de parede do treino — por isso aparece explícito.
- No CFD, `O(N)` por passo pressupõe solver multigrid (comportamento quase linear); um solver direto seria super-linear e inviável nessa escala. O `k_it` captura a parte não-linear (iterações SIMPLE por passo).
- Custos de I/O (leitura dos 999 snapshots, ~30 min; escrita de resultados do Fluent, a maior parte dos 41 min) são lineares e **fora** da análise de complexidade do *cômputo* — são custo de dados, não de álgebra.
