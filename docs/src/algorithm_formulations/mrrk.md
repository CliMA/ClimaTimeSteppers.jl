# Multirate Runge--Kutta Methods

Many atmospheric and climate models involve processes that evolve on very different timescales. Integrating a fast process at the timestep dictated by the slowest process is wasteful; integrating everything at the fast timestep is prohibitive. Multirate methods address this by using different step sizes for different processes.

Consider an ODE split into a *slow* component $f_S$ and a *fast* component $f_F$:
```math
\frac{du}{dt} = f_S(u, t) + f_F(u, t)\,.
```
The slow component can be stepped with a large $\Delta t$, while the fast component is resolved using many small substeps — each of size $\delta t \ll \Delta t$.

## Multirate (Outer + Inner) Framework

`ClimaTimeSteppers.jl` provides a `Multirate(fast, slow)` wrapper that pairs any inner (fast) algorithm with any outer (slow) algorithm:

```julia
alg = Multirate(LSRK54CarpenterKennedy(), WSRK3())
```

At each outer stage, the slow tendency $f_S$ is evaluated and held fixed; the inner solver then integrates $f_F$ over the substep interval $[\tau_{i-1}, \tau_i]$ using however many fast steps are needed to resolve it.

## Sussman–Knoth–Ascher–Wicker (SKAW) Methods

[SKAW2012](@cite) defines stage values $U^{(i)} = v_i(\tau_i)$ as the solution to the *inner* ODE:
```math
\frac{dv_i}{d\tau}
  = \sum_{j=1}^i \frac{a_{ij} - a_{i-1,j}}{c_i - c_{i-1}} f_S(U^{(j)}, \tau_j)
  + f_F(v_i, \tau),
\quad \tau \in [\tau_{i-1}, \tau_i]\,,
```
where $\tau_i = t + \Delta t c_i$ and $v_i(\tau_{i-1}) = U^{(i-1)}$. Integrating the inner ODE with a constant slow source yields:
```math
U^{(i)} = U^{(i-1)} + \Delta t \sum_{j=1}^i (a_{ij} - a_{i-1,j})\, f_S(U^{(j)}, \tau_j)\,.
```
When $c_i = c_{i-1}$, the integration interval shrinks to zero and the stage reduces to a direct algebraic correction.
The final accumulation stage is treated analogously with $a_{N+1,j} = b_j$ and $c_{N+1} = 1$.

### Low-storage outer solver

When the outer solver is a [Low-Storage RK](lsrk.md) method with coefficients $(A, B, c)$, the inner ODE simplifies to:
```math
\frac{dv_i}{d\tau}
  = \frac{B_{i-1}}{c_i - c_{i-1}}\, dU_S^{(i-1)}
  + f_F(v_i, \tau),
\quad \tau \in [\tau_{i-1}, \tau_i]\,,
```
where $dU_S^{(i)}$ is the low-storage accumulated slow increment:
```math
dU_S^{(i)} = f_S(U^{(i)}, \tau_i) + A_i\, dU_S^{(i-1)}\,.
```

## Multirate Infinitesimal Step (MIS) Methods

Multirate Infinitesimal Step (MIS) methods ([WKG2009](@cite), [KW2014](@cite)) generalize the SKAW framework with additional coupling coefficients. For stage $i$, starting from initial condition $v_i(0) = u^n + \sum_{j < i} \alpha_{ij}(U^{(j)} - u^n)$, the inner ODE is:
```math
\frac{dv_i}{d\tau}
  = \sum_{j=1}^{i-1} \frac{\gamma_{ij}}{d_i \Delta t}(U^{(j)} - u^n)
  + \sum_{j=1}^{i-1} \frac{\beta_{ij}}{d_i} f_S(U^{(j)},\, t + \Delta t c_j)
  + f_F\!\left(v_i,\; t + \Delta t \widetilde{c}_i + \frac{c_i - \widetilde{c}_i}{d_i}\tau\right),
\quad \tau \in [0, \Delta t\, d_i]\,,
```
with $U^{(i)} = v_i(\Delta t\, d_i)$. The method is specified by lower-triangular matrices $\alpha$, $\beta$, $\gamma$, from which the derived quantities are:
```math
d_i = \sum_j \beta_{ij}, \qquad
c = (I - \alpha - \gamma)^{-1} d, \qquad
\widetilde{c} = \alpha c\,.
```

### Implemented MIS algorithms

The following MIS methods from [KW2014](@cite) are implemented as subtypes of `MultirateInfinitesimalStep`:

| Algorithm | Stages | Order | Notes |
|:---|:---|:---|:---|
| `MIS2`    | 3 | 2 | Second-order |
| `MIS3C`   | 3 | 3 | Third-order (with coupling) |
| `MIS4`    | 4 | 3 | Four-stage, third-order |
| `MIS4a`   | 4 | 3 | Variant of MIS4; note a corrected coefficient is used (see source) |
| `TVDMISA` | 3 | 2 | Total variation diminishing |
| `TVDMISB` | 3 | 2 | Total variation diminishing (variant B) |

## Wicker--Skamarock Methods

Wicker and Skamarock ([WS1998](@cite), [WS2002](@cite)) define a simpler class of multirate schemes where each stage resets the inner ODE initial condition to $u^n$:
```math
\begin{aligned}
v_i(t) &= u^n\,,\\
\frac{dv_i}{d\tau}
  &= f_S(U^{(i-1)},\, t + \Delta t\, c_{i-1})
  + f_F(v_i, \tau),
\quad \tau \in [t,\, t + \Delta t\, c_i]\,,\\
U^{(i)} &= v_i(t + \Delta t\, c_i)\,.
\end{aligned}
```
This is a special case of MIS with $\alpha = \gamma = 0$ and a strictly lower-triangular $\beta$ matrix whose subdiagonal entries are $\beta_{i,\, i-1} = c_i$ (all other entries zero).

> [!NOTE]
> The code (`mis.jl`) uses a shifted internal convention: it stores `F[i] = f_S(U^{(i-1)})` and
> places the corresponding coefficient on the *diagonal* of the β matrix rather than the
> subdiagonal. This is numerically equivalent to the paper convention above, but means that β
> tableaux stored in the code are shifted by one column relative to the mathematical definition.

### Implemented Wicker--Skamarock algorithms

| Algorithm | Stages | Order | Reference |
|:---|:---|:---|:---|
| `WSRK2` | 2 | 2 | [WS1998](@cite), $c = (0, 1/2)$ |
| `WSRK3` | 3 | 2 (3 for linear problems) | [WS2002](@cite), $c = (0, 1/3, 1/2)$ |

## Step-exchange (split-explicit) methods

The methods above are stage-exchange methods: they evaluate the slow tendency $f_S$ again at every outer stage.
A step-exchange method evaluates $f_S$ only at whole-step states and keeps the result fixed, as the frozen slow forcing, while the fast system sub-cycles over the full step.
Atmospheric dynamical cores use this split-explicit composition, with the expensive physics in the slow tendency and the acoustic and gravity waves in the fast tendency.

Two step-exchange outer methods are provided:

| Algorithm | Slow evaluations per step | Order |
|:---|:---|:---|
| `ForwardEulerForcing` | 1 | 1 |
| `HeunForcing` | 2 | 2 |

`ForwardEulerForcing` freezes $f_S$ at the step start state and sub-cycles the fast system once over $\Delta t$.
`HeunForcing` freezes $f_S$ at the step start state, sub-cycles to a predicted end state, evaluates $f_S$ again at the predicted end state, averages the two evaluations, and sub-cycles again from the step start state with the averaged forcing.

With $\Phi^{\Delta t}[f]$ the sub-cycle of the fast system with tendency $f$ over the step $\Delta t$, `ForwardEulerForcing` is
```math
u^{n+1} = \Phi^{\Delta t}\big[f_F + G\big](u^n)\,, \qquad G = f_S(u^n)\,,
```
and `HeunForcing` is
```math
\begin{aligned}
G_1 &= f_S(u^n)\,, \qquad G_2 = f_S\Big(\Phi^{\Delta t}\big[f_F + G_1\big](u^n)\Big)\,,\\
u^{n+1} &= \Phi^{\Delta t}\big[f_F + \tfrac{1}{2}(G_1 + G_2)\big](u^n)\,.
\end{aligned}
```
Without a fast tendency, the two methods are the forward Euler method and Heun's method for $f_S$, which gives them their names.

The slow component `f2` of the `SplitFunction` is a `ClimaODEFunction` with explicit and limited tendencies only.
They fill the frozen slow forcing pair `G`, `G_lim`, and the `cache!` of `f2` runs at the state before each evaluation.
The fast component `f1` is a `ClimaODEFunction`, so the inner algorithm can be an `IMEXAlgorithm`.
The fast sub-cycle adds `G` to the explicit tendency and `G_lim` to the limited tendency of `f1`.
The caller passes the length of the inner step as `fast_dt`, and the final inner step is shortened to end at the step end.
For a reversed time span, the sub-cycle runs backward with steps of length `fast_dt`.

### Cache updates

The fast component `f1` has three cache updates with distinct roles:

- `cache_imp!` updates the cache inside the sub-cycle, as both cache updates of the inner integrator.
- `initialize!` runs at `init` and at the start of each sub-cycle, at the step start state, after the slow forcing is evaluated.
  It defaults to `cache!`.
  A quantity of the start state that the fast tendency reads, for example a reference field that it subtracts, is computed here.
  Cache quantities that `cache_imp!` does not compute keep the values of the last update before the sub-cycle, so `initialize!` must compute those that the fast tendency reads.
- `cache!` runs at the end of each step, at the step result, after `constrain_state!` of `f1`.

`HeunForcing` evaluates the slow forcing at the predicted end state between its two sub-cycles.
The `initialize!` of the second sub-cycle therefore restores the cache at the step start state.

### Implicit slow tendency

A stiff slow tendency, which a frozen forcing cannot integrate stably and which the sub-cycle need not solve at every inner step, is solved as a separate operator of an [`OperatorSplitFunction`](operator_splitting.md).
The first-order arrangement is
```julia
f = CTS.OperatorSplitFunction((f_slow_implicit, CTS.SplitFunction(f_fast, f_slow)); cache!)
alg = LieTrotterGodunov((IMEXAlgorithm(ARS343(), newton), Multirate(inner, ForwardEulerForcing())))
```
and the second-order arrangement solves the implicit slow tendency over half a step before and after the sub-cycles:
```julia
alg = StrangMarchuk((IMEXAlgorithm(ARS343(), newton), Multirate(inner, HeunForcing())))
```
The implicit slow operator has an algorithm of its own, which need not be the inner algorithm.

### State updates in the sub-cycle

A process with a solver of its own that must act at every inner step, such as a fast microphysics update, is an operator of a split in the fast component:
```julia
f_fast = CTS.OperatorSplitFunction((f_acoustic, CTS.StepFunction(fast_update!)))
alg = Multirate(LieTrotterGodunov((IMEXAlgorithm(ARS232(), newton), DirectStep())), HeunForcing())
```
The frozen forcing is added to the single `ClimaODEFunction` operator of the split, and the other operators are advanced as they are.
Each inner step advances the operators of the split one after another over the inner step, and `HeunForcing` runs the updates in both sub-cycles.
The updates of the first sub-cycle enter only the predicted end state.
The update in this example has no `cache!` of its own, because it reads only quantities that `cache_imp!` of `f_acoustic` computes, and the inner step of `f_acoustic` ends with `cache_imp!`.
The section on cache updates of the [operator splitting page](operator_splitting.md) describes when an operator can rely on the cache update of the operator before it.
The update must be bounded on its own, because no `lim!` runs between the update and the next inner step.
It must also preserve the continuity of the state, unless the fast `OperatorSplitFunction` has a `dss!`, which then runs after the last operator of each inner step.
The `constrain_state!` of the fast `OperatorSplitFunction` runs at the end of each step.
Its `ClimaODEFunction` operator must have no `constrain_state!` of its own, and the setup raises an error if it has one.

### Choosing a family

The two families differ in the states at which the fast and slow components exchange information.
A stage-exchange method evaluates the slow tendency at intermediate stage states and integrates the fast system over partial stage intervals.
A step-exchange method evaluates the slow tendency only at whole-step states, and the order of the outer method sets the number of evaluations.
`HeunForcing` reaches second order with two evaluations per step, as the stage-exchange method `WSRK2` does.
Choose stage exchange when the accuracy of the fast and slow components is coupled through the stages.
Choose step exchange when the slow tendency is expensive, or when stiff slow terms are to be solved once per step, as a separate operator, instead of at every inner step.

### Relation to the literature

The stage-exchange family is the multirate infinitesimal step formulation.
A tableau-based implicit-explicit multirate method also exists (IMEX-MRI-GARK, [Chinomona2021](@cite)), and ClimaTimeSteppers does not implement it.
