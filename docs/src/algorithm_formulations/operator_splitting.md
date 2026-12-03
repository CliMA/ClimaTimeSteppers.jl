# Operator Splitting

Some processes of a model come with a solver of their own, such as a column physics update with exact exponential decay or a saturation adjustment.
Others are integrated more accurately or at lower cost with a method of their own, such as an implicit part with a different tableau.
Operator splitting advances such processes one after another, each over the whole step, instead of combining their tendencies in the stages of one method.

## Operators and their flows

Consider an ODE whose right-hand side is a sum of operators,
```math
\frac{du}{dt} = A(u, t) + B(u, t)\,.
```
Write $\Phi_A^{h}$ for the map that advances the state over a step $h$ under $A$ alone, and $\Phi_B^{h}$ for $B$.
An operator splitting method approximates the flow of $A + B$ by a composition of these maps.

`LieTrotterGodunov` is the first-order composition
```math
u^{n+1} = \Phi_B^{\Delta t}\big(\Phi_A^{\Delta t}(u^n)\big)\,,
```
and `StrangMarchuk` the second-order symmetric composition
```math
u^{n+1} = \Phi_A^{\Delta t/2}\Big(\Phi_B^{\Delta t}\big(\Phi_A^{\Delta t/2}(u^n)\big)\Big)\,.
```
With more than two operators, `StrangMarchuk` advances all but the last operator over half a step in order, the last operator over the whole step, and the others again over half a step in reverse order.
The error of a composition depends on the commutator of the operators, and it vanishes when the operators commute.
A composition is no more accurate than its least accurate map.

## Time

A step of either method advances the integrator time by $\Delta t$ once.
Every operator covers the interval of the step from its start: with `LieTrotterGodunov`, each operator advances over $[t, t + \Delta t]$.
With `StrangMarchuk`, the first half step of $A$ covers $[t, t + \Delta t/2]$, $B$ covers $[t, t + \Delta t]$, and the second half step of $A$ covers $[t + \Delta t/2, t + \Delta t]$.
The state between two operators is not an approximation of the solution at any time.
The callbacks of the integrator therefore run only at the end of a full step, after the end-of-step hooks of the split.

## Usage

The functions of the operators form an `OperatorSplitFunction`, and the algorithms that advance them form the tuple of the splitting method, paired by position:
```julia
import ClimaTimeSteppers as CTS

f_physics = CTS.StepFunction(physics_step!)
f = CTS.OperatorSplitFunction((f_dynamics, f_physics); dss!, constrain_state!, cache!)
prob = CTS.ODEProblem(f, u0, tspan, p)

alg_dynamics = IMEXAlgorithm(ARS343(), NewtonsMethod())
alg_physics = DirectStep()
alg = LieTrotterGodunov((alg_dynamics, alg_physics))
integrator = CTS.init(prob, alg; dt)
```
An operator may be given in one of four forms:

| Operator | Algorithm |
|:---|:---|
| `ClimaODEFunction` | `IMEXAlgorithm`, `ExplicitAlgorithm` or `RosenbrockAlgorithm` |
| `StepFunction` | `DirectStep` |
| `SplitFunction` | `Multirate` |
| `OperatorSplitFunction` | `LieTrotterGodunov` or `StrangMarchuk` |

Each operator advances with one step of its algorithm over its interval.
A `StepFunction` contains a function `step!(u, p, t, dt)` that advances the state over `[t, t + dt]` in place.
A `Multirate` operator sub-cycles its fast component with steps of `fast_dt`, which is passed to `init`.
A nested `OperatorSplitFunction` is needed only to mix the two methods or to place a split inside the fast component of a step-exchange `Multirate` method; a nested `LieTrotterGodunov` gives the same result as the flat tuple.

## End-of-step hooks

The `dss!`, `constrain_state!` and `cache!` of the `OperatorSplitFunction` run once at the end of each step, after the last operator, in that order.
`dss!` and `constrain_state!` do nothing by default.
The keyword arguments of [`ClimaODEFunction`](@ref) describe these hooks, and [Adding DSS](@ref) describes where DSS enters the stages of an IMEX method.
A `ClimaODEFunction` operator applies its own `dss!`, and a `StepFunction` does not, so a `dss!` of the split is needed when a `StepFunction` leaves the state discontinuous.
The `cache!` of the split must leave the cache consistent for the first operator of the next step and for the callbacks.
By default, it is the cache update of the first operator.

## Cache updates

Every function has a cache update of the parts of the parameter cache that it reads: `cache!` and `cache_imp!` of a `ClimaODEFunction`, and `cache!` of a `StepFunction`.
The integrator keeps these parts consistent with the state at every point where the function is evaluated: at the stage states of a tendency, and at the start of each step of a `StepFunction`.
In a step of an operator splitting method, the cache updates run as follows:

- The first operator finds the cache consistent, from the end-of-step `cache!` of the split in the previous step or from `init`.
- Every other operator runs its cache update at the state it starts from, because the operator before it changed the state.
- Every operator runs its own cache update at the end of its step, as it does in an integration of its own. A `ClimaODEFunction` and a `StepFunction` run it according to their `update_cache`, and a step-exchange `Multirate` method runs the `cache!` of its fast component.
- A `SplitFunction` has no cache update of its own, because its `Multirate` method updates the cache at the start of its step.

!!! warning "Repeated cache updates"
    The split runs every cache update that these rules call for, also when the same update ran at the same state just before.
    This happens when two adjacent operators have the same cache update, and when the cache update at the end of the last operator is the `cache!` of the split.
    A repeated update gives the same result, and it costs the time of one more update.
    To avoid it, give the later operator, or the split, `cache! = Returns(nothing)` when the update before it already leaves consistent the parts of the cache that it reads.
    This holds only for that order of the operators.
    If the order changes, or the operator before it updates other parts of the cache, the operator reads a stale cache, and the results are wrong without an error.

At `init`, and at the start of each sub-cycle of a step-exchange `Multirate` method, the `initialize!` of each function runs at the state that the integration starts from.
By default, `initialize!` is `cache!`.
A function that reads quantities of the state an integration starts from, such as a reference field that the fast tendency subtracts, computes them in its `initialize!`.

## Choosing between operator splitting and a combined method

A combined method, such as an IMEX method or a step-exchange `Multirate` method, couples its tendencies at every stage.
Operator splitting couples its operators only between them, so a process in one operator acts on the state only after the operators before it.
Choose a combined method for terms whose coupling within the step matters, such as fast waves and the terms they exchange energy with.
Choose operator splitting for a process with a solver of its own, for a process that must keep a property such as positivity that its own update guarantees, and to integrate parts of a model with different methods.
`StrangMarchuk` reduces the error of the split to second order at the cost of a second half step of the halved operators.
