# it’s all poisson

relating all common distributions via poisson processes:

| Question | Distribution |
| --- | --- |
| How many arrivals in [0,t]? | Poisson |
| How long until first arrival? | Exponential |
| How long until r-th arrival? | Gamma |
| First arrival, discretized? | Geometric |
| r-th arrival, discretized? | Negative Binomial |
| Where is arrival, given count? | Uniform |
| Where is r-th arrival, given n total? | Beta |

```
Poisson Process (rate λ)
│
├── count in [0,t] ────────────────→ Poisson
│
├── wait for 1st arrival ──────────→ Exponential ──→ sum r ──→ Gamma
│
├── discretize time
│       └── wait for 1st success ──→ Geometric ───→ sum r ──→ Neg. Binomial
│
└── given n arrivals in [0,1]
        ├── where is any one? ─────→ Uniform
        └── where is r-th? ────────→ Beta
```

---

### The Memorylessness Spine

The reason everything connects is **memorylessness** — the Poisson process has no memory, and this property passes down:

$P(\text{wait} > s + t \mid \text{wait} > s) = P(\text{wait} > t)$

- Exponential is the **unique continuous** memoryless distribution
- Geometric is the **unique discrete** memoryless distribution
- Everything else is built by stacking or conditioning these

---

### Markov Chains

**Stationary distribution $\pi$:**
$\pi P = \pi$

The distribution you can't escape. If you start in \pi, you stay in \pi. Long-run fraction of time spent in state i is \pi_i.

**Intuition:** imagine water flowing through a network of pipes. \pi is when flow in = flow out at every node — equilibrium.

**Ergodicity:** for nice chains (irreducible + aperiodic), regardless of where you start:

$P^n_{ij} \to \pi_j \text{ as } n \to \infty$

The chain forgets its starting point. This is memorylessness at the macro level.

**Detailed balance** (reversibility):
$\pi_i P_{ij} = \pi_j P_{ji}$

Flow from i to j equals flow from j to i. If this holds, finding $\pi$ is easy — just solve pairwise equations instead of the full system.

---

### Continuous Time: The Generator

In continuous time, instead of a transition matrix $P$, you have a **generator matrix** Q where:

$Q_{ij} = \text{rate of jumping from } i \text{ to } j$

The diagonal is $Q_{ii} = -\sum_{j \neq i} Q_{ij}$ (total rate of leaving state i).

**The connection to Exponential:** the time spent in state i before jumping is:

$\text{Exp}!\left(\sum_{j\neq i} Q_{ij}\right)$

This is why continuous-time Markov chains ARE the Poisson process generalized — at each state you wait an exponential time, then jump. The memorylessness of exponential is exactly what makes the Markov property hold.

```
State 1 ──Exp(λ₁)──→ jump → State 2 ──Exp(λ₂)──→ jump → State 3 ...
         ↑                            ↑
   wait exponential            wait exponential
   (memoryless, so             (memoryless, so
    Markov holds)               Markov holds)
```

---

| Object | One line |
| --- | --- |
| Poisson | count of memoryless arrivals |
| Exponential | waiting time, no memory |
| Gamma | wait for r-th arrival |
| Geometric | discrete exponential |
| Negative Binomial | discrete gamma |
| Uniform | location given arrival happened |
| Beta | location of r-th order statistic |
| Markov Chain | memorylessness with states |
| CTMC | Markov chain + exponential sojourns |
| Poisson Process | simplest CTMC, one state |
