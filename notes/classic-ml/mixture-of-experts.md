# Mixture of Experts (classic view)

## Model

$$
p(y \mid x) = \sum_k \pi_k(x;\phi)\, p(y \mid x;\theta_k)
$$

- Gate $\pi_k(x)$ = a soft partition of input space; experts = local models
- It's a conditional mixture: latent $z_i$ = which expert generated $y_i$
- The point: if the data has genuinely different generative processes in different regions, one global model fits a compromise that's wrong everywhere. MoE lets capacity follow local complexity

## Fitting: why it's hard, why EM

- The log-sum $\sum_i \log \sum_k \pi_k p_k$ makes the likelihood non-convex
- Jensen gives the ELBO $\log \sum_k \pi_k p_k \ge \sum_k h_{ik} \log \frac{\pi_k p_k}{h_{ik}}$, tight when $h_{ik} \propto \pi_k p_k$ (the posterior)
- **E-step**: set responsibilities $h_{ik}$ to the posterior (tightens the bound). **M-step**: responsibility-weighted regressions for each expert + gate (closed form for GLM/linear experts)
- Only guarantees a **local** optimum of a lower bound on a non-convex objective

## Failure modes (statistical view)

1. **Collapse**: the symmetric fixed point ($h_{ik} = 1/K$) is unstable; one expert gets slightly ahead, takes more responsibility, gets more gradient, and the rest starve. Fixes: gate noise, load-balancing penalty (sensitive weight), capacity caps
2. **Identifiability**: invariant to permuting experts; with flexible gate + flexible experts the decomposition is underdetermined, so the gate can memorize assignments and generalization breaks. Fix with inductive bias: locality in the gate, weaker experts, regularized gate
3. **Bias–variance**: roughly, risk ≲ gate (routing) complexity + $\sum_k p_k \cdot$ complexity of expert $k$ on its region. You only win if the latent structure is real
4. **Covariate shift in routing**: under shift, inputs get routed to experts that never saw anything similar. Failure is silent, local and confident; monitor per-expert calibration

## Connections worth knowing

- **Gradient-boosted trees** are an additive ensemble of *hard-partition* MoEs (tree = gate, leaves = experts), learned greedily instead of jointly, so there's no collapse and regularization is natural. Cost: only axis-aligned partitions. This is a good lens on why GBDT wins on tabular data with threshold-like features
- **Regime switching**: Hamilton's Markov-switching model is a temporal MoE where the gate is a Markov chain; Baum–Welch is EM. Directly relevant to regime-dependent returns
- **Bayesian view**: a Dirichlet prior on the gate makes it a Bayesian mixture; responsibilities are the mean-field posterior over a discrete latent. Same family as LDA, VAEs with discrete latents, and Dirichlet-process mixtures (which infer $K$)

## One-liners

- Why not one big model? Heterogeneous data makes a global fit a compromise; MoE lets capacity track local structure
- Main difficulty? Joint estimation of routing and experts is circular; EM breaks it with soft assignments but only finds local optima; collapse is the dominant practical failure
- Relation to GBDT? Implicit hard-partition MoE with greedy structure learning: avoids collapse, pays with restricted geometry

## Reading

- Jordan & Jacobs (1994), *Hierarchical Mixtures of Experts and the EM Algorithm*, Neural Computation. The original; sections 2–4 for the EM derivation
- Bishop, *PRML* §9.2 (EM) and §14.3 (mixtures of experts)
- Grinsztajn et al. (2022), [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)
- Hamilton (1989), *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle*, Econometrica

For sparse MoE in LLMs (routing, load balancing, Mixtral), see [Modern LLM architecture](https://github.com/sushantpadha/llm-notes).
