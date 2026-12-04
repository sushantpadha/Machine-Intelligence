# Independence and causal inference

---

## 1. Dependence

$X$ and $Y$ are **independent** iff $P(X,Y) = P(X)P(Y)$ — knowing one tells you nothing about the other. Dependence arises from exactly three structures: $X \to Y$, $Y \to X$, or $X \leftarrow Z \rightarrow Y$. Every observed correlation traces back to one of these.

Correlation measures only *linear* dependence. **Mutual information** $I(X;Y) = \mathbb{E}[\log \frac{p(X,Y)}{p(X)p(Y)}]$ captures all of it. $\rho = 0$ does not mean independent.

---

## 2. The Information-Theoretic View

$$H(X) = -\mathbb{E}[\log p(X)] \qquad H(X \mid Y) = -\mathbb{E}[\log p(X \mid Y)] \qquad I(X;Y) = H(X) - H(X \mid Y)$$

$H(X)$ is uncertainty before observing anything. $H(X \mid Y)$ is residual uncertainty after. MI is the reduction — how much $Y$ tells you about $X$. The symmetry $I(X;Y) = I(Y;X)$ is exact and non-obvious: "X informs Y" and "Y informs X" are the same quantity, which is precisely why MI alone cannot reveal causal direction.

**Chain rule:** $I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z)$. Conditional MI $I(X;Y \mid Z) = 0$ is exactly $X \perp\!\!\!\perp Y \mid Z$.

**KL divergence** is the parent object: $D_{KL}(P \| Q) = \mathbb{E}_P[\log \frac{p}{q}] \geq 0$, and

$$I(X;Y) = D_{KL}(P_{XY} \| P_X \otimes P_Y)$$

MI is the KL distance between the joint and the product of marginals. Independence = zero distance.

**Stats-relevant consequences:**

- **Sufficiency:** $T(X)$ is sufficient for $\theta$ iff $I(\theta; X) = I(\theta; T(X))$ — the statistic captures all parameter information. Fisher-Neyman factorization is the parametric restatement.
- **MLE:** log-likelihood is negative cross-entropy $-H(P_\text{data} \| P_\text{model})$. Every MLE problem is implicitly minimizing KL divergence from truth to model.
- **Dependence testing:** MI estimation from samples requires density estimation and is variance-heavy. Kernel methods (HSIC, distance correlation) are distribution-free analogs that are zero iff independent — preferred in practice.
- **Information bottleneck:** learning a representation $Z$ of $X$ that predicts $Y$ solves $\min I(X;Z) - \beta I(Z;Y)$ — formalizes "relevant compression." Directly relevant to feature selection and representation learning.

The key point: **dependence is information flow; MI makes this precise in a distribution-free, direction-agnostic way.** Direction-agnosticism is a feature for measuring association and a bug for causal inference — which is why causality requires structural assumptions on top.

---

## 3. Conditional Independence and the Three Motifs

$X \perp\!\!\!\perp Y \mid Z$: once you know $Z$, $X$ adds nothing about $Y$.

**Chain** $X \to Z \to Y$: marginally dependent, independent given $Z$. Conditioning blocks the path.

**Fork** $X \leftarrow Z \rightarrow Y$: conditioning on the common cause removes the spurious $X$–$Y$ association. Basis of covariate adjustment.

**Collider** $X \to Z \leftarrow Y$: marginally *independent*, but **conditioning on $Z$ induces dependence** — *explaining away* (Berkson's paradox).

The collider is the dangerous one. Naive intuition says conditioning removes dependence — it can create it. In ML: filter your training set on an outcome jointly caused by two features, and those features become spuriously correlated in the filtered data. Selection bias is collider bias.

**Residualizing** is the continuous analog of conditioning. To test $X \perp\!\!\!\perp Y \mid Z$: regress both on $Z$, test independence of residuals. Under joint Gaussianity this reduces to partial correlation — which is why Gaussian graphical models are tractable: conditional independence ↔ zero entry in the precision matrix $\Sigma^{-1}$.

---

## 4. Graphical Models and the Identifiability Ceiling

A Bayesian network factorizes as $\prod_i P(X_i \mid \text{Pa}(X_i))$. The graph's **d-separation** rules determine exactly which conditional independences hold. A path is blocked if it passes through a conditioned non-collider, or an unconditioned collider with no conditioned descendants — the latter being the subtle case (conditioning on a proxy for a collider opens the path).

Multiple DAGs can encode identical conditional independences — a **Markov equivalence class**, represented as a CPDAG. From observational data, you can recover at best: the skeleton and v-structures ($X \to Z \leftarrow Y$, no $X$–$Y$ edge). Remaining edge orientations are unidentifiable without further assumptions.

This is the hard ceiling for observational causal discovery. The **PC algorithm** (constraint-based) exploits this: iteratively remove edges where CI tests pass, orient v-structures, apply Meek rules. Correct under faithfulness + Causal Markov, fragile under finite-sample CI test errors.

---

## 5. Causal Identification and Direction

**Back-door adjustment:** if $Z$ blocks all confounding paths from $X$ to $Y$ and contains no descendants of $X$:

$$P(Y \mid do(X=x)) = \sum_z P(Y \mid X=x, Z=z)\, P(Z=z)$$

Causal effect is recoverable by stratification. The do-calculus generalizes this when no clean blocking set exists.

**When can you identify causal direction?**

In the linear Gaussian case with no hidden confounders: **you cannot**. $Y = \beta X + \varepsilon$ and the reverse model produce identical joint distributions. Asymmetry becomes identifiable only under stronger assumptions:

**LiNGAM** (Linear Non-Gaussian Acyclic Model): if noise is non-Gaussian, the noise in the reverse model is not independent of its input. Full DAG identifiable, not just equivalence class. Breaks down near-Gaussian.

**Additive Noise Models:** $Y = f(X) + \varepsilon$, $\varepsilon \perp\!\!\!\perp X$. If this holds in one direction it generically fails in reverse. Test: fit $f$ nonparametrically, run HSIC on residuals vs. $X$. Identifies direction even with Gaussian noise if $f$ is nonlinear.

**Independence of Mechanisms** (Schölkopf et al.): in the causal direction, $P(X)$ and $P(Y \mid X)$ are modularly independent — knowing the marginal tells you nothing about the mechanism. In the anti-causal direction they're coupled. This is the unifying intuition behind LiNGAM, ANMs, and IGCI. It also explains **why causal models generalize across domains**: mechanisms are stable even when marginals shift.

**Time:** the most reliable asymmetry cue in practice. Granger causality — past $X$ predicts future $Y$ beyond $Y$'s own past — is a statistical proxy, still confounded by common drivers, but useful in time series.

---

## 6. Pitfalls

**Confounding** ($Z$ unobserved, $X \leftarrow Z \rightarrow Y$): correlation is real but non-causal. Default assumption should be that it exists.

**Collider / selection bias:** conditioning on a collider creates spurious dependence. Non-random sampling is often implicit collider conditioning.

**Faithfulness violations:** effects cancel across paths; variables appear independent when they aren't. Rare in nature, possible in engineered feedback systems.

**Near-determinism:** $Y \approx f(X)$ tightly → residuals are noise-floor → ANM tests have no power.

**Finite samples:** CI tests compound. With $p$ variables, $O(p^2)$ to $O(p^k)$ tests; PC algorithm output is unstable under perturbation of the CI oracle.

**Pairwise ≠ joint independence:** $X_1 \perp\!\!\!\perp X_2$, $X_1 \perp\!\!\!\perp X_3$, $X_2 \perp\!\!\!\perp X_3$ does not imply joint independence. Classic: $X_3 = X_1 \oplus X_2$.

---

## 7. Where This Appears in ML

- **Feature selection:** marginal correlation with target is insufficient — conditional relevance given other features is a CI question. Filters miss redundancy; wrappers are expensive; embedded methods (LASSO, trees) implicitly do conditional selection.
- **Spurious correlations / shortcut learning:** models exploit fork structures ($X \leftarrow Z \rightarrow Y$) that break at test-time distribution shift. The fix is causal — either intervene or identify invariant mechanisms.
- **Domain adaptation:** $P(Y \mid X)$ shifts but $P(X \mid \text{cause})$ may not. Independence of Mechanisms predicts which relationships generalize and which don't.
- **Fairness:** conditioning on a proxy variable (collider) can introduce bias rather than remove it. Standard debiasing pipelines often do exactly this.

---

## Further Reading

**Foundations:** Blitzstein & Hwang Ch. 8–9 for conditioning intuition. Cover & Thomas *Elements of Information Theory* Ch. 2–3 for MI and KL — just those chapters, not the whole book.

**Graphical models + causal discovery:** Peters, Janzing & Schölkopf — **Elements of Causal Inference** (MIT Press, free PDF). Directly covers ANMs, LiNGAM, Independence of Mechanisms. The right entry point for your level.

**Pearl's framework:** *The Book of Why* for intuition, then Pearl *Causality* Ch. 1–3 for do-calculus rigor if needed.

**ML-facing survey:** Schölkopf et al. (2021), *Toward Causal Representation Learning* — connects all of this to modern deep learning and distribution shift.
