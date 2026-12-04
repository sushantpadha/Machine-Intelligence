# Kernels and scoring rules

- kernel: K(x,.) can be thought of as a function and defining a hilbert space (RKHS) of span{K(x,.) | x \in X} — its a space of functions
- any inner product in this space H satisfies <f, K(x,.)> = f(x)
- ie. treat K(x,.), K(y,.) as functions and treat K(x,y) as the evaluation cum inner product
- **mercer:** K is kernel iff PSD
    - sum, product, positive scaling etc preserve this
- **Representer Theorem:**
solution to any problem of the form:
$min_{f \in H_K} \frac{1}{n}\sum L(y_i, f(x_i)) + \lambda||f||_H$
- has the form $f^*(x) = \sum\alpha_i K(x,x_i)$
- NOTE: we produce OPTIMAL FUNCTIONS
    - this can be interpreted as a mapping from X to R
    - for SVM it gives the “margin” to be fed into `sign` after adding `b`(threshold)
- Training with kernels = linear fit in a higher dim feature space

- **kernel trick**
    - replace xi’xj with K(xi,xj)
    - replace XX^T with \Phi\Phi^T with K

### problems

1. Curse of dimensionality: euclidean distances concentrates in higher dims so ||x-x’|| → c(#dims) for some c… therefore tuning \sigma for RBF becomes insanely hard
> dont use RBF for d≥100
2. O(n^3) compute O(n^2) space
3. Only suitable for medium size data with some structure but making custom features isnt worth it

### scoring stuff and bayes optimal decision

- score = any real value from a model eg f(x) or margin from SVM, raw logit from logreg etc.
- pred = value in [0,1] signifiying P_model(y=1|x)… eg: sigmoid(logit) for logreg
    - **NO PROB INTERPRETATION FOR SVM**
- scoring rule = function L(q,y) measuring quality of probability prediction q against outcome y
- pointwise risk = EV of scoring rule over TRUE distribution of y|x that is, p(x) —> FUNCTION OF X
- population risk = E_x[pointwise risk] = $E_{x,y}[L(q(x),y)]$
    - **as with generalization error, this is metric of function (rule for q)’s accuracy**
- true process itself may be stochastic:
$p(x):=P(y=1∣x)∈[0,1]$
- **GOAL FOR PROBABILISTIC ESTIMATION MODELS:**
    - **P_model(y=1|x) = q(x) = p(x) for all x pointwise**
    - this is stronger than “always predict correctly” the latter can be achieved by a naive p=1/0 model that overfits strongly
- **proper scoring rule**:
predicting the true probability minimizes expected score:
    
    R(q;x) ≥ R(p(x);x)
    
    for all q, equality iff q=p(x)
    
    - examples:
        - log-loss / cross-entropy → proper
        - Brier score (q−y)^2 → proper

- **Bayes-optimal prediction under a loss**:
    
    $f^∗(x)=\arg⁡\min⁡_a E_{y∼P(y∣x)}[L(a,y)]$
    
    meaning: the best possible prediction at x if you knew the **true distribution**.
    
    - under log-loss: f∗(x)=p(x)
    - under 0-1 loss: f∗(x)=sign(p(x)−1/2)
    - under hinge: f∗(x)=sign(p(x)−1/2) (up to margin scaling)
    - in other words, its the decision rule that gets your population risk as close as possible to $E_{x}[\min(p(x),1-p(x))]$
    

<aside>
💡

**“SVMs train Decisions NOT Beliefs”**

Hinge loss does not give calibrated probabilities because it is not a proper scoring rule: it does not optimize probability estimation at all, only margin/classification. 

Its Bayes-optimal prediction depends only on whether P(y=1|x) > 1/2, not on the exact value of P(y=1|x), so probability information is discarded.

</aside>
