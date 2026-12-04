# Intro - Classification vs Prediction

This section is inspired by a very important question. As I am writing, this is just a jotting down of some general ideas in a naive and unfiltered fashion; hence the word "Intro". Proceed carefully.

> **Point to ponder.** Prediction is the stage where principled statistics may be used, which is **distinct** from the classification stage, where a different set of skills are applied (decision theory etc.).

### Setup

Binomial classification. A model $\mathcal{M}$ learns the data distribution and outputs a prediction $p\in [0,1]$ for every data instance during inference which we compare to the true class $y\in \{0,1\}$. The model **does not do classification**, only outputs a prediction(vector).

#### Basic Metrics

Think of the confusion matrix, with the TP, FP, FN, TN classes defined as usual. Also define $N$ as number of total samples and its decomposition $N_P + N_N = N$ and $\beta=N_P/N$

$$
\begin{aligned}
\text{Accuracy} &= \frac{TP + TN}{N} \\
\text{Recall} &= TP/P \\
\text{Precision} &= TP/(TP+FP)
\end{aligned}
$$

are measures of:

1.  Overall misclassification error, treating each misclassification *equally*

2.  How well the model can *recall* the positive class

3.  How often the model recalls the positive class correctly

It is important to see that there is nothing discriminatory about the latter two definitions; they may be defined similarly for the negative class as well. However, importantly, the metric values between the +ve and -ve cases may not be comparable in cases of severe imbalance.

### Scoring Rules

The [wiki article](https://en.wikipedia.org/wiki/Scoring_rule#Definitions) helps a little. An [SO answer](https://stats.stackexchange.com/questions/312780/why-is-accuracy-not-the-best-measure-for-assessing-classification-models) on why accuracy isn’t a good metric based on the notion of *proper scoring rules*.

The essence is to use a function that takes a prediction $p$ (or $\mathbf p$) and true outcome $y$ to a loss, where the loss is minimized when the predictions match closely with the true outcome *in expectation*.

#### Proper Scoring Rules

A scoring rule is proper **iff** it achieves the minimum when the prediction equals true outcome *in expectation*. The expectation is meant to be over the population; we use the testing/validation set or cross-validation like loop to gain an unbiased estimate for this.
Formally, $S$ is proper scoring rule iff for any distribution $p$

$$
\mathbb{E}_{y\sim p}[S(p,y)] \le \mathbb{E}_{y\sim p}[S(q,y)] \quad\forall q
$$

Important proper scoring rules (see from wiki):

1.  **Brier’s Rule**: MSE when $\mathbf{p, q}$ are treated as vectors.

2.  **Cross Entropy Loss**: ...

### Bayes Strikes Back

Scoring rules apply to predicted distributions. For evaluating, *decision rules* (i.e. functions that map predictions to hard labels) we need a Bayesian viewpoint. Define the expected loss for any action $a \in \mathcal A$ to be:

$$
\rho(a|y) = \mathbb{E}_{y\sim p}[l(a,y)]
$$

where $y$ represents the true label. Note that in practice we may not have full state information, and we assume we observe datum $\mathbf x$ and assume the true state $y$ to be distributed as $p(y|\mathbf x)$. Then

$$
\rho(a|\mathbf x) = \mathbb{E}_{p(h|\mathbf x)}[l(a,h)]
$$

#### Bayes Decision Rule

Simply the action that minimized expected loss.

$$
\pi^*(\mathbf x) = \arg\max_a \mathbb{E}_{h|\mathbf x}[l(a,h)]
$$

#### Application: When to reject?

Assume scoring rule/loss where any misprediction lose is $\lambda_e$ \> $\lambda_r$ = choosing rejection option; correct prediction incurs zero loss. Above analysis gives the **decision boundary** as $\lambda^*=1-\lambda_r/\lambda_e$, where the rule becomes to pick the *most probable class* when $p >\lambda^*$ and reject otherwise.

(ROC is based on a specific decision rule...)

### Enter ROC

Commonly used ROC is the TPR vs NPR curve when the underlying decision rule is *threshold based* and the threshold is varied over $[0,1]$.

#### Why ROC can be misleading

1.  It is implicitly based on the *threshold based decision rule*, which has its limitations for evaluating a prediction model. For one, it does not differentiate between a $(0.49,0.51)$ or a $(0.3,0.7)$ prediction vector for $\tau=0.5$ threshold. It only gives a global measure of separability; not evaluation at a specific $\tau$.

2.   The scales of TPR and FPR aren’t comparable in highly imbalanced situations. If $N_N >> N_P$, even a relatively (to TPR) smaller FPR can be achieved by a poor classifier.

This motivates the use of the precision-recall ROC curve in severe class imbalance cases to deal with point 2.
