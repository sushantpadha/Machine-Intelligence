# Generative Classifiers

## Introduction

We try to take a “case by case” approach and try to model the features of each class separately[^1]. Generally we can make simplifying assumptions about the form of the features $\boldsymbol{x}$ given the class $y$, e.g., $p(\boldsymbol{x}\,|\,y)$ is Multivariate Gaussian, but that may mismatch with the underlying data distribution. We may use more powerful estimators like Kernel density but then they make inference expensive. In the case of speech recognition, word distribution is already available so, these methods become very powerful; in practice, Hidden Markov Models (HMMs) are used.

## Lecture 1

### Naïve Bayes Classifier

It is a computationally cheap model based on Bayes rule (like all Generative methods). We assume that each attribute $x_j$ is **conditionally independent** of each other given the class label. Note that this does *not* imply that $p(\boldsymbol{x}) = \prod_i p(\boldsymbol{x}_i)$.

$$
p(\boldsymbol{x} = (x_1, \dots, x_d) \mid y) = \prod_{i = 1}^d p(\boldsymbol{x}_i = x_i \mid y).
$$

It is more reasonable to assume $x_1 \perp\!\!\!\perp x_2 \mid y$ than $x_1 \perp\!\!\!\perp x_2$ unconditionally. We use the maximum likelihood principle to estimate the parameters, which are the probabilities of occurrence of the respective classes as well as $p(\boldsymbol{x}\,|\,y)$. Notice that the method can handle both categorical and numerical data but then the probabilities have to be calculated correspondingly.

#### Zeroth problem

Having zero probabilities are a problem in the Naïve Bayes, which are more likely due to randomness in the data (recall that MLE estimates are prone to overfitting) rather than a feature of the underlying distribution. In practice, smooth estimates are used like *Lidstone* and *Laplace* smoothing.

#### Spam vs Ham

First make a vocabulary $\mathcal{V}$ of words, and say $|\mathcal{V}| = d$. Then the features are $(x_1, \dots, x_d)$ where $x_i$ indicates if $\mathcal{V}[i]$ is present in the message. We took $x_i$ to be binary rather than integral (and denoting the frequencies) because any probability distribution of a boolean variable is Bernoulli, so it is simpler for the model.

### Gaussian Discriminative Analysis

In GDA models, we assume that $p(\boldsymbol{x}\,|\,y) \sim \mathcal{N}(x_j; \mu_y, \Sigma_y)$ where $x, \mu_y \in \mathbb{R}^d$ and $\Sigma_y \in \mathbb{R}^{d\times d}$. There are two kinds of approaches:

1.  Each class has own covariance parameters $\to$ Quadratic Discriminant Analysis.

2.  Force classes to share covariance matrix $\to$ Linear Discriminant Analysis.

The decision boundaries are *linear* in LDA but not in QDA.

#### Case of two classes

Assume $k=2$ classes exist. Let us start by analyzing the decision boundary, i.e., characterize all $\boldsymbol{x}$ satisfying $p(y = 1 \mid \boldsymbol{x}) = p(y = 2 \mid \boldsymbol{x})$. On taking logarithms and simplifying using MVG PDF, we get

$$
\boldsymbol{x}^\top (\Sigma_1^{-1} - \Sigma_2^{-1}) \boldsymbol{x} -
2\boldsymbol{x}^\top(\Sigma_1^{-1}\mu_1 - \Sigma_2^{-1}\mu_2) = \text{const}.
$$

Therefore, the decision surface is quadratic. We recover LDA in the case $\Sigma_1 = \Sigma_2$.

#### Continuous Naïve Bayes

Assume $p(\boldsymbol{x}_j\mid y) \sim \mathcal{N}(x_j; \mu_{jy}, \sigma_{jy}^2)$ where $x_j\in \mathbb{R}$. The decision surface is quadratic. Note that we have assumed that the columns are independent of each other so the contours will be axis-aligned ellipsoids, rather than being in general position.

## Lecture 2

Next we are going to talk about model fitting. As usual, suppose that the training data is $D := (x_i, y_i)_{i = 1}^N$ and we will train using Maximum Likelihood Estimation, i.e., find parameters $p(y)$ and $p(\boldsymbol{x} \mid y)$ so as to maximize the likelihood of the of obtaining the given data.

Let $\Theta$ denote *all* parameters required to estimate $p(y)$ and $p(\boldsymbol{x}\mid y)$. We write them as $p(y\mid \Theta)$ and $p(\boldsymbol{x} \mid y, \Theta)$. Now comes the first difference from conditional classifiers: we model the **joint distribution** of $(\boldsymbol{x}, y)$ instead of the joint *conditional* probability $p(y\mid \boldsymbol{x})$ like we did in logistic regression:

$$
\max_\Theta \log p(D\mid \Theta) = \max_\Theta \sum_{i = 1}^N \log p(x^i, y_i\mid \Theta).
$$

We may rewrite this expression as[^2],

$$
\begin{aligned}
\log p(D\mid \Theta) &= \log p(y_i\mid \Theta)p(x^i \mid y_i, \Theta) \\
&= \sum_{i =1}^N \log p(y_i\mid \Theta) + \sum_{c = 1}^K \log p(x^i\mid y_i = c, \Theta_c).
\end{aligned}
$$

We have $K+1$ probability distribution estimation tasks.

1.  Estimate $p(y\mid \Theta)$ using $D$

2.  Estimate for each class $c$, the probability $p(\boldsymbol{x}\mid y = c, \Theta_c)$

A natural prior is the *Multinomial distribution* a.k.a. the Categorical distribution[^3]. This means that we have to train $\pi_1, \dots, \pi_K$ which are the probabilities of seeing a particular class.

$$
\begin{aligned}
\max_{\pi_1, \dots, \pi_K} \sum_i \log p(y_i\mid \pi_1, \dots, \pi_K)
&= \max_{\pi_1, \dots, \pi_K} \sum_i \log \prod_{c = 1}^K {\pi_c}^{\delta_{y_ic}}. \\
&=  \max_{\pi_1, \dots, \pi_K} \log \prod_{c = 1}^{K} \pi_c^{N_c} \\
&\iff  \max_{\substack{\pi_1, \dots, \pi_K}} \sum_{c=1}^K N_c\log\pi_c + \lambda\Big(\sum_c \pi_c - 1\Big)
\end{aligned}
$$

where $N_c$ is the number of examples of class $c$ in the data $D$. Note that $\sum_{c = 1}^K \pi_c = 1$. Taking gradient w.r.t $\pi_c$, we get $\pi_c = -N_c/\lambda$. Hence,

$$
\boxed{\pi_c^{\text{MLE}} = \frac{N_c}{N}}.
$$

### Training class specific distributions

1.  $p(\boldsymbol{x} \mid y, \Theta_y) \sim \mathcal{N}(x; \mu_y, \Sigma_y)$. Estimate $\mu_c$ and $\Sigma_y$ using MLE:

    $$
    \max_{\mu_c, \Sigma_c} \sum_{y_i = c} \log\mathcal{N}(x_i; \mu_c, \Sigma_c).
    $$

    We get (notice that $x^i$ and $\boldsymbol{\mu_c}$ are both $d$-dimensional column vectors),

    $$
    \boxed{\mu_c^{\text{MLE}} = \frac{1}{N_c}\sum_{y_i = c}x_i}
    \text{   and   }
    \boxed{\Sigma_c^{\text{MLE}} = \frac{1}{N_c} \sum_{y_i = c}(x^i - \boldsymbol{\mu_c})(x^i - \boldsymbol{\mu_c})^\top}
    $$

2.  Consider

    $$
    \max_{\Theta_c} \sum_{y_i = c}\sum_{j = 1}^N \log p(x^i_{j} \mid y_i, \Theta_{cj})
    $$

    where $\Theta_{cj}$ is a parameter of dimension $j$ in class $c$. Suppose $p(x_j\mid y, \Theta_{yj})$ follows a Gaussian distribution:

    $$
    \Theta_{yj} \equiv \{\mu_{yj}, \Sigma_{yj}\}
    $$

    $$
    p(x_j \mid y, \mu_{yj}, \Sigma_{yj}) = \mathcal{N}(x_j; \mu_{yj}, \Sigma_{yj})
    $$

    $$
    \boxed{\mu_{yj}^{\text{MLE}} = \frac{1}{N_y} \sum_{y_i = y}x^i_j}\text{   and   }
    \boxed{\sigma_{yj}^{\text{MLE}} = \sqrt{\frac{1}{N_y}\sum_{y_i = y} (x^i_j - \mu^i_j)^2}}
    $$

3.  $p(x_j \mid y, \Theta_{yj}) \sim \operatorname{Cat}(\Theta_{yj1}, \dots, \Theta_{yjm_{j}})$ where $m_j$ is the domain of columns $j$ in data $x_j \in \{1, 2, \dots, m_j\}$.

    $$
    p(x_j = v \mid y) = \boxed{\Theta_{yjv}^{\text{MLE}} = \frac{N_{yjv}}{N_y}}
    $$

### Bayesian Estimation

#### Limitations of MLE

We are unable to add human knowledge in the model.

[^1]: Yes! This is the **inverse problem**.

[^2]: Using Einstein convention, the sum is taken over $1\le i\le N$.

[^3]: There is a subtle difference because multinomial involves frequencies, similar to the difference between Bernoulli and Binomial distribution. We consider only one trial here.
