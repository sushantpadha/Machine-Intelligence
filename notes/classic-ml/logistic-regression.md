# Logistic Regression

In the last chapter, we studied a regression problem – the objective was to estimate a real-valued, a.k.a. continuous, target variable $y$ from some features that we constructed using “raw data” $\boldsymbol{X}$. Note that this process has two logically distinct phases: *feature construction* and *least squares fitting*.

> **Point to ponder.** How do we train a machine to output values in a discrete set $\{0, 1, \dots, K\}$?

Classification problems are fundamentally different from regression problems because they require making “harder” decisions. The method of changing weights slightly is fairly intuitive when your predictions are a continuous function of the weights. But if your output suddenly changes if you change the weights then it is not so obvious what is the “belief switching” criterion.

We subconsciously deal with classification problems – is it worth eating here, do you take a nap right now, should you buy product A or B, and so on. There are several different approaches to classification, but they have one thing in common – *make the problem continuous again*.

## Introduction

### Decision Boundary

Let us postpone on how we will predict, and first focus on what we will predict. Consider any classifier for a given classification problem. We can plot the outputs of the classifier over all possible the input features. In general if we colour $\mathbb{R}^n$ by $k$ colours then we expect to see a random mess. However, practically speaking we would want classifiers that semantically make sense. This means that predicted class on changing the input features should not change too wildly.

**Definition** (Decision Boundary). The region where a classifier is indifferent between two or more classes is called its *decision boundary* or *decision surface*.

**Definition** (Linear Classifier). A classifier whose decision boundaries are hyperplanes is called a *linear classifier*. Data sets whose classes can be separated exactly by linear decision surfaces are said to be *linearly separable*.

### What is wrong with Linear Regression?

The fundamental problem with using linear regression for classification is that you are embedding classes onto the real number line. This causes artificial correlations between prediction of the model that have no basis. Classification in such a way might make sense if the corresponding classes signify different degrees of severity, but it is still not clear what thresholds, i.e., decision boundaries should be used.

Moreover, there are $k!$ possible ordering of $k$ target classes all of which are fundamentally the same classification problem but the resulting linear models will be different. In general, it is not necessary that we assign only real numbers to the classes.

## Main Setup

**Definition** (Hypothesis Class). Given an input space $\mathcal{X}$ and an output space $\mathcal{Y}$, a *hypothesis class* is any set of functions $f : \mathcal{X} \to \mathcal{Y}$. It represents the “search space” for finding the optimal fit of the underlying pattern in the data.

**Theorem** (No-Free-Lunch Theorem). There is no hypothesis class that consistently outperforms every other hypothesis class in every optimization problem.

This theorem gives some grounding to the fact that we try to use different hypothesis classes for different machine learning problems.
