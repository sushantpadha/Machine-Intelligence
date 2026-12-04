# Why Deep Learning?

Some reasons for deep learning to give context.

## Smoothness Prior

Many simpler conventional ML models have this inherent prior. It forces the model to give a similar prediction to all close neighbors.

> **Point to ponder.** A prior is any form of inductive bias built into the model; may not refer to the Bayesian prior concept.

For eg: A decision tree with $n$ leaves requires $O(n)$ data points to train.

## Manifold Hypothesis

We often deal with data which lies in a very high dimensional space (eg: space of all 128 by 128 images), but the relevant instances (images of people’s expressions) lie in a much smaller (dimensionally) manifold in that space. This prompts us to consider *learning these manifolds*.

A conventional ML model would require smart feature engineering in order to utilize the embedded structure of the manifold for training. However, a DL model (as a result of its higher capacity) can adapt easily to more complicated / highly non-linear manifold structures in higher dimensions.
