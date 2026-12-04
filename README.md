# Machine-Intelligence

Notes on machine learning, written math-first: what a model assumes, why it works and how it is fit.

The notes began as a write-up of IIT Bombay's core AI/ML theory and lab courses, and grew from there through Gregory Gundersen's blog and the standard textbooks. They cover classic ML, probabilistic ML, probability, optimization and deep learning.

The original notes were written jointly, with equal credit, by **Bhavya Tiwari** ([@hellomath010118](https://github.com/hellomath010118)) and **Sushant Padha**.

## Contents

| Folder | Topics |
|---|---|
| [`notes/classic-ml/`](notes/classic-ml) | Logistic regression, generative classifiers (Naive Bayes, GDA), classification vs prediction, kernels and scoring rules, mixture of experts |
| [`notes/probabilistic-ml/`](notes/probabilistic-ml) | Why probabilistic ML, Gaussian mixture models |
| [`notes/probability/`](notes/probability) | Poisson processes and related distributions, independence and causal inference |
| [`notes/optimization/`](notes/optimization) | Optimization for ML |
| [`notes/deep-learning/`](notes/deep-learning) | Why deep learning, physics-informed neural networks |

New notes are written in Markdown. The original LaTeX chapters stay at the top level, with Markdown copies in `notes/`. `Introduction_to_AI_ML.tex` builds them into one PDF (it uses `minted`, so run `pdflatex -shell-escape`).

## References

**Books**
- Goodfellow, Bengio & Courville, *Deep Learning*
- Bishop, *Pattern Recognition and Machine Learning*
- Murphy, *Probabilistic Machine Learning: An Introduction* and *Advanced Topics*
- Deisenroth, Faisal & Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/)
- Shalev-Shwartz & Ben-David, *Understanding Machine Learning*
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*
- Zhang et al., [*Dive into Deep Learning*](https://d2l.ai/)

**Courses**
- IIT Bombay core AI/ML courses (theory and lab)

**Blogs**
- [Gregory Gundersen](https://gregorygundersen.com/blog/)
- [Francis Bach](https://francisbach.com/), [inFERENCe](https://www.inference.vc/) (Ferenc Huszár), [Michael Betancourt](https://betanalpha.github.io/writing/), [arg min](https://www.argmin.net/) (Ben Recht), [Math ∩ Programming](https://www.jeremykun.com/) (Jeremy Kun)
