# PINNs

General idea here is to use physics-informed architecture, loss function design, training technique etc. to train a model, usually a neural network, but can be anything really.

#### Motivation

- Inverse design problems are a big application: Use existing phenomenon to inverse-design a “simulator” which can be used for fast, repeatable inference to study said phenomenon
- Involves PDE/ODE constrained systems where manipulating the PDE or naively computing loss based on it is too expensive
- Also involves adding more inductive bias into model arch so that training becomes easier
- Also involves thinking about learning general behaviour instead of naively predicting output on a grid — that wont scale to finer/coarser/larger/smaller grids
- A collection of inverse design problems worth skimming for motivation: https://github.com/invrs-io/gym

#### Getting started

- Decent set of tutorials to get into PINNs: https://github.com/nguyenkhoa0209/pinns_tutorial
- Original PINN paper: https://arxiv.org/pdf/1711.10561
- A fun playlist: covers fundamentals; maybe skim for a video you find interesting to dive deeper:
https://youtube.com/playlist?list=PLMrJAkhIeNNQ0BaKuBKY43k4xMo6NSbBa&si=GlYLoTYLo62W0d_F

#### Now What?

- A suitable direction after this would be choosing a problem statement/field and finding recent papers.
- TODO: Paste some fun new areas where this is being used / industries that are using this (for eg NVIDIA is working on it?)
- I half-worked on a metalens inverse design problem.
    - Paper: https://arxiv.org/abs/2212.10703
    - Repo: https://github.com/sushantpadha/metalens_invdes

#### Misc

- Some non-obvious things I ended up getting exposed to:
    - Yee Grid and discretizing operators (representing differential operators in a discrete setting but keeping error low)
    - Dealing with sparse operators on constrained VRAM - scipy.sparse and tools
    - UNet architecture (I hadn’t done ML then)
    - Different ways of incorporating boundary losses
    - The idea of neural operators (didn’t explore it in-depth)
