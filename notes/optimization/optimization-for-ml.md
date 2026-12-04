# Optimization for ML

- PSD ⇒ convex
- PD ⇒ local min ⇒ PSD
- L = lambdamax, mu=lambdamin of (1/n)XTX… these are are squares of sing values of X
- eta<2/L is necessary for convergence
- eta=1/L is usually optimal
- k = L/mu → high means ~singular
- GD rate ~ (k-1/k+1)^t

- why is OLS the BLUE → one way to look at it is Fischer Info matrix of w
- (given Y=Xw+e) is X^T X/sigma^2, and remember Var(wOLS) = 1/that exactly… so its efficient!

### lin reg

- small/moderate (d), full rank, well-conditioned → **direct solve**
    - normal equations (O(Nd^2+d^3))
- huge (N), full-batch expensive → **GD / SGD**
    - SGD if streaming / minibatch
- ill-conditioned:
    - first try **ridge:** improves conditioning
    - then:
        - momentum
        - preconditioned GD
        - CG
        - quasi-Newton
- high (d), SPD Hessian, feasible matvecs → **Conjugate Gradient (best practical default)** ⭐
    - avoids explicit inverse
    - exact in ≤ (d) steps (exact arithmetic)
    - practically thats misleading coz each step is O(nd).. some k iterations suffice usually
- preconditioned CG:
    - solve: M^-1 Ax = M^-1 b
    - M=diag(A) (cheap)
    - M=approx cholesky LL^T (strong)
- sparse features + coordinate-separable regularizer term (esp L1) → **coordinate descent**
    - high d, uncorrelated features → this can be very useful

---

**GD family**

- momentum:
    - accelerates via temporal averaging
    - relies on smoothness + favorable spectrum
    - helps ill-conditioning somewhat
    - not a true preconditioner
- Adam:
    - momentum + diagonal adaptive preconditioning
    - good for sparse/noisy gradients
    - cannot fix correlated/rotated curvature
- CG:
    - best for quadratic SPD objectives
    - exploits conjugacy (curvature-aware)
    - stronger than momentum/Adam on LR

**direct solve < CG < preconditioned CG** (in sophistication): SGD only when data size forces you

### notes on neural notes

why hard?

- P(saddles) >> P(minima) in ultra high dim space
- highly nonconvex
- many flat directions → hard to optimize
- generally, flatter minima are better (in terms of gen. error)

Hence GD is default

- stochasticity actually improves because it acts as a way to reduce variance in step
- adam is nice

### GD guarantees

for GD (pure, deterministic, not realistic)

1. smoothness (Hessian < LI ie gradient is L-lipshitz smooth) guarantees local convergence on eta<2/L
2. convexity: puts weak lower bound and gives better convergence guarantees - f(xt)-f* = O(1/t)
3. strong convexity (mu): puts lower bound on curvature - improves convergence guarantee to linear f(xt)-f* = O((1-mu/L)^t) or t ~ O(k log(1/eps))
    1. ridge adds strong convexity!!!

for SGD: let bias(g_hat) = 0 and var(g_hat) = s^2

1. under convexity E[f(xt)] - f* ~O(1/sqrt(t)) - worse but each step cheaper
2. O(1/t) under strong convexity
3. for constant eta, SGD converges to ball of size O(n*s^2)
4. AS convergence if satisfies Robbins–Monro:

### diagonalization stuff

- An n × n matrix is diagonalizable if and only if it has n linearly independent eigenvectors.
- Algebraic multiplicity (eigenvalue repetition count) must exactly equal geometric multiplicity (eigenspace dimension) for every eigenvalue.
- Zeros on the diagonal matrix D are completely valid and simply imply that 0 is an eigenvalue.
- Diagonalization fails when eigenvectors lose independence, which makes the transformation matrix P non-invertible.
- General diagonalizability means the individual eigenspaces jointly span the entire ambient space, though they may meet at skewed angles.
- Orthogonal diagonalizability means different eigenspaces are perfectly perpendicular to each other.
- Gram-Schmidt cannot be used between different eigenspaces because forcing perpendicularity destroys the eigenvector property.
- Gram-Schmidt can be used within a multi-dimensional eigenspace to make its internal basis orthonormal without breaking the eigenvector property.
- Matrices with n distinct eigenvalues are automatically diagonalizable.
- Normal matrices ($AA^* = A^*A$), including real symmetric and complex Hermitian matrices, are always orthogonally diagonalizable via a unitary matrix P ($A = UDU^*$).
- Defective matrices cannot be diagonalized because they perform a geometric shear that collapses independent directional axes into each other.
- Schur's Decomposition ($A = UTU^*$) applies to all square matrices, preserving a pristine perpendicular basis (U) but settling for an upper-triangular matrix (T).

### fundamental theorem

- fundamental theorem: row space DIRECTSUM null space = input space
- col space/image DIRECTSUM leftnull space = output space
- OLS (min ||Ax-b||) can be thought of taking projection of b onto image
- either simplify with normal equations: A*(b-Axhat)=0
- or, get orthonormal basis for col space and project onto it

### cholesky

- condn: A must be symm + PD
- A=LL^T, for unique, PD, upper triangular L.
- uses: generating random SPD matrices
- uses: conj descent, solving linear systems - easier to solve

convex opt - portfolio opt
