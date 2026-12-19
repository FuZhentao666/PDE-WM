# At any fixed finite horizon, which initial states defeat greedy control?

The [eventual comparison](WAVE10_GREEDY.md) establishes that the infinite cost of the greedy policy is never larger than the untreated cost for a symmetric strict contraction with no drive. For a single actuator and positive decay factors we can say considerably more about the finite problem.

**Fixed-system result.** Fix the plant, actuator and effort penalty. If the actuator excites at least three distinct decay factors, then **for each integer $H\ge 2$** there are initial states for which exact single-step minimization costs strictly more than applying zero for $H$ steps. There are also states for which it costs less. The state may depend on $H$. In three active dimensions the quadratic form of untreated cost minus greedy cost has exactly two positive directions and one negative direction at every such $H$.

This strengthens the eventual failure statement by covering every intermediate horizon as well. It does not make the loss large. Infinite costs can be ordered even when finite comparisons are indefinite at arbitrarily large horizons. A separate, explicit three-mode example in the [earlier calculation](WAVE10_GREEDY.md) keeps the very same initial state for all $H\ge2$.

## Assumptions and meaning of dimension

Let $0\prec A=A^\top\prec I$, $x_t=Ax_{t-1}+b u_t$, $u_t\in\mathbb R$, and charge $\|x_t\|^2/2+\rho u_t^2$ with fixed $\rho>0$. There is no additive forcing. The rule knows the true projection $b^\top Ax_{t-1}$ and takes its unconstrained one-step optimum. Each counterexample can be scaled down to fit an action box with zero in its interior. The guarantee for an arbitrary initial state in this section assumes unconstrained optimization.

Project $b$ onto each eigenspace of $A$ and keep one coordinate for each nonzero projection. Their span and its orthogonal complement are invariant under $A$ and $bb^\top$. The complement contributes zero to the cost difference. Let $m$ be the dimension of the active span. For $b=0$ the two costs coincide. In the remainder assume $m>0$. We count signs by inertia, so the negative count is the maximum dimension of a subspace on which every nonzero vector loses. Euclidean volumes of initial conditions are not determined by inertia.

## An exact polynomial form

Put $\sigma=2\rho+b^\top b$, $P=I-bb^\top/\sigma$, $Z=A^{1/2}P A^{1/2}=A-vv^\top$ where $v=A^{1/2}b/\sqrt{\sigma}$. Define $y=A^{1/2}x_0$ and $f_H(z)=z+z^3+\cdots+z^{2H-1}$. In these coordinates the greedy transition is $Z$. Completing the square gives stage cost $y^\top Z y/2$ on the first decision, including effort. The corresponding matrix at zero action is $A$. Iteration yields

$$
 2(J_0-J_g)=y^\top[f_H(A)-f_H(Z)]y.
$$

The next reduction is a specialization of the rank-one resolvent pairing studied by [Heinävaara, Lemma 3.3 and Corollary 3.6](https://arxiv.org/pdf/1906.06155#page=5). Here it is useful to keep the coefficient matrix and determine its signs.

Write $d_T(t)=\det(I-tT)$ on the active space. The resolvent identity gives

$$
 y^\top[(I-tA)^{-1}-(I-tZ)^{-1}]y
 = \frac{t[y^\top(I-tA)^{-1}v]^2}{1+t v^\top(I-tA)^{-1}v}
 = \frac{t\,p(t)^2}{d_A(t)d_Z(t)},\qquad
 p(t)=d_A(t)y^\top(I-tA)^{-1}v .
$$

Every polynomial of degree at most $m-1$ occurs, uniquely. In the eigenbasis of $A$ the coefficients $y_i v_i$ multiply $\prod_{j\ne i}(1-a_j t)$, linearly independent by evaluation at $1/a_i$. The $v_i$ are all nonzero. The change from $x_0$ to $y$ is invertible.

Let $N=2H-2$ and let $h_j$ be the coefficient of $t^j$ in

$$
 K(t)=\frac{1}{(1-t^2)d_A(t)d_Z(t)},\qquad h_j=0\ \text{for }j<0.
$$

Summing the odd powers in the resolvent through $2H-1$ shows

$$
 2(J_0-J_g)=[t^N]K(t)p(t)^2,\qquad
 M=(h_{N-i-j})_{i,j=0}^{m-1}.
$$

The inertia of $M$ is exactly the inertia of the cost difference on the active span. Its signs are coordinate-independent. The roots of the denominator are real, nonzero and distinct. Indeed $Z$ is positive definite, and its eigenvalues strictly interlace those of $A$ by the secular equation $1+\sum_i v_i^2/(\lambda-a_i)=0$. All lie below one. The two extra reciprocal factors are $1$ and $-1$.

## Why every leading odd section has a prescribed sign

For odd $r\le\min(m,N+1)$ reverse the first $r$ rows of the leading $r\times r$ section. The resulting matrix is

$$
 T=(h_{k+i-j})_{i,j=0}^{r-1},\qquad k=N-r+1\ge0\ \text{even}.
$$

We prove $\det T>0$. The determinant also has a rectangular Jacobi–Trudi representation. The following argument only needs polynomial roots and minors.

1. **Nonsingularity.** Write $K=1/D$ where $D$ has $n\ge r$ distinct, nonzero real roots and $D(0)=1$. For $k=0$ the matrix is unit lower triangular. For $k>0$ a singular $T$ would supply a nonzero polynomial $q$ of degree below $r$ such that the coefficients of $q/D$ in positions $k$ through $k+r-1$ all vanish. Truncation at degree $k-1$ gives $q-Du=t^{k+r}w$ with $\deg u<k$ and $\deg w\le n-r-1$. Thus the nonzero polynomial $q-t^{k+r}w$ vanishes at all $n$ roots of $D$. Its allowed exponents are
   $0,\ldots,r-1,k+r,\ldots,k+n-1$. There are $n$ of them and successive parities alternate because $k$ is even.
2. **Root count.** Apply Descartes' rule to this polynomial at $t$ and at $-t$. Two adjacent nonzero terms whose positions in the allowed list differ by $l$ contribute exactly one sign change in total if $l$ is odd. For even $l$ the contribution is zero or two. Either way it is at most $l$. Summing gives at most $n-1$ nonzero real roots, a contradiction. This accounts for zero coefficients and works for either sign of the roots.
3. **Sign.** First omit the factor $1+t$. Every remaining factor of $K$ is $1/(1-z t)$ with $z>0$. The finite lower triangular coefficient matrix for that factor has entries $z^{i-j}$ for $i\ge j$ and zero elsewhere. Positive row and column scalings give the lower triangular matrix of ones. Its minors are zero or one, as follows by differencing consecutive selected rows. The product of these matrices, truncated at index $k+r-1$, has only nonnegative minors by Cauchy–Binet. Our $T$ is the minor with rows $k,\ldots,k+r-1$ and columns $0,\ldots,r-1$. Nonsingularity makes its determinant positive. Restore $1/(1+\tau t)$ continuously for $0\le\tau\le1$. At $\tau=0$ it is absent. For positive $\tau$ the new root is negative and distinct. The determinant cannot cross zero.

Row reversal therefore gives sign $(-1)^{r(r-1)/2}$ for the leading Hankel determinant. For $r=1$ this means strict positivity. Increasing odd $r$ by two flips the determinant sign. By restriction of a quadratic form to a subspace of codimension two its negative index can increase by at most two and cannot decrease. It increases by exactly one since the determinant sign changed. Hence every such section has $(r+1)/2$ positive and $(r-1)/2$ negative directions.

## Consequences and limits

* Take $r=3$ when $H\ge2$ and $m\ge3$. This proves the fixed-system result. At $H=1$ there is one positive direction and the rest are neutral.
* Set $s=\min(m,2H-1)$. For odd $s$ the active inertia is $((s+1)/2,(s-1)/2,m-s)$ since the remaining rows vanish. For even $s=m$, take the first $s-1$ directions, then use the sign of $\det M_s/\det M_{s-1}$ for the last direction by the scalar Schur complement. Zero is possible. Thus the test also works at a degenerate horizon.
* For $m=2$ and $H=2$, dominance for all initial conditions is equivalent to $\det A+\det Z+\operatorname{tr}(A)\operatorname{tr}(Z)\le1$, obtained from $h_2-h_1^2$. At $A=\operatorname{diag}(3/4,1/4)$ and $b=(1,1)^\top$ the equality is attained at $\rho=5/6$. Smaller positive penalties give two positive directions. Larger ones give one of each sign. The infinite comparison is unchanged.
* The finite argument extends to infinitely many distinct active positive heat factors without an infinite determinant. Use the first resolvent identity before multiplying by $d_A$. Through order $N$, $y^\top(I-tA)^{-1}v$ has independently specifiable coefficients using any $N+1$ active frequencies. This follows from a Vandermonde system with nonzero weights. The other scalar factor $1/[(1-t^2)(1+t v^\top(I-tA)^{-1}v)]$ has constant coefficient one. The coefficient matrix of size $N+1$ is zero beyond its anti-diagonal, which consists of ones. Continuously moving every earlier entry to zero leaves the determinant nonzero. Its inertia agrees with reversal, namely $(H,H-1,0)$ on these coordinates. The remaining kernel is neutral. The required initial field uses only finitely many frequencies.
* The proof depends on one scalar action, positive self-adjoint decay, additive actuation and exact one-step minimization. It does not establish a sign law for interacting turbulence, a general neural policy, asymmetric dynamics or persistent exogenous driving.

## Independent checks

Run `python -I -S paper/wave10/review/horizons.py` with standard Python. The [checker](../paper/wave10/review/horizons.py) reconstructs quadratic forms by simulating individual and paired basis vectors. It compares those matrices entry by entry to the coefficient construction with rational arithmetic. The [57 cases](../results/wave10_archive/theory/horizons.csv) cover 1–8 active rates, two-rate singularity and both sides of the boundary, mixed signs of the actuator, and a three-frequency viscous field through horizon 100. Rational symmetric elimination handles zero pivots. These checks test examples. The proof above covers the quantifiers.
