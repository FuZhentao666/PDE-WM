# How many verified future costs control the worst loss?

A single action is tried against doing nothing at the same reached state. Both continuations then take zero action. Suppose the action costs no more over **every** shorter window through length $m$, including the effort in the first period. Repeat this decision at each time. Here is the sharp worst-case cost relative to zero from the start for free transitions with a common Lipschitz bound. We allow a different forcing at every step. The claim holds for the specified comparison rule. A jointly optimized plan solves a [different problem](WAVE10_PREVIEW.md).

For a true greedy decision or a prescribed minimum saving proportional to the displacement energy, see [the combined guarantee](WAVE10_JOINT_BOUND.md). In particular, the following bound remains valid but can be loose under these additional restrictions.

## Result

Keep the [pulse notation](WAVE10_WINDOW_DIAGNOSTIC.md). Write $x_i$ for the state after the action, $z_i$ for the trajectory with zero input from $x_0=z_0$, and $F_i$ for the common zero-input map. Assume $F_i$ is $q$-Lipschitz, $q\ge0$. The charge at $i$ is $\|x_i\|^2/2+e_i$, with $e_i\ge0$ and no effort under zero. Let $J$ be the sum over $H$ decisions and $J_0$ the sum on the zero trajectory. For each $1\le m\le H$, define

$$
 L=\lceil H/m\rceil,\qquad r=H-(L-1)m,\qquad G_j=\sum_{i=0}^{j-1}q^{2i}.
$$

There are $L-1$ complete blocks and a final block of length $1\le r\le m$. These blocks are contiguous periods along one deterministic path. They have no statistical interpretation. Let $S$ be the $L\times L$ lower shift with entries $\kappa_i=S_{i,i-1}$ for $2\le i\le L$. Use $\kappa_i=q^m$ except at the last edge, where $\kappa_L=q^m\sqrt{G_r/G_m}$. Put

$$
 T=(I+S)(I-S)^{-1},\qquad K=\|T\|_2^2.
$$

**Theorem.** If every pulse comparison above is nonnegative for lengths $1,\ldots,\min(m,H-t+1)$ at every decision $t$, then

$$
                     J\le K J_0 .
$$

This is the smallest such factor for each $H,m,q$. A scalar system attains it, with ties at each tested time. For $q>0$ it is still the supremum if we require a strict improvement in each inspected charge for every **nonzero** command and allow an arbitrarily small positive effort price. No common lower bound on that price is claimed in sharpness. With $J_0=0$ the undivided inequality remains valid.

**What it implies.**

* If $q=0$ or $m=H$, then $K=1$. If $q=1$ and $m$ divides $H$, then $K=\cot^2(\pi m/(4H))$. This last expression uses the known triangular norm of [Davies and Simon, Theorem 2](https://arxiv.org/pdf/math/0603098), also derived in the [one-step analysis](WAVE10_DRIVEN_BOUND.md).
* For $q=1$ and $H/2\le m\le H$, the exact factor is $(\sqrt{H/m}+\sqrt{H/m-1})^2$. The last edge matters. Treating the tail as another full block would give $3+2\sqrt2$ even at $m=H-1$. To guarantee a ratio at most $b$ for $1\le b\le3+2\sqrt2$, the least length is $\lceil 4Hb/(1+b)^2\rceil$. The rule is nested as $m$ increases. If $b=3+2\sqrt2$ and $m<H/2$, the matrix contains two full blocks and a positive connection to a third, giving a strictly larger norm.
* For $q=1$ the growth is $\Theta((H/m)^2)$, by comparison with $L$ full blocks and the first $L-1$ full blocks. For $0<q<1$ the factor is bounded above by $((1+q^m)/(1-q^m))^2$, using the geometric series for $T$. For each fixed $m,q$ this upper limit is approached as $H\to\infty$ by using constant inputs on the complete blocks.
* Add the **full immediate margin** $s_t\ge\|x_t-F_t(x_{t-1})\|^2/2+e_t$, where $s_t$ is the immediate saving. For $q=1$ the [common-drive bound](WAVE10_DRIVEN_BOUND.md) also gives $J\le H J_0$. The worst growth is then exactly $\Theta(\min\{H,(H/m)^2\})$. The upper bound uses $\min\{H,K\}$. The [single-frequency steady shear](WAVE10_ROLLOUT.md) supplies the matching order for every $m=o(H)$, with price 0.01, a unit cap and true greedy actions. Where $H/m$ stays bounded, zero itself gives a ratio of one. There is no assertion that either upper constant is attained for every finite problem with both requirements.

![Sharp worst cost at horizon 500](../results/wave10_figures/window_bound.png)

At $H=500$, $q=1$ and $m=28$, the exact factor without the full margin is 516.31222. It drops to 481.27686 at 29. A stronger immediate margin alone gives a cap of 500. These are uniform worst cases over systems. A particular flow can behave much better. No such Lipschitz condition is assumed for the turbulent experiments.

## A signed bound without any acceptance assumption

The proof also gives a tighter diagnostic when the actual comparisons are available. Write $F_{i:j}=F_i\circ\cdots\circ F_j$ with empty compositions equal to the identity. For $1\le t\le h\le\min(H,t+m-1)$ sum the advantages of all pulses from $1$ through $t$, each ending no later than $h$,

$$
 C(t,h)=\sum_{s=1}^{t}\left[-e_s+
 \frac12\sum_{i=s}^{\min(s+m-1,h)}
  \Big(\|F_{i:s}(x_{s-1})\|^2-\|F_{i:s+1}(x_s)\|^2\Big)\right].
$$

This convention counts a saving as positive. Assume $L\ge2$ and $q>0$. Let $v$ be a positive maximizing right singular vector of $T$ and $w=Tv$. Define

$$
 h_i=\frac{[(I-S^\top)^{-1}w]_i}{w_i},\qquad u=(L-2)m+1 .
$$

For a discrete offset $D$ on $0,\ldots,r-1$ take survival probabilities

$$
 \Pr(D\ge k)=\frac{1-G_k/G_r}{1-G_k/G_m}\quad(0\le k<r),
 \qquad \Pr(D\ge r)=0.
$$

Write $\overline C=\mathbb E_D C(u+D,(L-1)m)$. This is a deterministic weighted sum. All coefficients in

$$
 \mathcal S=C(H,H)+
 \sum_{i=1}^{L-2}(h_i-h_{i+1}) C(im,im)+(h_{L-1}-1)\overline C
$$

are nonnegative. **For arbitrary executed actions** we have $J+\mathcal S\le KJ_0$. Thus it is enough to check the sign of this single weighted sum. At most two lengths of comparison per action enter it. One goes through the maximum available length. The other stops at the end of the action's block. Where these coincide only one is used. Always checking all shorter lengths is a simple sufficient rule. For $q=0$ or $m=H$, $J+C(H,H)=J_0$ directly.

### Why one length alone can fail

Take $H=6,m=3$, scalar motion $x_i=x_{i-1}+z_i-z_{i-1}+u_i$, $x_0=z_0=0$, no effort price. Choose

$$
 z=(-6,-6,-3,3,3,-3),\quad u=(10,0,-22,0,0,0).
$$

At each decision the longest available comparison ties. The second nonzero command makes the immediate charge worse. The realized path is $(4,4,-15,-9,-9,-15)$ with $J/J_0=161/27>3+2\sqrt2$. The longest available comparison alone does not imply the theorem's conclusion.

## Proof of the signed inequality

### All cuts at one calendar time

Let $a_i^2=\|x_i\|^2+2e_i$, $c_i=\|z_i\|$ and $b_i$ be the norm at $i$ after removing the last $\min(m,i)$ actions. This last state is $z_i$ at $i\le m$ and $F_{i:i-m+1}(x_{i-m})$ later. Write $p_i$ for its distance to $z_i$. Cancelling at each fixed $i$ in $C(t,h)$ leaves

$$
 2C(t,h)=\sum_{i=1}^h b_i^2-\sum_{i=1}^t a_i^2
               -\sum_{i=t+1}^h\|F_{i:t+1}(x_t)\|^2. \tag{1}
$$

In fact the earliest included pulse at $i$ has index $\max(1,i-m+1)$, giving the first norm. Its alternative with the action included cancels the next pulse's alternative with the action excluded. The last pulse has index $\min(t,i)$, giving the subtracted norm. The restriction $h\le t+m-1$ ensures no empty time diagonal.

Group $a_i,b_i,c_i,p_i$ into blocks and take the Euclidean norm in each block, denoted by $A_i,B_i,Z_i,P_i$ respectively, now indexed by block. Clearly $B_i\le Z_i+P_i$, $B_1=Z_1$. For $2\le i<L$ the Lipschitz bound applied over $m$ free transitions gives

$$
       P_i\le q^m(A_{i-1}+Z_{i-1}).
$$

This comparison pairs equal offsets of successive complete blocks. Using only the first $r$ offsets of the penultimate block here could concentrate all its energy in those positions. The following step prevents that loss in the bound.

### The partial block

For $0\le k<r$ consider the penultimate block starting at time $u$. Keep its actions through $u+k$ and then set all subsequent actions to zero through that block's end. Denote the resulting states at $u+j$ by $X_j^k$, $0\le j<m$. Set

$$
 W^2=\mathbb E_D\sum_{j=0}^{m-1}
  \left(\|X_j^D\|^2+2e_{u+j}\mathbf1_{j\le D}\right).
$$

For any $j,k$ put $\ell=\min(j,k)$. From $X_j^k$ continue with zeros for $m+\ell-j$ steps. The result is exactly the state at $u+m+\ell$ with its last $m$ actions removed. If $j\le k$, we start on the actual path. Otherwise the first $j-k$ free steps have already been taken. Therefore

$$
 q^{-m-\ell}p_{u+m+\ell}\le
                 q^{-j}(\|X_j^k\|+c_{u+j}).
$$

Draw an independent index $I$ with masses $q^{2j}/G_m$ for $0\le j<m$. The specified survival function of $D$ decreases from one to zero, since $G_r\le G_m$. Multiplying it by the survival function of $I$ shows that $\min(I,D)$ has masses $q^{2\ell}/G_r$ on $0,\ldots,r-1$. Take the root mean square over $j=I,k=D$ and use the triangle inequality to obtain

$$
                P_L\le q^m\sqrt{G_r/G_m}(W+Z_{L-1}).
$$

For $r=m$ we have $D=m-1$ with probability one and $W=A_{L-1}$.

### Positive multipliers and the cost bound

Replace $A_{L-1}$ by $W$ and $A_L$ by $B_L$, calling the resulting vector $U$. All earlier entries stay fixed. We have

$$
 B_i\le Z_i+\kappa_i(Z_{i-1}+U_{i-1}),
$$

with the predecessor terms omitted at $i=1$. We show

$$
 \sum_i h_i B_i^2-\sum_i(h_i-1)U_i^2\le K\sum_i Z_i^2 . \tag{2}
$$

Since $T^\top T$ is strictly positive entrywise, its top eigenvector $v$ can be taken strictly positive. Write $d_i=h_i w_i$. Then $d_i=w_i+\kappa_{i+1}d_{i+1}$ and $K v_i=d_i+\kappa_{i+1}d_{i+1}$ from $T^\top w=K v$. Omit the last successor term. For each $i$ use weighted Cauchy with reference summands $v_i,\kappa_i v_{i-1},\kappa_i w_{i-1}$, whose sum is $w_i$. Thus

$$
 h_i B_i^2\le d_i\left(
 \frac{Z_i^2}{v_i}+\frac{\kappa_i Z_{i-1}^2}{v_{i-1}}
                      +\frac{\kappa_i U_{i-1}^2}{w_{i-1}}\right).
$$

Collecting gives coefficient $K$ for $Z_i^2$ and $h_i-1$ for $U_i^2$, as required.

It remains to show $h_1\ge\cdots\ge h_L=1$. Every $h_i\ge1$ and $2h_i=1+K v_i/w_i$. Put $g=(I-S)^{-1}v$, $g_0=0$, $a=q^m$. The generalized eigenvalue equation

$$
 (I+S)^\top(I+S)g=K(I-S)^\top(I-S)g
$$

gives $g_{i-1}+g_{i+1}=((K-1)(1+a^2)/(a(K+1))) g_i$ for $1\le i\le L-2$. These are exactly the rows before the shortened edge. Consequently $g_i^2-g_{i-1}g_{i+1}=g_1^2>0$ there. This makes $g_{i-1}/g_i$ increasing through $L-1$, hence $v_i/w_i=(g_i-a g_{i-1})/(g_i+a g_{i-1})$ decreasing through $L-1$. The final comparison follows from $h_L=1$.

By (1) the prefix sums of $B_i^2-U_i^2$ up to $b\le L-2$ are $2C(bm,bm)$. The last two prefix sums are both $2\overline C$. Also $\sum_i U_i^2=2J+2C(H,H)-2\overline C$. Substitute into (2) using summation by parts and divide by two. This proves $J+\mathcal S\le KJ_0$.

## Sharpness and independent checks

Use a scalar system with $z_0=0$, $F_t(x)=q(x-z_{t-1})+z_t$. Within a block $i$ of length $\ell_i$, fill the untreated signal in order with

$$
                 (-1)^{i-1} q^j v_i/\sqrt{G_{\ell_i}},
                 \qquad j=0,\ldots,\ell_i-1 .
$$

Only at each block's first decision set $x_t=-F_t(x_{t-1})$, with zero effort. For the rest of the block, $F_t(x)=qx$ and the command is zero. Each nonzero action therefore ties in every inspected charge through that block. A zero action trivially ties. The realized cost amplitudes have block norms $w_i=v_i+\kappa_i(v_{i-1}+w_{i-1})$, because the next block's reference reverses sign. Hence $J/J_0=K$. For $q>0$ replace reflection by an additive input $-2(1-\epsilon)F_t(x_{t-1})/(1+2\rho)$ at the same times and pay $\rho$ times its square. For $\epsilon,\rho>0$ sufficiently small this strictly lowers the current charge and each inspected future energy at every nonzero command. The ratio tends to $K$ by continuity. A common rescaling enforces any positive input cap.

* [Exact integer signs](../paper/wave10/review/windows.py) enclose 643 factors in intervals of width at most $10^{-8}$. A proposed upper endpoint $b$ is strictly above the optimum if and only if $b(I-S)^\top(I-S)-(I+S)^\top(I+S)$ is positive definite. Only the squares of the edge weights enter the trailing principal minors. Their rational denominators are cleared at every iteration.
* [Independent simulation](../scripts/check_wave10_windows.py) checks the full dense singular values. It simulates exact and perturbed reflections and validates the multipliers and the distribution of the last cut for 637 of the 643 cases. In six cases with more than one block and $q^m<10^{-6}$, close singular values make the singular vector numerically unreliable. The interval and matrix checks still apply.
* The same program checks all cuts on 576 nonlinear trajectories whose commands pass the prefix tests and 576 with unrestricted choices, using common random inputs. Of the 9,160 nonzero commands on the screened paths, 5,779 increase some separately inspected charge despite passing every cumulative comparison. These constructed inputs check algebra. They are unrelated to the held-out PDE blocks.
* [Brackets and attainable ratios](../results/wave10_archive/theory/window_bound.csv) · [Nonlinear checks](../results/wave10_archive/theory/window_bound.json)

~~~bash
python -I -S paper/wave10/review/windows.py
python scripts/check_wave10_windows.py
python -m pytest -q tests/test_wave10_window_bound.py
~~~
