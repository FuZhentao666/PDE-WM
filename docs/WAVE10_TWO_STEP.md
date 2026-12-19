# How much do two true plant checks protect?

The first two uses of an accurate simulator can still miss almost the entire long-run loss. Here the duration is 500 decisions, the free Lipschitz constant is $q$ with $B=q^2=62499/62500$, and the effort floor is $\rho=0.01$ per squared successor displacement. The reference starts at the same state and never acts. Its cost must be positive to form a ratio. An upper bound on the ratio is also a cost inequality when the reference cost is zero.

| Information required in addition to the full immediate margin | Certified interval for the worst cost ratio | Example |
| --- | --- | --- |
| Test the sum through the next period with no further input | $(478.7293811,478.7293813)$ | One pulse attains the bound. Checking that sum adds no protection at these parameters |
| Test the additional free charge separately | $(476.5236516,476.5236519]$ | A turning input in a plane. Every compared charge strictly improves, and every action is an exact unconstrained one-step optimum |
| Require a nonpositive derivative of that next charge at full amplitude along an affine pulse segment | $(448.6740157,448.6740160]$ | A three-dimensional linear example simultaneously minimizes today's charge and tomorrow's free charge over the entire scalar action line |

A separate planar construction for the third row reaches **448.64919** while retaining a strict numerical surplus above the full immediate margin. The proposal is the endpoint of the tested action segment. The exact endpoint minimizes each charge over that segment. Both [experimental fraction selectors](../pde_wm/wave10_margin.py) choose the entire proposal at all 500 decisions. The second selector adds the next free charge. This check tests a rule on a prescribed proposal sequence. It establishes no claim about what a fitted observer will propose.

![Two finite examples](../results/wave10_figures/two_step.png)

Panels A and B use the second row. Panel C compares two different constructed environments. The first two rows nearly coincide on a linear scale. A number greater than one is adverse.

## The comparison and its geometry

At time $t$ write $z_t=F_t(z_{t-1})$ for the untreated state, $y_t=F_t(x_{t-1})$ for the unactuated successor from the reached state and $x_t=y_t-r_t$ for the realized one. Charge $\|x_t\|^2/2+e_t$. Set $x_0=z_0$. Let $p_t=z_t-y_t$, and for $t\ge2$ set $v_t=F_t(y_{t-1})=z_t-w_t$. The latter point erases the two most recent actions. Use $w_1=0$. Then $p_1=w_2=0$. Require

$$
 \langle x_t,r_t\rangle\ge 2e_t,\qquad e_t\ge\rho\|r_t\|^2 .
$$

The first inequality is precisely the full immediate margin. Under linear response to the command and quadratic price it is equivalent to optimality on the segment from zero to the realized action. Labels throughout refer to the same physical initial state and common exogenous inputs in each comparison. The maps can vary with time. Given $q$-Lipschitz free maps,

$$
 \|p_t\|^2\le B\|p_{t-1}+r_{t-1}\|^2,\quad
 \|w_t\|^2\le B\|p_{t-1}\|^2,\quad
 \|p_t-w_t\|^2\le B\|r_{t-1}\|^2.
$$

These apply to three distinct pairs and cannot be replaced by an estimate from just one path. At $t=2$ only the first is needed. Define

$$
 T_t^{\rm sep}=\|z_t-w_t\|^2-\|z_t-p_t\|^2,\qquad
 T_t^{\rm opt}=\langle z_t-p_t,p_t-w_t\rangle .
$$

The second and third rows require the respective $T_t\ge0$ at every $t\ge2$. The second condition implies the first by expansion. For an affine free map and linear input response, the successor after a fraction $a$ of the previous pulse and then zero is $y_t+(1-a)(p_t-w_t)$. The negative derivative of its energy at $a=1$ is $T_t^{\rm opt}$. Thus the third requirement means that the entire pulse minimizes the next charge over the segment. For nonlinear maps the algebraic inequality still makes sense but does not imply that derivative condition. An exact minimizer on an unbounded action line would have zero derivative at both dates.

## Upper certificates for separate inspection and for both optima

Use multipliers $(\lambda_t,h_t,a_t,d_t,g_t)$ in the [separate](../paper/wave10/review/two_step.csv) or [stronger](../paper/wave10/review/two_optima.csv) table. Divide the five integer entries of each row by $10^{12}$. Initially $h_1=a_1=d_1=g_1=d_2=g_2=0$. At the final time we can remove the command, since its local saving is nonnegative and its action affects no further periods or checks of earlier pulses. Thus $r_H=0$, $\lambda_H=0$. Use zeros beyond the table. All multipliers are nonnegative and $\lambda_t\ge1$ before $H$.

For $K$ equal to the upper endpoint of the corresponding interval, drop subscripts at time $t$ and denote the next row by a prime. The following quadratic form is positive definite on the remaining coordinates at each period.

$$
\begin{aligned}
 K\|z\|^2-\|x\|^2-\lambda\langle x,r\rangle
   +2\rho(\lambda-1)\|r\|^2-hT
 &+a\|p\|^2+d\|w\|^2+g\|p-w\|^2\\
 &-B\left(a'\|p+r\|^2+d'\|p\|^2+g'\|r\|^2\right).
\end{aligned}
$$

Indeed the [standalone reader](../paper/wave10/review/two_step.py) polarizes the scalar form on the active coordinates of $(z,p,w,r)$ and performs elimination with exact rational pivots. There are $4H-4=1996$ positive pivots for each table. Summing the forms over coordinates gives the same assertion for vectors. In the time sum the last six terms together are nonpositive by the three distance inequalities. Also

$$
 \lambda\langle x,r\rangle-2\rho(\lambda-1)\|r\|^2
 =2e+\lambda(\langle x,r\rangle-2e)+(\lambda-1)(2e-2\rho\|r\|^2)\ \ge\ 2e .
$$

This proves $J\le KJ_0$ without any assertion of convergence by a numerical optimizer.

We found the multipliers by using one Gram matrix of at most four vectors at each time, enforcing the displayed inequalities and fixing $\sum\|z_t\|^2=1$. The three pair constraints suffice to interpolate each free map on those three inputs as a Lipschitz function, by [Ryu et al., Fact 2](https://arxiv.org/pdf/1812.00146#page=5). They need not force an affine interpolant. The upper certificate uses only their necessity. The lower bounds below use explicitly affine free maps. No interpolation theorem, numerical solver or strong duality assumption is needed to verify the claimed intervals. Control applications of performance estimation already include [finite-horizon LQR](https://arxiv.org/pdf/2612.24277) and [perturbed LQR](https://arxiv.org/pdf/2610.29910).

## A charged planar actuator

Work in a frame where $F_t(x)=z_t+q(x-z_{t-1})$. In the construction only, divide the variables at time $t$ by $q^{t-1}$ and suppress the rescaling mark. Thus doubled costs receive weight $B^{t-1}$. Each command subtracts $r b_t$ for a unit vector $b_t$ and scalar $r$, with normalized effort $\rho r^2$. The normalized gap $P=z-x$ changes by $r b_t$. Given the incoming gap, prescribing any $y$ sets $z=P+y$ before the action. Let $c=1+2\rho=1.02$. The true unconstrained optimum is $r=\langle y,b_t\rangle/c$. In the old input frame the next free energy saving of a pulse of size $r$ is proportional to $2r y_{\rm next,1}+r^2$. Multiplying by a positive $B^{t}$ does not change its sign.

For the separate column take $r_1=0.15$, $y_1=c r_1 b_1$ and $b_1=(1,0)$. For periods 2 through 22 use the 21 pairs in the reader's TURNS, scaled by $10^{-9}$. If the old gap has coordinates $(u,v)$ and the pair is $(a,Z)$, let

$$
 \eta=\tfrac12-10^{-10},\quad y=(-\eta r_{\rm old},Z-v),\qquad
 b_t=\left(\frac{1-a^2}{1+a^2},\frac{2a}{1+a^2}\right)
$$

in the old frame. Apply the true greedy action and rotate the gap coordinates into the new input frame. At the next check the saving in doubled scaled units is $(1-2\eta)r_{\rm old}^2>0$. For all remaining periods keep the last direction and $y=(c\delta,-Kv/(K-1))$ with $\delta=10^{-13}$. The first gap component increases by $\delta$ per step. The second stays $v$. The positive current and additional savings include tiny quantities. Their signs come from rational arithmetic. The minimum nonzero margin of the experimental decision rule is addressed separately below.

The inputs and translations in each two-dimensional example can be fixed in advance. A rotation of coordinates at each period sends $b_t$ to a fixed actuator. This changes the free transition to $q$ times a rotation plus a translation. The [scheduled shear realization](WAVE10_JOINT_BOUND.md) implements those maps on one sine and cosine pair with positive viscosity. It allows scheduled transport and forcing. It does not require a steady load.

## The same optimum at both dates

Use the normalized variables above. Write $\mu=448.674016/447.674016$. Take $r_1=0.054$ and $y_1=cr_1 b_1$. Up to and including period 48, the [47 pairs](../paper/wave10/review/two_turns.csv) give the tangent of half the turn and a transverse coordinate $b$, both scaled by $10^{-10}$. In the old input frame take $y=(0,b)$, turn by the prescribed angle $\theta$, and set $r=b\sin\theta/c$. This makes the command optimal now and its successor energy also optimal after the next free step. Indeed $y_{\rm next}\perp b_t$ makes the derivative of that energy zero. At period 49 choose $y=(0,-\mu v)$ in the last frame. From period 50 take $y=-\mu P$. At all times from 49 onward allow control on a third axis orthogonal to this plane, so the true optimum is zero for both charges.

The charge functions are convex quadratics, and the input is scalar. This proves global optimality on each complete action line, including the terminal single decision. The problem with a second action optimized rather than set to zero is a different one. The [independent Cartesian test](../tests/test_wave10_two_step.py) checks the two derivatives on the whole path.

## Strict margins, actual selection, and a planar system

The following construction stays in the plane. Actions minimize the individual charges on the entire segment from zero to the proposal. The optimizer outside the segment is unrestricted. Keep the initial 48 periods of the preceding rule, changing $c$ in the formula for $y_1$ and the command denominators only to $c+10^{-6}$. The physical cost still uses $c$. At time 49 retain $y=(0,-\mu v)$, but rotate the input by $\pi-2\arctan(3/20000)$ and take $r=\langle y,b_{49}\rangle/\sigma$, $\sigma=1.05$.

Now put $\delta=1/5000$. For every remaining period choose a unit input direction $b$ on which the old gap has projection $-\delta/2$. Set

$$
 y=-\mu P+(\sigma-\mu/2)\delta b,\qquad r=\delta.
$$

Then $\langle y,b\rangle=\sigma\delta$. The gap projection flips to $+\delta/2$ and its norm is unchanged. Write $W^2=\|P\|^2-\delta^2/4>0$. Choose the orientation for which the transverse component is $-W$. At the first transition to this rule, the reader verifies $-\mu\langle P,b_{49}\rangle>(\sigma-\mu/2)\delta$, so $\langle y,b_{49}\rangle>0$. Subsequently the cosine between successive directions is $(4W^2-\delta^2)/(4W^2+\delta^2)$ and its product with $\sigma-\mu/2$ exceeds $\mu/2$. Hence the next free energy always decreases along the pulse segment. The actual gap in successive rotating frames can be maintained with a fixed angle.

For an effective denominator $c'$ and a fraction $a$ of the pulse, the surplus over the full immediate margin is $B^{t-1}a(c'-ac)r^2$. For the four nonzero fractions in the experiment the minimum occurs at $a=1$. Every unactuated stage charge is below one and the charges decrease throughout the segment, so the experimental surplus threshold is $10^{-9}$. The exact minimum exceeds $1.19\times10^{-9}$. The reader evaluates the tail costs from $W^2$ directly, without irrational arithmetic. The resulting ratio lies in $(448.64919,448.64920)$.

After independently simulating the rotated system, we passed all 500 decision arrays through the two original fraction selectors. Both chose fraction one throughout, with proposals encoded first as binary64 and separately as binary32. The latter trial rounds only the prescribed proposals once. Trial costs, state evolution and selection remain double precision. Its measured ratio was 448.64919010. These are tests of the same scalar comparisons as in the experimental driver. The synthetic plant, action directions and proposal sources differ from the turbulent benchmark.

## Why the two-period sum alone permits the original worst case

Let $\alpha=1/c$, $p=1-\alpha$, $Q=\sum_{j=1}^{H-1}B^j$. Write $K$ for the greater root of

$$
 (K-p)(K-1)=\alpha^2 Q K.
$$

For the [backward calculation](WAVE10_DRIVEN_BOUND.md) at full margin with no future test, the perpendicular and aligned coefficients are
$T_0=L+K/(K-1)$ and
$T_1=p+p^2L+(p-\alpha pL)^2/(K-p-\alpha^2L)$.
Under the stated price and full margin, $g=p$. Let
$L_{\max}=(K_-/(K_--1))\sum_{j=1}^{H-2}B^j$, where $K_-$ is the rational lower endpoint in the table.
The denominator $D=K-p-\alpha^2L$ stays strictly positive through $L_{\max}$.
The expression $(T_0-T_1)D$ is concave in $L$. The rational checks bound it from below at zero and $L_{\max}$, replacing $K$ in $D$ by the lower endpoint and $K/(K-1)$ by the ratio at the upper endpoint. Both factors being multiplied are positive. Thus all periods except the first are bounded by the perpendicular recursion. At the first stage the incoming gap is zero and the defining equation gives $D=0$ at $L=Q K/(K-1)$. The aligned homogeneous coefficient vanishes, which proves the upper bound.

For equality use the first axis with $z_1=c$ and subtract one. Later take $z_t=-1/(K-1)$ along that axis and direct the actuator along the perpendicular axis. The first saving in doubled units is $c$, while the loss in the next free period is $B(1+2/(K-1))<c$. Thus the first pulse passes both required sums, and the later zero pulses tie. Substituting the two geometric costs gives the factor $K$. Tiny positive commands along the perpendicular axis yield strict checks and approach the same value. This conclusion holds at the stated parameters and does not imply that a second-period sum is always ineffective.

## Reproduction

~~~bash
python -I -S paper/wave10/review/two_step.py
python scripts/check_wave10_two_step.py
python -m pytest -q tests/test_wave10_two_step.py
~~~

The first command is the exact certificate check using the standard library. Keep its three CSV inputs beside the reader. The second independently integrates the planar examples and calls the action selectors, producing [summary values](../results/wave10_archive/theory/two_step.json), [the two 500-period histories](../results/wave10_archive/theory/two_step.csv) and the figure. Last-bit sign decisions in the strictly improving example require the exact calculation.

Optional discovery used Clarabel 0.11.1, NumPy 1.26.4 and SciPy 1.13.1 on a Windows CPU. Run the following command in an environment with these dependencies, using a fresh folder.

~~~bash
python scripts/search_wave10_two_step.py --out output/search/two
~~~

Clarabel returned AlmostSolved for both searches. The floating primal and dual numbers were used to suggest the construction and multipliers. Rounded output from a different solver build can fail positive definiteness. The archived integer multipliers determine the claimed inequalities. The [search script](../scripts/search_wave10_two_step.py) also rejects a new candidate if the independent rational check fails. The numerical searches used no study trajectories.
