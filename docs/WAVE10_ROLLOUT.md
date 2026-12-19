# How long can an exact pulse comparison keep giving the wrong advice?

A one-step controller can benefit every separate future period that it checks, on **every** visited state, and incur an unbounded cost ratio when the test is repeated. A single frequency, constant forcing, one sensor and one bounded actuator suffice. The length checked may grow almost linearly with the scoring horizon. The system varies with that horizon.

This statement concerns a trial action followed by a fixed base policy, here zero. The [separate preview example](WAVE10_PREVIEW.md) optimizes every future action in the plan. The information budgets and the decision problems differ.

## What the test buys

At a reached state, compare an action with inaction and then apply zero on both branches. At length $m$ include the immediate cost, with its effort, plus $m-1$ future field costs. Shorten the comparison if it would pass the scoring horizon. Call its saving $A_t^{(m,H)}$. This is truncated rollout with zero terminal value, a standard construction described by [Bertsekas, Rollout, Policy Iteration, and Distributed Reinforcement Learning (2020)](https://web.mit.edu/dimitrib/www/Rollout_Complete%20Book.pdf#page=129). Full rollout has a policy improvement guarantee.

For a common drive, write $F_t$ for the free step, $x_i$ for the controlled state and $z_i$ for the untreated state. Summing the comparisons gives the identity in the [window diagnostic](WAVE10_WINDOW_DIAGNOSTIC.md).

$$
 J_0-J = \sum_{t=1}^H A_t^{(m,H)}
 +\sum_{i=m+1}^H\left[E(z_i)-E(F_i\circ\cdots\circ F_{i-m+1}(x_{i-m}))\right].
$$

It holds path by path, including for nonlinear dynamics. If every checked pulse improves the sum and $m=H$, the second term vanishes and the controlled path wins. Truncation changes this argument. The omitted term can have a larger magnitude and opposite sign even with a strict saving at each checked future time separately.

## A lower bound for any sublinear comparison length

**Theorem.** Fix any integer sequence $1\le m=m(H)=o(H)$. There are viscous shear systems with a fixed scalar action price $0.01$ and unit cap for which all of the following hold.

1. At every decision the command is the unique true immediate optimizer. Its magnitude is at most $2/3$.
2. If future actions are set to zero, applying the command now lowers **each** of the next $m$ charges separately against doing nothing now. The first charge includes effort.
3. If admissible candidate commands must meet the full immediate margin, the same command is optimal for the sum of any of these shorter comparisons. This holds on the continuous admissible interval, hence also on any finite subset containing that command. Reoptimization after each action keeps selecting the immediate optimizer.
4. The resulting cost ratio grows as
$$
              \frac{J}{J_0}=\Theta\!\left(\min\{H,(H/m)^2\}\right).
$$
In particular it diverges. This is an achieved growth rate on the construction. It is not an upper bound over other systems.

**Plant.** Choose $N=\max(4,H,2+4m^2)$, $n=N-2$, $r=n/N$, $s=2\sqrt n/N$. Let

$$
 A=\begin{pmatrix}r&-s\\ s&r\end{pmatrix},\qquad b=(1,0)^\top,
 \qquad z=(1,a)^\top/3,\qquad 1\le a\le2 .
$$

Use $x_0=z$, $y_t=z+A(x_{t-1}-z)$, $x_t=y_t+b u_t$ and charge $\|x_t\|^2/2+0.01 u_t^2$. Thus $z_t=z$. The magnitude and angle of the free linear part are
$q=\sqrt{1-4/N^2}<1$ and $\theta=\arctan(2/\sqrt n)$. No exogenous noise is needed. Spatial realization uses $\omega(\eta)=\sqrt2(x_1\cos\eta+x_2\sin\eta)$ on the periodic torus with prescribed mean transverse speed $\theta$ and viscosity $-\log q$. Self-advection on this shear is zero. The mean velocity is excluded from the vorticity cost. With $\lambda=\log q+i\theta$ the held complex forcing coefficients are $\lambda(f_1+i f_2)/(\exp\lambda-1)$ and $\lambda/(\exp\lambda-1)$ for $f=(I-A)z$ and the unit actuator respectively. The imaginary part multiplies the sine mode. Integration over one period gives exactly the stated map. One probe supplies $y_{t,1}=q\,\omega_{t-1}(-\theta)/\sqrt2+f_1$ with known constant $f_1$. The sensor is deliberately aligned. This is not an unknown-load guarantee.

**Trajectory bounds.** Write $\alpha=50/51$, $p=1-\alpha=1/51$. The exact greedy input is $u_t=-\alpha y_{t,1}$. For $Y_t=3y_{t,1}$, $D_t=3(z_2-x_{t,2})$,

$$
 Y_1=1,\quad D_1=0,\qquad
 Y_{t+1}=1-r+rpY_t+sD_t,\qquad
 D_{t+1}=rD_t+s(1-pY_t).
$$

Induction gives $0<Y_t\le2/(1-p)$, $0\le D_t\le s/(1-r)$. Indeed $1-pY_t\ge0.96$, and $s^2=2r(1-r)$, so $Y_{t+1}\le1+r+2rp/(1-p)\le2/(1-p)$. Therefore the unit cap is inactive and

$$
        0.96s\sum_{j=0}^{t-2}r^j\le D_t\le s(t-1).
$$

For $H\le N$, $r^{H-2}\ge e^{-2}$ by the lower bound $\log(1-x)\ge-x/(1-x)$. Hence $D_t=\Theta(H/\sqrt N)$ throughout the latter half as $H$ increases. Under the stated growth of $m$, $H/\sqrt N$ diverges. The controlled sine coefficient $(a-D_t)/3$ then has magnitude of order $H/\sqrt N$ in that half and at most this order elsewhere. The other charges are uniformly bounded and $J_0=H(1+a^2)/18$. This proves the ratio claim.

**Every inspected charge favors the pulse.** Parameterize the command as $u=-\beta Y_t/3$. The full margin requires its immediate saving to be at least $\|x_t-y_t\|^2/2+0.01u^2$. Substitution gives exactly $0\le\beta\le\alpha$. The current saving is
$Y_t^2(\beta-0.51\beta^2)/9$, increasing up to the unique optimal $\beta=\alpha$. At offset $j\ge1$, with both subsequent controls zero, the saving is

$$
 \frac{\beta Y_t}{9}
 \left[(1-\beta/2)q^{2j}Y_t+
        q^j\{\cos(j\theta)+a\sin(j\theta)-q^j\}\right]. \tag{2}
$$

This follows by subtracting the two field energies. The change in state is $-\beta Y_t A^j b/3$ and $(A^j)^\top A^j=q^{2j}I$. The derivative in $\beta$ replaces $1-\beta/2$ in brackets by $1-\beta$ and removes the initial $\beta$. For $1\le j\le m-1$, $j\theta\le 2(m-1)/\sqrt n<\pi/2$, so $\cos(j\theta)+a\sin(j\theta)\ge1$. Both the saving at the greedy command and the derivative throughout the admissible interval are strictly positive. This establishes all three decision claims. The individual savings themselves require no margin filter.

The reason for the separation is that rotation initially points the action response toward a component of the untreated equilibrium. Later the response rotates past that component. The new command at each decision acts on a state already displaced by all the earlier commands. The stationary reference receives no such accumulation.

## One fixed plant with 500 decisions

Keep $N=H=500$, $q^2=62499/62500$, $a=23/\sqrt{498}$, price 0.01 and the unit cap. Compared with the earlier equilibrium at $a=-1/\sqrt{498}$, this changes the initial sine component and the steady load needed to maintain it. The change was designed after viewing the earlier analytic example. It leaves the deviation dynamics and the greedy command sequence unchanged.

| Comparison | What happens on the new plant |
| --- | --- |
| First command | Saves 47.54% of the first charge |
| Minimum immediate saving | $8.2017603\cdot 10^{-6}$ at decision 3 |
| Separate future charges | Always cheaper through length 18, including the pulse. The 19th charge is higher for the pulse at decision 3. |
| Sum over a continuation | Always cheaper through length 28. The first pulse with a worse 29-period sum is at decision 2. |
| Optimal signal within the full-margin interval | For every length up to 28, choose the exact immediate optimizer. At 29 a shorter pulse may help. |
| True cost on the executed path | First higher stage at 31, first cumulative loss at 48, then a loss through 500 |
| Terminal costs | $J=4374.12115744$, $J_0=57.28469433$, $J/J_0=76.35758920$ |

The following table sums over the 500 visited states. Near the end the comparison is shortened, including a single period for the final action.

| Maximum length | Sum of advantages | Smallest advantage | Remaining contribution | True saving |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 41.2222 | 0.00000820 | −4358.0587 | −4316.8365 |
| 2 | 88.5081 | 0.00013422 | −4405.3445 | −4316.8365 |
| 18 | 1039.6774 | 0.00702007 | −5356.5138 | −4316.8365 |
| 28 | 1131.7124 | 0.00028452 | −5448.5489 | −4316.8365 |
| 29 | 1102.0462 | −0.00242464 | −5418.8827 | −4316.8365 |
| 500 | −4316.8365 | −25.52033758 | 0 | −4316.8365 |

![Pulse comparison and cumulative loss](../results/wave10_figures/rollout.png)

These boundaries concern the **first** violation. Neither a single offset nor an accumulated comparison need vary monotonically as the horizon increases. At the earlier equilibrium every two-period sum is positive, yet an individual second-period cost can increase. The earlier greedy cost ratio was 182.76626.

## Checks

* In coordinates $(3x_1,3\sqrt{N-2}\,x_2)$ the free linear part is the integer matrix with rows $(n,-2)$ and $(2n,n)$ divided by $N$. Both equilibria have integer coordinates. [Integer arithmetic](../paper/wave10/review/rollout.py) checks all 125,250 feasible pulse and window pairs on each plant. After dividing by a positive factor the signs in (2) and the end derivatives are affine in the current $Y_t$. The program encloses it with dyadic rationals and falls back to the full integers whenever the enclosure is inconclusive. It also brackets the cost ratio and minimum immediate saving.
* [Independent numerical propagation](../scripts/check_wave10_rollout.py) advances two explicit states for each trial and checks the signs, the first violations and the final contributions. Summing along each time diagonal recovers the true saving at that decision. A spatial Fourier calculation on 16 and 32 nodes uses fourth-order Runge–Kutta with 4, 8, 16 and 32 substeps. Each command uses only the point reading and known steady load. At 32 substeps both grids reproduce all individual and summed signs for available windows through 32 and the maximum absolute cumulative ratio error is below $10^{-9}$.
* The [integer bounds](../results/wave10_archive/theory/rollout.json), [window profiles](../results/wave10_archive/theory/rollout_windows.csv) and [trajectories](../results/wave10_archive/theory/rollout_paths.csv) are deterministic diagnostics. Window profiles use only starts with $m$ available periods for counts. Their last three columns instead use all 500 starts of comparisons with truncation at the end. These starts are successive states on one trajectory. They are not independent samples.

~~~bash
python -I -S paper/wave10/review/rollout.py
python scripts/check_wave10_rollout.py
python -m pytest -q tests/test_wave10_rollout.py
~~~
