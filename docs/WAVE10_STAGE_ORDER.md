# From a one-period comparison to a pathwise certificate

This is a supplementary deduction for the [privileged veto diagnostic](WAVE10_VETO_PROTOCOL.md). It was recorded on 19 December 2026, after the original internal study and Jets persistence study had been inspected and before opening the veto outcomes. The deduction uses the already recorded alternatives. It requires no new simulation, training, tuning, exclusion or directional test.

## The first stage that costs more

Fix a realized input sequence. Use one-based decision indices $t=1,\ldots,H$, a common initial field $x_0=z_0$, and nonnegative energy $E$. Let $F_t$ be the untreated one-period map under the actual input. The reference path has $z_t=F_t(z_{t-1})$. For the controlled path $x_t$, let $b_t=F_t(x_{t-1})$ be its local untreated alternative and $e_t\ge0$ its executed effort charge. The charge for zero is zero. Define

$$
d_t=E(z_t)-E(x_t), \qquad
s_t=E(b_t)-E(x_t)-e_t, \qquad
r_t=E(z_t)-E(b_t).
$$

These are the field energy advantage, the local saving, and the difference between two untreated successors. The realized stage saving is $d_t-e_t=s_t+r_t$. Summation gives the path saving, including each action charge once.

**Proposition.** Suppose each local saving is nonnegative and the realized path saving is strictly negative, with every term finite. There is a first period $k$ at which the realized stage saving is negative. At this period

$$
 k\ge2, \qquad
 E(x_{k-1})\le E(z_{k-1}),\qquad
 E(F_k(x_{k-1}))>E(F_k(z_{k-1})).
$$

Indeed $r_1=0$, so the first stage cannot lose. Every stage before $k$ has $d_t\ge e_t\ge0$. At $k$, the inequality $r_k<-s_k\le0$ reverses the order of the two incoming fields after the *same zero command*. This is a necessary witness, including possible incoming ties. Its presence does not imply a loss at the final horizon. A first negative stage and a first negative cumulative saving need not occur together.

Consequently, if every untreated step preserves weak energy order for every pair of states reached by the two histories, stage dominance guarantees nonnegative cumulative saving at every prefix. The stronger statement with all state pairs is a sufficient structural condition. This condition concerns the effect of the same background evolution on two states. A bound on the norm or on the distance between trajectories alone does not imply it.

### How restrictive is that condition?

For $E(x)=\|x\|^2/2$ on a real Euclidean space, an affine map $F(x)=Ax+f$ preserves weak energy order for every pair of states if and only if $A^\top A=\lambda I$ for some $\lambda\ge0$ and $A^\top f=0$. States of equal norm imply equal output energy by applying the order twice. Comparing $x$ with $-x$ removes the linear term. Constancy of the remaining quadratic form on the unit sphere gives the first identity by polarization. Conversely $E(F(x))=\lambda E(x)+E(f)$ under the two identities. No implication of reachability or necessity for a particular policy follows from this characterization.

A strict contraction already permits a two-period example. Consider $x_t=\operatorname{diag}(0.9,0.5)x_{t-1}+u_t$ with $x_0=(0,0.5)$ and charge $0.01\|u_t\|^2$. Choose $u_1=(0.23,-0.25)$ and $u_2=0$. At period one the savings are $0.03125-0.02645-0.001154=0.003646$. The second local saving is zero, since the controller takes no action. In that period the untreated trajectory costs $0.0078125$ and the controlled trajectory costs $0.0214245$. The total saving is $-0.009966$. The command moved energy to the more slowly decaying coordinate. This example has full information, fixed actions and a known linear transition. Neither estimation, an unstable transition nor nonlinear advection is necessary for the phenomenon.

## Checks on the stored trials

Each valid trajectory yields a record of the first higher paid stage, the incoming field gap, the two free energies, local saving and actual paid cost at that stage. A trajectory with invalid required comparisons is kept with an unavailable witness. We check the strict event on every available path at H500 and count it on the original denominator. Magnitudes on incomplete groups are withheld. For the signed legacy term $r_t$, split its sum into nonnegative terms, negative terms while $d_{t-1}\ge0$, and negative terms while $d_{t-1}<0$. These separate new crossings from inherited deficits and close with the local savings. An initial zero gap counts as weak order. To assess rounding, also record the fraction of witnesses whose negative stage margin exceeds $10^{-9}\max(1,E(z_k),E(b_k))$. This sensitivity cannot alter the original strict event.

For C and the privileged full-field proposal, with and without a veto, the ledger also contains both untreated RK4 stage-work vectors. At the witness their difference satisfies

$$
r_k=d_{k-1}+
(W^{\rm ext}_{z}-W^{\rm ext}_{b})+
(W^{\rm visc}_{z}-W^{\rm visc}_{b})+
(\epsilon_z-\epsilon_b).
$$

The two local advances have no actuator work. The residual includes roundoff and the RK4 time-discretization defect. We give the frequencies of negative external and viscous differences at strict reversal witnesses, their overlap, and their contributions using the original starts as denominator. They compare two states along realized histories. They do not identify an isolated causal effect of changing viscosity or forcing.

The full-horizon weighted work decomposition is distinct. It compares *executed* successors and counts an increment at period $t$ in each of the $H+1-t$ remaining post-step energies. Direct effort is charged once. The two decompositions answer different questions and must not be added.
