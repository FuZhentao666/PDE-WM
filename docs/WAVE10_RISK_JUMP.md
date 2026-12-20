# A sign test before the first forcing rotation

At decision one take the full bounded C proposal once and compare it to zero. Both paths continue without control. At the first switch after 7 to 12 completed periods, compare two replacement drives. Both receive the same new amplitude. One uses the actual new phases and the other retains the previous directions. A separate control halves both replacement amplitudes. All four scenarios share the two pulse histories up to the event.

Let $\delta$ be the pulse state minus the zero state just before the switch. For channel $j$ let $F_{jc},F_{js}$ be the unit forcing fields, with the actual directional gain, and let $r_j=(\cos\phi_j,\sin\phi_j)$. Write
$w_j=(\langle\delta,F_{jc}\rangle,\langle\delta,F_{js}\rangle)$,
$c_j=w_j\cdot r_j$ and $d_j=w_j\cdot(-\sin\phi_j,\cos\phi_j)$ in the spatial-mean inner product.

For $E(x)=\frac12\langle x,x\rangle$ let $g$ be the instantaneous derivative of the pulse energy minus zero energy. The viscous and transport terms are identical between scenarios at that moment and the action fee is in the past. For new amplitude $b$,

$$g_{\rm jump}-g_{\rm held}=b\sum_j[c_j(\cos\theta_j-1)+d_j\sin\theta_j].$$

The phase change is a random sign times a uniform angle in $[0.6\pi,1.4\pi]$. Its mean sine is zero and its mean cosine is $\kappa=-\sin(0.4\pi)/(0.4\pi)$. Under continuous independent uniform draws the conditional expectation given the pre-switch fields and phases is $1.05(\kappa-1)\sum_j c_j$. The expectation alone gives no guaranteed sign.

## Sufficient condition

With $a=0.4\pi$ let $l_j,u_j$ be the ordered values of $-2c_j$ and $-(1+\cos a)c_j$. The normalized contrast is between $\sum_j(l_j-|d_j|\sin a)$ and $\sum_j(u_j+|d_j|\sin a)$. Multiply the endpoints by both positive amplitude limits and take the outer interval. A strict sign holds over every supported rotation if that interval excludes zero. Coefficient errors bounded by $\epsilon_j$ in Euclidean norm require expanding each end by $2 b_{\max}\sum_j\epsilon_j$. The [implementation](../pde_wm/wave10_risk_jump.py) allows for single-precision rounding of the angular and amplitude draws, checks their supports and independently evaluates the four full right-hand sides.

This statement concerns the projected continuous-time ODE at specified switch states. One needs privileged paired fields and knowledge of the previous drive direction. A proxy substituting the unpropagated integrated actuator impulse has no such guarantee. Zero action gives no strict decision. Holding the entire original drive fixed from the beginning or changing its initial amplitude alters the comparison.

## Checks

Run the [driver](../scripts/run_wave10_risk.py) with jumptrial, jump and jumpfine. Count missing and undecided cases. Any wrong sign on a certified valid start fails the implementation test. Compare the instantaneous direction with integrated charge differences over the next 1, 2, 4 and 8 steps. The forcing holds for at least 9 periods after the first switch. The instantaneous claim makes no prediction of certain finite-interval or full-horizon performance. Report both resolutions on the same starts. These are development panels. See [tests](../tests/test_wave10_risk_jump.py).
