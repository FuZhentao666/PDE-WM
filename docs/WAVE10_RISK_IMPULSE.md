# Independent CPU replay of one vorticity impulse

[Standalone script](../paper/wave10/review/risk_impulse.py) · [Synthetic and analytic checks](../tests/test_wave10_risk_impulse.py)

The program compares a fixed command at the first decision with inaction. Both branches use zero thereafter. They share the supplied incoming field and actual drive. The program imports only NumPy, SciPy and the Python standard library. The study computes the advective derivative with PyTorch. This replay differentiates the vorticity flux with SciPy FFTs on CPU in double precision. No observed successor or archived cost enters the dynamics. This is an offline numerical comparison with a supplied exogenous sequence. It neither learns a controller nor tests a new fit.

## Inputs and execution

Use a new output directory and one physics setting per invocation. On a Linux CPU run

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -I paper/wave10/review/risk_impulse.py input.npz --out checked
~~~

Use `np.savez` with the exact named arrays below. No object arrays or pickle are needed. $N$ is the number of assigned starts, $H$ the supplied continuation length, $g$ the product grid width and $K$ the retained coordinate cutoff.

| Key | Shape and dtype | Meaning |
| --- | --- | --- |
| initial | $(N,43,22)$ complex128 or $(N,g,g/2+1)$ complex128 | Projected incoming vorticity |
| jets | $(8,43,22)$ complex128 or $(8,g,g/2+1)$ complex128 | Actuator curl fields in command order |
| controls | $(N,8)$ float64 | One actual pulse per start, already scaled and bounded |
| drive | $(N,H,4)$ float64 | Real coefficients after all amplitude and persistence interventions |
| grid, cutoff, substeps | Integer scalars | Even $g>3K$, $K\ge4$, RK4 steps per physical period |
| dt, reynolds, transport | Numeric scalars | Time **per substep**, effective Reynolds number and multiplier on advection |
| reference | Optional $(N,H,7)$ or $(N,H,3)$ float64 | Held aside until replay, used only for comparison |

Fourier series use the forward-normalized real FFT with horizontal frequency nonnegative. Compact arrays order vertical frequencies as $0,\ldots,k,-k,\ldots,-1$ with horizontal frequencies $0,\ldots,k$, $k\le K$. Embedded arrays must already have zero mean and no unresolved modes. For drive coordinates $(a,b,c,d)$ the physical source is $-4a\cos(4y)+4b\sin(4y)-2c\cos(4x)+2d\sin(4x)$.

For [the triangular replay](../pde_wm/wave10_risk_tree.py), set controls to the executed command at decision one. The seven columns equal `paired[:H,0].transpose(1,0,2)` in NumPy. For [the branch panels](../pde_wm/wave10_risk_panels.py), use the **proposed** command times its exact fraction. The three columns are alignment, perturbation square and controlled successor energy from the associated menu slot. Both references exclude effort. The supplied field must be the state at the pulse and the drive must start at the same decision. A prefix of 16 decisions is sufficient for the derivative checks. A shorter supplied horizon shortens the list of endpoints. The program cannot infer the seed, intended physical scenario or command provenance, so bind these arrays by digest to the originating assignment.

## Quantities checked

Let $z$ be an untreated successor, $w$ its pulse counterpart and $d=w-z$. In the real spatial mean inner product the project field cost is $E(z)=\langle z,z\rangle/2$. We report

$$E(w)-E(z)=A+Q,\quad A=\langle z,d\rangle,\quad Q=\langle d,d\rangle/2.$$

The low part uses $k_x^2+k_y^2\le16$, and the high part is the complement. The load projection $\langle d,F\rangle$ uses the successor only. Integrated drive work uses all RK4 stages. The action fee $0.01\|u\|^2/8$ enters only the first decision. A window of length $m$ has savings equal to the negative of the sum of $A+Q$ through $m$ plus the fee inside that negation. The supplied tail stops at $H$. Only a record reaching the intended plant deadline measures the full remaining excess.

### Discrete work

For $\dot z=B(z)+Lz+F$ and $\dot w=B(w)+Lw+F+C$, advection is $B$, viscosity is $L$, and $C$ is the actuator force. The stage contribution to the alignment rate from common forcing is $\langle d,F\rangle$. Command, viscosity and transport contribute $\langle z,C\rangle$, $2\langle d,Lz\rangle$ and $\langle d,B(z)\rangle+\langle z,B(w)-B(z)\rangle$. The $Q$ rate pairs $d$ with $C$, $Ld$ and $B(w)-B(z)$, with no common drive. The two transport contributions cancel in the total cost gap for dealiased incompressible flow. They can be large individually.

With step $h$, RK4 slopes $a,b,c,e$ and increment $v$, the exact defect relative to the four weighted stage rates for $E$ is

$$R=E(v)-\frac{h^2}{6}\big(\langle a,b\rangle+\langle b,c\rangle+\langle c,e\rangle\big).$$

It follows by expanding $E(x+v)$ and subtracting each stage-state pairing. Compute it directly for the two fields and their difference. The alignment defect is $R_w-R_z-R_d$. Summing defects and work within each period closes each channel separately. To explain **cumulative** overrun at $m$, weight work from period $j$ by $m-j+1$ before adding the one-time fee. This identity describes the calculated trajectory. It gives no causal estimate for removing the drive.

### Tangent and adjoint

Derivatives are evaluated at zero first action in the direction $u/\|u\|$, using the first actuator as a diagnostic direction when $u=0$. For $B(x)=-\gamma P\nabla\cdot(x Vx)$ the projected derivative uses the flux $d Vx+x Vd$. Its transpose on a retained covector $p$ is $\gamma P[(Vx)\cdot\nabla p+V^*(x\nabla p)]$. Each RK substep uses an analytical tangent. The reverse pass regenerates the unforced-by-control RK stages one period at a time and uses the discrete transpose, summing eight actuator components over the first physical period. Each scored successor adds its own adjoint source. The effort derivative at zero is zero. Central differences at $10^{-4}$ and half that step are combined by fourth-order Richardson extrapolation. The ambient derivative measures a local change at zero, independent of the finite-pulse loss and any threshold selector.

## Outputs and failure handling

- `periods.csv` records field charges, alignment and energy by frequency, finite amplification, stage-integrated work and defects, closure errors and directional responses. Ratios with zero first displacement are blank.
- `windows.csv` reports savings, supplied tail, weighted work, tangent and adjoint, all eight gradient coordinates, finite differences and the remainder after removing the linear term and exact fee. The listed lengths are the distinct values of $\min(m,H)$ for $m=1,2,4,8,16$.
- `response.npz` holds the pair columns, work channels, directions, derivatives and gradients in start order. Beyond 16 periods field accounting continues without extra derivative branches.
- `summary.json` binds the source, inputs and outputs by SHA-256. It gives per-check tolerances, largest errors and indices. Comparisons use $|a-b|\le a_{tol}+r_{tol}|b|$. A malformed input, invalid integration or failed comparison produces a nonzero exit. Keep the failure summary and any produced tables. A complete record without reference columns checks identities and derivatives only.

Run `python -m pytest -q tests/test_wave10_risk_impulse.py` to check synthetic nonlinear flows, an analytically solvable shear, corrupted references, zero controls, a shorter endpoint, and the isolated CLI. The unit tests also compare the two independent forms on the same generated arrays. Agreement on a finite grid does not imply convergence of the physical flow or reliable long-horizon prediction.
