"""Check finite joint-margin examples with outward integer rounding only.

This reader needs no data files, array library, research code or network.
Every noninteger endpoint used for certification is a rational number.
"""
from fractions import Fraction as F
import math

UNIT = 10**36
REPORT = 10**8
Q2 = F(62499, 62500)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def divide_up(x, y):
    return -((-x)//y)


class Bounds:
    """Integer endpoints divided by UNIT. Only positive divisors are needed."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        if type(lo) is not int or type(hi) is not int or lo > hi:
            raise ValueError("Not an integer enclosure")
        self.lo, self.hi = lo, hi

    def __add__(self, other):
        y = box(other)
        return Bounds(self.lo+y.lo, self.hi+y.hi)

    __radd__ = __add__

    def __sub__(self, other):
        y = box(other)
        return Bounds(self.lo-y.hi, self.hi-y.lo)

    def __rsub__(self, other):
        return box(other) - self

    def __mul__(self, other):
        y = box(other)
        products = (self.lo*y.lo, self.lo*y.hi, self.hi*y.lo, self.hi*y.hi)
        return Bounds(min(products)//UNIT, divide_up(max(products), UNIT))

    __rmul__ = __mul__

    def __truediv__(self, other):
        y = box(other)
        check(y.lo > 0, "Positive divisor required")
        return Bounds(self.lo*UNIT//(y.hi if self.lo >= 0 else y.lo),
                      divide_up(self.hi*UNIT, y.lo if self.hi >= 0 else y.hi))

    def root(self):
        check(self.lo >= 0, "Nonnegative radicand required")
        a, b = math.isqrt(self.lo*UNIT), math.isqrt(self.hi*UNIT)
        return Bounds(a, b+int(b*b < self.hi*UNIT))

    def square(self):
        y = self*self
        return Bounds(0, y.hi) if self.lo <= 0 <= self.hi else y

    def bracket(self):
        a = self.lo*REPORT//UNIT
        b = divide_up(self.hi*REPORT, UNIT)
        check(0 <= b-a <= 2, "Insufficient precision")
        return a, b


def box(x):
    if isinstance(x, Bounds):
        return x
    if type(x) is int:
        return Bounds(x*UNIT, x*UNIT)
    if isinstance(x, F):
        p, q = x.numerator*UNIT, x.denominator
        return Bounds(p//q, divide_up(p, q))
    raise TypeError("Only exact inputs")


def geometric(H, q2):
    """q2 is the squared Lipschitz factor. Sum of indices 0 through n-1."""
    check(type(H) is int and H >= 2 and 0 < q2 <= 1, "Invalid time or squared factor")
    sums, power = [box(0)], box(1)
    q = box(q2)
    for _ in range(H):
        sums.append(sums[-1] + power)
        power = power*q
    return sums


def single(sums, m, gamma, rho, point):
    """One nonzero command. Optimal over all histories when m=H-1."""
    H = len(sums)-1
    check(2 <= m <= H and 0 <= gamma <= 1 and rho >= 0, "Invalid condition")
    c = (1+box(gamma))*(1+2*box(rho))/2
    g = box(gamma)*(1+2*box(rho))
    N = sums[m]-1
    Q = sums[H]-sums[m] if m < H else box(0)
    A = c.square() + (N/4 if point else (N-g).square()/(4*N))
    P = Q-g if point else Q
    if m == H:
        return (A+P)/A if point else box(1)
    check(Q.lo > 0, "Need distinct positive tail power")
    xi = (P+(P.square()+4*A*Q).root())/(2*A)
    check(xi.lo > 0, "Positive root unresolved")
    return 1 + xi


def endpoint(H, q2, gamma, rho, point):
    """Exact polynomial check at the two proposed rational endpoints."""
    check(H >= 3, "Need at least three decisions")
    hit = single(geometric(H, q2), H-1, gamma, rho, point)
    lo, hi = hit.bracket()
    q, r = F(q2), F(rho)
    c = (1+F(gamma))*(1+2*r)/2
    g = F(gamma)*(1+2*r)
    N = F(H-2) if q == 1 else (q-q**(H-1))/(1-q)
    Q = q**(H-1)
    A = c*c + (N/4 if point else (N-g)**2/(4*N))
    P = Q-g if point else Q
    def residual(t):
        y = F(t, REPORT)-1
        return (A*y-P)*y-Q
    check(lo >= REPORT and residual(lo) <= 0 <= residual(hi), "Failed polynomial check")
    return lo, hi


def schedule(H, m):
    """Finite family at gamma=1 and rho=1/100. Floor the final taper."""
    check(type(m) is type(H) is int and 2 <= m <= H, "Bad length")
    n = m-1
    d = F(25*n*n-4, 25*n*n+4)
    s = F(20*n, 25*n*n+4)
    check(d*d+s*s == 1 and s/(1+d) == F(2, 5*n), "Not a rational rotation")
    j, power = 0, F(1)
    while j < H-m and 2*power > 1:
        j += 1
        power *= d
    T = m+j
    D = (1-d**(T-1))*F(5*n, 2)
    a, b = F(50, 51), F(52, 51)
    G = (1+D*D)/((1-a)**2+D*D)
    if T < H:
        check(j >= 1 and 2*power <= 1 and 2*power > d, "Warmup not minimal")
        check(D >= F(5*n, 4) and 2-(1+d)*power >= a, "Change of phase is too early")
    # Find the least L with G^L n^2 >= H or consume the available periods.
    L, amount = 0, box(n*n)
    while L < H-T and amount.hi < H*UNIT:
        L += 1
        amount = amount*box(G)
    check(L == H-T or amount.lo >= H*UNIT, "Unresolved increase length")
    h = 1-F(1, 4*n)
    check(h**n >= F(3, 4) and F(3, 4)*(1-F(8, 25)) > F(1, 2), "Angle or decay slack")
    return T, L, d, s, D, G, h


def path(H, m, q2=Q2):
    """Bound the cost of the constructive sequence without computing any angles."""
    T, L, d, s, D, G, h = schedule(H, m)
    d, s, D, G, h = map(box, (d, s, D, G, h))
    a, b, k = map(box, (F(50, 51), F(52, 51), F(1, 50)))
    vertical = box(0)
    B2 = peak = box(1)
    field = cost = box(0)
    decay = box(q2)
    weight = box(1)
    min_command = UNIT
    for t in range(1, H+1):
        weight = weight*decay
        if t <= T:
            p = box(1) if t == 1 else 1-d+s*vertical
            vertical = box(0) if t == 1 else s+d*vertical
            check(p.lo > 0 and p.hi <= 2*UNIT, "Initial projection")
            p2 = p.square()
            reference = (1+k*p).square()+F(1, 4)
            actual = (k*p).square()+(vertical-F(1, 2)).square()+k*p2
            gap = 1+vertical.square()
            if t == T:
                check((vertical-D).lo <= 0 <= (vertical-D).hi, "Transverse initialization")
        else:
            if t <= T+L:
                B2 = B2*G
                peak = B2
            else:
                candidate = B2*h.square()
                floor = peak/10**6
                B2 = Bounds(max(candidate.lo, floor.lo), max(candidate.hi, floor.hi))
            p2 = a.square()*B2
            gap = gap+a*b*B2
            check((gap-B2).lo > 0, "Invalid height")
            reference = b.square()*B2
            actual = gap+((b-1).square()-1+k*a.square())*B2
        min_command = min(min_command, (weight*p2).lo)
        field = field+reference*weight
        cost = cost+actual*weight
    min_step = (box(F(51, 100))*Bounds(min_command, min_command)/(4*peak)).lo
    check(min_step > 0, "No strict immediate improvement")
    return T, L, (cost/field).bracket(), min_step


def certified_sum(sums, m, rho):
    """Sufficient condition for the positive-price cumulative equality."""
    H = len(sums)-1
    if not (2 <= m < H and 2*m >= H):
        return False
    G, tail = sums[m], sums[H-m]
    N, c = G-1, 1+2*box(rho)
    if N.lo < c.hi:
        return False
    u = (N-c)/(N+c)
    L = (1+(1+u)*(c-1)).square()+2*box(rho)*u*(1+u)
    threshold = (L-1)/(L+G*u)
    w = (G-tail)/(tail*N)
    return w.lo >= threshold.hi


def certified_point(sums, m, rho, q2):
    """Check the sufficient condition at the lower endpoint of the exact excess."""
    H = len(sums)-1
    if not (2 <= m < H and 2*m >= H):
        return False
    E = single(sums, m, 1, rho, True)-1
    power = box(q2**m)
    rhs = (1+box(1)/E)/E*power*sums[H-m-1]
    return (sums[m-1]/4+F(1, 2)).lo >= rhs.hi


def twice(H):
    """Price-free guarantee for full margin. Minimal lengths by integer arithmetic."""
    check(type(H) is int and H >= 2, "Need at least two steps")
    point = (8*H-7+8)//9
    cumulative = 1 if H == 2 else next(m for m in range((H+1)//2, H+1) if
                                     8*(H-m)*(m-1) <= m*m)
    return point, cumulative


def verify(H=500):
    check(H == 500, "Fixed finite table")
    z = geometric(H, Q2)
    two = (box(H) + box(H*H-4).root())/2
    data = []
    for m in range(2, H+1):
        T, L, (lo, hi), lower = path(H, m)
        row = dict(H=H, m=m, initial=T, expanding=L, lo=lo, hi=hi, minimum_immediate=lower)
        for point, label in ((True,"point"), (False,"sum")):
            x, y = single(z, m, 1, F(1, 100), point).bracket()
            row[label+"_lo"], row[label+"_hi"] = x, y
            if m == H-1:
                check((x, y) == endpoint(H, Q2, 1, F(1, 100), point), "Wrong final length")
        row["sum_certified"] = int(certified_sum(z, m, F(1, 100)))
        row["point_certified"] = int(certified_point(z, m, F(1, 100), Q2))
        data.append(row)
    check(all(r["lo"] > REPORT if r["m"] <= 151 else r["hi"] < REPORT for r in data),
          "Unexpected finite signs")
    check(twice(H) == (444, 445), "Wrong factor-two lengths")
    by = {r["m"]:r for r in data}
    check(by[443]["point_lo"] > 2*REPORT and by[444]["sum_lo"] > 2*REPORT,
          "Positive-price necessity changed")
    check(all(by[m]["sum_certified"] for m in range(265,H)), "Positive-price condition lost")
    check(all(by[m]["point_certified"] for m in range(419,H)), "Pointwise condition lost")
    return two.bracket(), data


if __name__ == "__main__":
    two, data = verify()
    print("Exact two-period factor, zero effort floor, q=1", two, "units of", REPORT)
    print("m, scheduled lower and upper, pointwise and cumulative one-pulse lower bounds")
    for r in data:
        if r["m"] in (2, 4, 8, 16, 28, 50, 100, 150, 151, 152, 250, 444, 499, 500):
            print(r["m"], *(r[k]/REPORT for k in ("lo","hi","point_lo","sum_lo")))
    print("Exact factor-two lengths, pointwise and cumulative", twice(500))
    print("Checked",len(data),"schedules with positive immediate savings")
