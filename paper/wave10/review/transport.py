"""Exact rational checks of the finite-horizon contraction bound. No imports outside Python."""
from fractions import Fraction as F


def check(condition, reason):
    if not condition:
        raise ArithmeticError(reason)


def factor(h):
    if not isinstance(h, int) or h < 1:
        raise ValueError("A positive integer horizon is required")
    return F((h + 1)**2, 4*h)


def weights(h, first):
    """w for the incoming state, shifted w for the next state, and the multiplier."""
    lam = h + 1 if first else 2*h
    for k in range(1, h+1):
        w = k * factor(h) if first else F((h+1)*k, k+1)
        after = F(h*(k-1), k)
        yield k, w, after, lam


def verify_steps(h, first):
    counts = 0
    for k, w, after, lam in weights(h, first):
        # 2x2 form on a component of the trial and actual successors.
        c = lam - 1 - after
        det = w*c - F(lam*lam, 4)
        check(w > 0 and c >= 0 and det >= 0, "Indefinite comparison")
        check(det == (0 if first else F(h-k, k+1)), "Unexpected residual")
        counts += 1
    return counts


def cyclic(h, eps, rho=None):
    """Unscaled first free successor (1, 1/h, 0,...); unit actuator (f-s)/sqrt(2).
    After one rotation the occupied slow coordinates are orthogonal to the input
    until after the last step. v is the command divided by sqrt(2).
    """
    eps = F(eps)
    price = eps if rho is None else F(rho)
    if not (0 <= eps < 1 and price >= 0):
        raise ValueError("Invalid rate or penalty")
    q = 1 - eps
    fast, remaining = F(1), F(0)
    ref_fast, ref_slow = F(1), F(1, h*h)
    total, ref = F(0), F(0)
    for i in range(h):
        slow = F(1, h) if not i else F(0)
        v = (slow-fast)/(2+4*price)
        xf, xs = fast+v, slow-v
        local = fast**2 + slow**2 - xf**2 - xs**2 - 4*price*v**2
        check(local == (2+4*price)*v**2, "Incorrect greedy action")
        if h > 1 and eps > 0:
            check(local > 0, "Expected strict one-step gain")
        remaining += xs**2
        total += xf**2 + remaining + 4*price*v**2
        fast = eps*xf
        remaining *= q*q
        ref += ref_fast + ref_slow
        ref_fast *= eps*eps
        ref_slow *= q*q
    return total / ref


def rounded(value, up=False, digits=10):
    scale = 10**digits
    n = -((-value*scale)//1) if up else value*scale//1
    return f"{n//scale}.{n%scale:0{digits}d}"


def verify():
    cases = []
    count = 0
    for h in [*range(1,65), 100, 250, 500, 1000]:
        count += verify_steps(h, True) + verify_steps(h, False)
    for h in (1, 2, 3, 4, 8, 20, 50, 100, 500):
        sup = factor(h)
        check(cyclic(h, 0) == sup, "Limit ratio changed")
        eps = F(1, 10**7)
        value = cyclic(h, eps)
        check(sup * F(9999, 10000) < value <= sup, "Near-extremal example changed")
        cases.append(dict(horizon=h, sharp=str(sup),
                          cyclic_ratio=[rounded(value), rounded(value,True)]))
    return dict(form_checks=count, epsilon="1/10000000", price="1/10000000", cases=cases)


if __name__ == "__main__":
    result = verify()
    print("Positive semidefinite forms", result["form_checks"])
    for r in result["cases"]:
        print(r["horizon"], r["sharp"], *r["cyclic_ratio"])
