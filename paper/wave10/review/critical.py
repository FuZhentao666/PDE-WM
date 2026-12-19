"""Enclose the critical cumulative-window coefficient using integer polynomial bounds."""
from fractions import Fraction as F
from math import ceil

SCALE = 10**9
GRID = 10**29
DEPTH = 72
LENGTHS = (F(1,10), F(1,4), F(1,2), F(3,4), F(1), F(5,4), F(3,2), F(2), F(3), F(4), F(8), F(10))
BETAS = (F(1), F(25,26), F(1,2), F(5,3))


def integral(a):
    """Integrate 2/(a+(4-a)v^2) on [0,1] using dyadic panels and rational bounds."""
    if a <= 0:
        raise ValueError("Positive parameter required")
    if a == 4:
        return F(1,2), F(1,2)
    p, q = a.numerator, a.denominator
    lo = hi = 0
    panels = [(1, 2)]
    while panels:
        j, n = panels.pop()
        # v=(j+x)/n, -1<=x<=1. Denominator after multiplication by q n^2.
        d = 4*q-p
        A, B, C = p*n*n+d*j*j, 2*d*j, d
        if 2*(abs(B)+abs(C)) > A:
            panels.extend(((2*j-1, 2*n), (2*j+1, 2*n)))
            continue
        # Coefficients of A/(A+B x+C x^2), rounded down in units of 1/GRID.
        # The coefficient error stays below 2 units by induction.
        older, old = 0, GRID
        mean = GRID
        for k in range(1, 2*DEPTH+1):
            old, older = (-B*old-C*older)//A, old
            if k % 2 == 0:
                mean += old//(k+1)
        # The omitted degrees only occur in powers above DEPTH of -(Bx+Cx^2)/A.
        # The absolute sum of their coefficients is at most 2^-DEPTH.
        err = 3*DEPTH+ceil(F(GRID, 2**DEPTH))
        lo += 4*q*n*(mean-err)//A
        hi -= (-4*q*n*(mean+err))//A
    return F(lo, GRID), F(hi, GRID)


def lifetime(c, length, beta):
    if c == 0:
        return F(0), F(0)
    lo, hi = integral(4*c/(beta*length)**2)
    return c*(1+lo)/beta, c*(1+hi)/beta


def enclose(length, beta):
    l, r = 0, ceil(beta*SCALE)
    while r-l > 1:
        mid = (l+r)//2
        lo, hi = lifetime(F(mid, SCALE), length, beta)
        if hi < 1:
            l = mid
        elif lo > 1:
            r = mid
        elif lo == hi == 1:
            return mid, mid
        else:
            raise ArithmeticError("Increase the precision of the integration")
    if lifetime(F(l, SCALE), length, beta)[1] >= 1 or lifetime(F(r, SCALE), length, beta)[0] <= 1:
        raise ArithmeticError("Strict signs required")
    return l, r


def rows():
    for beta in BETAS:
        for length in LENGTHS:
            l, r = enclose(length, beta)
            yield dict(beta_num=beta.numerator, beta_den=beta.denominator,
                       length_num=length.numerator, length_den=length.denominator,
                       lo_e9=l, hi_e9=r)


def product(*polys):
    out = [1]
    for p in polys:
        result = [0]*(len(out)+len(p)-1)
        for j, v in enumerate(out):
            for k, w in enumerate(p):
                result[j+k] += v*w
        out = result
    return out


def area(poly, x):
    v = 0
    for i in range(len(poly)-1, -1, -1):
        v = (v+F(poly[i], i+1))*x
    return v


def last_charge(c, beta, length=F(1), panels=256):
    """Lower bound for the comparison time with the last charge checked separately."""
    a = 4*c/(length*beta)**2
    g, h, j = [4,4], [2,4,1], [2,0,-1]
    numer = product([0, 2], g, g)
    pure, mixed = product(j,j,g,g), product([-a,0,a], h,h)
    weighted = product(numer, [x+y for x,y in zip(pure, mixed)])
    endpoint = F(1414213562, 10**9)
    if endpoint**2 >= 2:
        raise ArithmeticError("Endpoint above the square root")
    prev = area(numer, 1), area(weighted, 1)
    total = 0
    for i in range(1, panels+1):
        z = 1+(endpoint-1)*i/panels
        right = area(numer, z), area(weighted, z)
        term = (right[0]-prev[0])**2/(right[1]-prev[1])
        total += (term.numerator*GRID)//term.denominator
        prev = right
    return c/beta*(1+F(total,GRID))


if __name__ == "__main__":
    for target, beta, threshold in ((F(9,16), F(1), F(1000013, 10**6)),
                                    (F(549,1000), F(25,26), F(100036, 10**5))):
        if last_charge(target, beta) <= threshold:
            raise ArithmeticError("Missing strict improvement for the final charge")
    for row in rows():
        print(*row.values())
