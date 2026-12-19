"""Enclose critical-window coefficients with integer and rational polynomial bounds."""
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


def curve_time_upper(c, beta, length=F(1), panels=2048):
    """Chord upper bound for the explicit feasible family in the separate-charge rule."""
    if min(c,beta,length,panels) <= 0:
        raise ValueError("Positive parameters required")
    endpoint = F(1414213562374,10**12)
    if endpoint**2 <= 2:
        raise ArithmeticError("Endpoint fails to cover the square root")
    step = (endpoint-1)/panels
    # Integrate n=3*x^2-2 and n*D exactly on each piece, where
    # D = beta^2*x^2*(2-x^2)^2+(c/length^2)*x^4*(x^2-1).
    b, p = beta**2, c/length**2
    coeffs = product([-2,0,3], [0,0,4*b,0,-4*b-p,0,b+p])
    left = F(1)
    old = area(coeffs,left)
    total = 0
    for j in range(1,panels+1):
        right = 1+j*step
        new = area(coeffs,right)
        dmin = b*(right*max(0,2-right**2))**2+p*left**4*(left**2-1)
        dmax = b*max((left*(2-left**2))**2,(right*(2-right**2))**2)+p*right**4*(right**2-1)
        if dmin<=0:
            raise ArithmeticError("Refine the mesh")
        mass = right**3-left**3-2*step
        total += ceil(GRID*((dmin+dmax)*mass-(new-old))/(dmin*dmax))
        left,old = right,new
    return c/beta+c*beta*F(total,GRID)


def separate_time_lower(c, beta, length=F(1), panels=1024):
    """Optimize a three-inequality bound and integrate below the comparison time."""
    if min(c, beta, length, panels) <= 0:
        raise ValueError("Positive parameters required")
    end = F(1414213562, 10**9)
    if end**2 >= 2:
        raise ArithmeticError("Lower endpoint overshoots the square root")
    numerator = [-4,0,6,4]
    pure = product([0,0,4*beta**2],[2,0,-1],[2,0,-1])
    mixed = product([0,0,c/length**2],[-1,0,1],[2,1],[2,1])
    denominator = [p+q for p,q in zip(pure,mixed,strict=True)]
    weighted = product(numerator,denominator)
    left = area(numerator,1),area(weighted,1)
    total = 0
    for j in range(1,panels+1):
        z = 1+(end-1)*j/panels
        right = area(numerator,z),area(weighted,z)
        quotient = (right[0]-left[0])**2/(right[1]-left[1])
        total += (quotient.numerator*GRID)//quotient.denominator
        left = right
    return c/beta+c*beta*F(total,GRID)


SEPARATE = ((1,1,1,2,77575,80043), (1,1,1,1,53735,56188),
            (1,1,2,1,26232,27226), (25,26,1,2,75092,77444),
            (25,26,1,1,52428,54813), (25,26,2,1,25883,26878))


def pointwise():
    for n,d,x,y,lo,hi in SEPARATE:
        beta,length = F(n,d),F(x,y)
        earlier = curve_time_upper(F(lo,100000),beta,length)
        later = separate_time_lower(F(hi,100000),beta,length,panels=1024)
        if not earlier < 1 < later:
            raise ArithmeticError("Separate inspections are not bracketed")
        yield (n,d,x,y,lo,hi,earlier,later)


# The two rows are coefficients of squared norms in the order q_0,...,q_24,v,Z.
# Every integer in these four tuples represents a rational with denominator 10^9.
AFFINE_STEPS = (5, 65, 315738146, 67602489, 95895918, 56343960, 51041475,
                42469960, 44489938, 48187866, 42651952, 32174130, 31246125,
                19307856, 75, 17, 7, 3, 1, 0, -2, -8, -179899674, -615940748)
AFFINE_TESTS = (0, 1, 9116876, 15427340, 17751992, 19777037, 21167954,
                22337704, 23403743, 24489337, 25908092, 27224865, 28220387,
                29143001, 29710439, 29982619, 30252633, 30722563, 31231701,
                32504345, 32757009, 38111515, 31264255, 51805309)
AFFINE_SQUARES = (
    (-1543733286, -33, 589065055, 192961329, 42042012, 23833564, 12697245,
     6506276, 3662588, -1643197, 37315868, 46994071, 26602339, 35369133,
     37111712, 29871130, 29633503, 51573983, 55876995, 139670373, 27729426,
     587647423, -517014625, 3291548158, -4882795901, -4794361, -213216712),
    (488211626, 5, 138248638, 163615237, 69457078, 64550109, 45498351,
     39583159, 36790550, 39164685, 38703554, 32012463, 27025530, 21657593,
     8462971, 242203, 240247, 418112, 452994, 1132301, 224799, 4764024,
     -80241021, -309743968, -299963337, 591389194, -674194802))


def affine_residual():
    """Expand g-|Z|^2/2 plus a sum of nonnegative expressions on the stationary grid."""
    from collections import defaultdict

    n = 24
    v, z = n+1, n+2
    if len(AFFINE_STEPS) != n or len(AFFINE_TESTS) != n or min(AFFINE_TESTS) < 0:
        raise ArithmeticError("Invalid comparison weights")
    a, b = F(397689285, SCALE), F(17746925163, SCALE)
    out = defaultdict(F)

    def add(i, j, value):
        # Use <q_i,q_j> = <q_0,q_|j-i|>, unit length and <q_0,v> = 0.
        i, j = sorted((i, j))
        if j <= n:
            i, j = 0, j-i
        if (i, j) != (0, v):
            out[i, j] += value

    out["g"] = 1-a
    add(z, z, -F(1, 2))
    add(v, z, 2*a)
    add(v, v, -a+b/n**2)
    add(0, 0, -2*b)
    add(0, 1, 2*b)
    for j, (raw, weight) in enumerate(zip(AFFINE_STEPS, AFFINE_TESTS, strict=True)):
        e, t = F(raw, SCALE), F(weight, SCALE)
        # Lipschitz trapezoid error for the integral of <v,q> over one cell.
        add(v, v, abs(e)/(4*n))
        add(0, j, -n*e)
        add(0, j+1, n*e)
        add(v, j, -e/2)
        add(v, j+1, -e/2)
        # Separate charge on this cell.
        out["g"] -= t
        add(z, j, 2*n*t)
        add(z, j+1, -2*n*t)
    for row in AFFINE_SQUARES:
        if len(row) != n+3:
            raise ArithmeticError("Invalid square")
        for i, x in enumerate(row):
            for j, y in enumerate(row):
                add(i, j, F(x*y, SCALE**2))
    return dict(out)


def affine_gap():
    """The affine pointwise upper and a nonexpansive example at alpha=1, A=1/2."""
    # At nonnegative objective |Z| <= 8, g <= 32 and |v| <= 16.
    terms = affine_residual()
    bounds = [1]*25+[16, 8]
    base = terms.pop((0, 0))
    remainder = 32*abs(terms.pop("g"))+sum(
        abs(r)*bounds[i]*bounds[j] for (i,j),r in terms.items())
    k, u2 = F(26, 5), F(33, 5)
    example = 2*k-(k*k/u2+(k*k+u2)**2/(4*k*k))/2
    if not base+remainder < F(31, 10) < F(78, 25) < example:
        raise ArithmeticError("Affine separation certificate failed")
    return base, remainder, example


if __name__ == "__main__":
    affine_gap()
    list(pointwise())
    for target, beta, threshold in ((F(9,16), F(1), F(1000013, 10**6)),
                                    (F(549,1000), F(25,26), F(100036, 10**5))):
        if last_charge(target, beta) <= threshold:
            raise ArithmeticError("Missing strict improvement for the final charge")
    for row in rows():
        print(*row.values())
