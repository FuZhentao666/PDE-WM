"""Check fixed rotating systems by integer time stepping. No third-party packages."""
from fractions import Fraction as F
from math import lcm

Q = (F(3,4), F(24,25), F(99,100), F(499,500), F(62499,62500))
PRICE = F(1,100)
REPORT = 10**8
HORIZONS = (1, 20, 50, 100, 200, 500, 1000)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def parameters(q2, price=PRICE):
    """An imaginary coordinate stands for its coefficient times sqrt(h2)."""
    q2, price = F(q2), F(price)
    need(0 < q2 < 1 and price >= 0, "Invalid contraction or price")
    b = 2*price
    t = 1/(1-q2)
    ratio = 1+q2*t/(1+b*(1+q2))
    g = (1+b)/(1+b*(1-q2**2))
    norm = t*(2*g-1)
    h2 = norm-g*g
    # The two coordinates of the stationary gap are (g,1) in this basis.
    r = 1-g/norm
    s = 1/norm
    z1, z2 = b+g, -1/(ratio-1)
    x1, x2 = b, z2-1
    need(h2 > 0 and r*r+s*s*h2 == q2 and g >= 1, "Bad rotation")
    need((1-r)*g+h2*s == 1 and (1-r)-s*g == 0, "Wrong fixed point")
    need(ratio*z1-x1 == t and ratio*z2-x2 == 0, "Square term is not tight")
    need(ratio*(z1*z1+h2*z2*z2) == x1*x1+h2*x2*x2+b, "Stationary ratio")
    return dict(r=r, s=s, g=g, h2=h2, z1=z1, z2=z2, x1=x1, x2=x2,
                ratio=ratio, q2=q2, b=b)


def pair(n, d, scale=REPORT):
    need(d > 0, "Zero denominator")
    return (n*scale//d, -((-n*scale)//d))


def trajectory(p, start, H=500):
    """Two simultaneous exact trajectories. Never round a reported crossing time."""
    need(start in ("controlled", "untreated"), "Unknown equilibrium")
    z, w = (p["z1"], p["z2"])
    h2, r, s, b = [p[k] for k in ("h2", "r", "s", "b")]
    f, m = (1-r)*z+h2*s*w, (1-r)*w-s*z
    k = 1/(1+b)
    rows = ((r, -s*h2, f), (s, r, m), (k*r, -k*s*h2, k*f))
    base = lcm(*(a.denominator for row in rows for a in row))
    A, B, K = (tuple(int(v*base) for v in line) for line in rows)
    price = lcm(h2.denominator, b.denominator)
    weight, charge = int(h2*price), int(b*price)
    a, d = (z, w) if start == "untreated" else (p["x1"], p["x2"])
    unit = lcm(a.denominator, d.denominator)
    x = u = int(a*unit)
    y = v = int(d*unit)
    actual = untreated = 0
    first, crossings, points, earlier = -1, [], {}, None
    for i in range(1, H+1):
        def dot(row, a, b):
            return row[0]*a+row[1]*b+row[2]*unit
        act = dot(K, x, y)
        x, y = dot(A, x, y)-act, dot(B, x, y)
        u, v = dot(A, u, v), dot(B, u, v)
        unit *= base
        need(act > 0 and (x+act)*b.denominator == (b.denominator+b.numerator)*act,
             "Lost the unique strictly favorable first action")
        if start == "controlled":
            need(act == unit, "Controlled equilibrium not maintained")
        else:
            need(u*z.denominator == z.numerator*unit and v*w.denominator == w.numerator*unit,
                 "Untreated equilibrium moved")
        actual = actual*base*base+price*x*x+weight*y*y+charge*act*act
        untreated = untreated*base*base+price*u*u+weight*v*v
        need(actual*p["ratio"].denominator <= untreated*p["ratio"].numerator,
             "Uniform guarantee failed")
        loss = actual > untreated
        if loss and first < 0:
            first = i
        if earlier is not None and earlier != loss:
            crossings.append(i)
        earlier = loss
        if i in HORIZONS:
            points[i] = pair(actual, untreated)
    if start == "controlled" and H >= 1000:
        # Every stage after the checked horizon must cost more. Bound the
        # decaying oscillation by the radial gap through 2*sinh(a) >= 2*a.
        gap2 = p["g"]**2+h2
        zero2 = z*z+h2*w*w
        need((p["ratio"]-1)*zero2 >= gap2 and
             ((H+1)*(1-p["q2"]))**2*gap2 > 4*zero2, "Missing strict tail")
        need(first > 1 and crossings == [first], "Cumulative loss recrossed")
    return dict(first_loss=first, sign_changes=crossings, ratios=points)


def windows(p, limit=1024):
    """At the controlled equilibrium each decision has the same free continuations."""
    r, s, g, h2, q = [p[k] for k in ("r", "s", "g", "h2", "q2")]
    z, w, b = p["z1"], p["z2"], p["b"]
    # B_j = <Z, A^j e_1>. The two eigenvalues satisfy v^2-2rv+q^2=0.
    B1 = z*r+h2*w*s
    den = lcm(*(e.denominator for e in (b, z, g, B1)), 2)
    step = lcm(r.denominator, q.denominator)
    ar, aq = int(2*r*step), int(q*step)
    prev, cur = int(z*den), int(B1*den)*step
    total, derivative = int((1+b)*den/2), 0
    gaps = [int((g-F(1,2))*den), int(g*den)]
    answers = {}
    for j in range(1, limit+1):
        gaps = [aq*h for h in gaps]
        gain, change = cur-gaps[0], cur-gaps[1]
        total, derivative = total*step+gain, derivative*step+change
        for name, test in (("separate", gain <= 0), ("cumulative", total <= 0),
                           ("separate_min", change < 0), ("cumulative_min", derivative < 0)):
            if test and name not in answers:
                answers[name] = j
        if len(answers) == 4:
            return answers
        prev, cur = cur, ar*cur-aq*step*prev
    raise ValueError("Increase the limit to certify all first sign changes")


def check():
    out = []
    for q in Q:
        p = parameters(q)
        row = dict(q_squared=str(q), limit=pair(p["ratio"].numerator, p["ratio"].denominator),
                   **windows(p))
        for key in ("controlled", "untreated"):
            row[key] = trajectory(p, key, 1000 if key == "controlled" else 500)
        out.append(row)
    need((out[1]["separate"], out[1]["cumulative"]) == (5, 9), "Short finite boundary changed")
    need((out[-1]["separate"], out[-1]["cumulative"]) == (267, 483), "Near-unit boundary changed")
    need([r["controlled"]["first_loss"] for r in out] == [6, 14, 29, 64, 710], "First loss changed")
    return out


if __name__ == "__main__":
    for data in check():
        print(data)
