"""Exact certificates for comparing the two middle critical-window constants.

Use python -I -S ordering.py. No optimization package or floating-point math.
The proof specifies the degrees, distance kernel and error bounds used here.
"""

from fractions import Fraction as F
from math import comb, factorial


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def bernstein(fn, left, right, degree):
    """Bernstein coefficients using forward interpolation on [left,right]."""
    n = degree
    y = [fn(F(left)+F(right-left)*i/n) for i in range(n+1)]
    powers, basis = [F(0)]*(n+1), [F(1)]
    for k in range(n+1):
        # basis is the polynomial binomial(n*x,k) in the unit coordinate x.
        for j, c in enumerate(basis):
            powers[j] += y[0]*c
        y = [b-a for a, b in zip(y, y[1:])]
        basis = [(n*b-k*a)/(k+1) for a, b in zip(basis+[0], [0]+basis)]
    return [sum(powers[i]*comb(k,i)/comb(n,i) for i in range(k+1))
            for k in range(n+1)]


def positive(fn, left, right, degree, depth=10, *, allow_left=True):
    """Strict positivity, with an optional zero at the left endpoint."""
    c = bernstein(fn, left, right, degree)
    if min(c) >= 0 and c[-1] > 0 and (allow_left or c[0] > 0):
        return
    require(depth > 0, f"Polynomial sign on [{left}, {right}]")
    mid = (F(left)+right)/2
    positive(fn, left, mid, degree, depth-1, allow_left=allow_left)
    positive(fn, mid, right, degree, depth-1, allow_left=False)


def short_upper(eta):
    return (2-F(2507,2000)*eta)**2-eta**2/4


class Primitive:
    """Twice integrated autocorrelation of one piecewise constant pulse."""

    def __init__(self, taps, norm):
        self.taps = taps
        self.mass = F(sum(taps)**2, norm)
        # Pulse heights 10*taps/sqrt(norm), spacing 1/10.
        self.r = [F(10*sum(a*b for a,b in zip(taps,taps[i:])), norm)
                  for i in range(len(taps)+1)]
        self.base = [(F(0), F(0))]
        for i in range(len(taps)):
            self.base.append(self.eval(i,F(1,10)))
        require(2*self.base[-1][1] == self.mass, "Mass")

    def eval(self, i, h):
        d, p = self.base[i]
        a = self.r[i]
        b = 10*(self.r[i+1]-a) if i+1 < len(self.r) else 0
        return d+p*h+a*h*h/2+b*h**3/6, p+a*h+b*h*h/2

    def __call__(self, t):
        i = min(len(self.taps), int(10*t))
        return self.eval(i, t-F(i,10))


def kernel(data):
    """Return constants and both end profiles for T>=10."""
    require(len(data) == 5 and all(len(row) == 46 for row in data), "Tap count")
    norm = F(sum(sum(row)**2 for row in data), 4)
    require(norm > 0, "Degenerate kernel")
    c, e = F(3,4), -F(3,50)
    pulses = [(F(j,10), Primitive(row,norm)) for j,row in enumerate(data,2)]
    # Sum of the full squared norms is T + L.
    L = sum((j/2-5)*p.mass/2+p(5)[0] for j,p in pulses)
    U = sum(p.r[0] for _,p in pulses)
    cross = sum(p.r[int(10*j)] for j,p in pulses)
    D = sum(p(j)[0] for j,p in pulses)
    P = sum(p(j)[1] for j,p in pulses)
    Q = 4*L-2*D+(c+e)*P
    C = 2*D+(c*c+e*e)*U-2*c*e*cross

    def profiles(t):
        forward = reverse = F(0)
        for j,p in pulses:
            d, v = p(t)
            f, w = p(j+t)
            a, b = p(j)
            forward += d+f-a+c*v+e*(b-w)
            reverse += d+f-a+c*(b-w)+e*v
        return forward, reverse

    return (L,U,cross,D,P,Q,C), profiles


def small(data):
    constants, profiles = kernel(data)
    L,U,cross,D,P,Q,C = constants
    require(L > 0 and Q > 0 and C > 0, "Kernel signs")
    require(P+U/4+F(3,50)*cross > 4 and F(9,40)*U >= Q, "Initial charge")
    for k in range(46):
        a,b = F(k,10),F(k+1,10)
        positive(lambda t: profiles(t)[0]-(4+Q/10)*t, a,b,3, allow_left=(k==0))
        positive(lambda t: 4*t-profiles(t)[1], a,b,3, allow_left=(k==0))

    def eta(r):
        return r*(1-F(9,20)*r)*(1-F(73,100)*r)

    def gap(r):
        z = 1-F(73,100)*r
        return (z*z*(4+(4*L-C)*r) + 2*z*(1-z)*(4+Q*r)
                - (1+L*r)*short_upper(eta(r)))

    require(F(1,12) < eta(F(1,10)) < F(1,6), "Kernel coverage")
    positive(gap, F(0), F(1,10), 7)
    return constants

BASE, PREC, GRID = 10**8, 10**18, 4096


def rotation(w):
    """Each coordinate of one rotation is accurate within 2/PREC."""
    u = F(w,BASE*GRID)
    require(0 < u < F(1,50) and u**11 * PREC < factorial(11), "Taylor range")

    def component(k):
        return int(PREC*sum((-1)**i*u**j/factorial(j)
                            for i,j in enumerate(range(k,11,2))))

    return component(0), component(1)


def prefix_check(modes, threshold):
    # The threshold K is given in 10^-7. Frequencies and coordinates use BASE.
    # The pointwise error in each sine and cosine is less than 10^-12.
    values = [0]*(GRID+1)
    total = error = curvature = 0
    for w,p,x,y in modes:
        require(p > 0, "Invalid mass")
        total += p
        error += p*(abs(x)+abs(y))*(PREC//10**12)
        curvature += p*(abs(x)+abs(y))*w*w
        a,b = rotation(w)
        c,s = PREC,0
        for j in range(1,GRID+1):
            c,s = (a*c-b*s)//PREC, (b*c+a*s)//PREC
            values[j] += p*(x*(PREC-c)+y*s)

    for j in range(1,GRID+1):
        gap = GRID*(values[j]-error)-10*threshold*total*PREC*j
        factor = 2 if j == 1 else 8
        require(gap*factor*GRID*BASE**2 > curvature*PREC,
                f"Prefix check at {j}/{GRID}")


def middle(witnesses):
    lo = F(1,12)
    smallest = F(1)
    for end,threshold,phase,modes in witnesses:
        hi = F(end,3000000)
        require(lo < hi < 1 and threshold > 0 and modes, "Interval order")
        total = sum(p for w,p,x,y in modes)
        K = F(threshold,10**7)
        norm = F(sum(p*(x*x+y*y) for w,p,x,y in modes),total*BASE**2)
        initial = sum(p*w*(2*y-w) for w,p,x,y in modes)
        require(initial >= 2*K*total*BASE**2, "Initial inequality")
        prefix_check(modes, threshold)
        z = F(phase,10**7)
        if phase:
            require(z > 1, "Three-comparison parameter")
        else:
            require(hi <= F(1,6), "Short bound range")
        for eta in (lo, hi):
            upper = ((z*z-eta*(z+1)/2)**2/(z*z-1) if phase
                     else short_upper(eta))
            gap = 2*K*eta-norm*eta**2-upper
            require(gap > 0, "Local objective")
            smallest = min(smallest, gap)
        lo = hi
    require(lo == F(93,100), "Missing intervals")
    return smallest


def end_arc():
    theta = F(15,8)
    lower = sum((-1)**j*theta**(2*j+1)/factorial(2*j+1) for j in range(4))
    require(2*lower > theta, "Arc sine")
    b = F(21,20)
    require(2*b*(2-b*b)/(b+1) < F(93,100), "Last interval")
    positive(lambda x: 2*theta**2*(2-x*x)*(2*x*x+2*x-1)-x*(x+1)*(x+2)**2,
             F(1), b, 4, allow_left=False)


def verify():
    small(TAPS)
    end_arc()
    gap = middle(HARMONICS)
    require(gap > F(1,10**6), "Harmonic intervals leave too little separation")
    return len(HARMONICS), sum(len(row[-1]) for row in HARMONICS)


# Antiperiodic signals, shifts 2/10 through 6/10.
TAPS = [
    [
        15031699, 17992443, 12274506, -2772140, -20417610, -32390127,
        -32190697, -17852929, 6279639, 30960747, 45449430, 42562265,
        21484647, -10212119, -39949258, -55025281, -48354500, -21695709,
        14718916, 46226768, 59690436, 49357018, 19054405, -18950912,
        -49280963, -59661778, -46262459, -14804964, 21563233, 48229708,
        54948099, 39906303, 10277033, -21308933, -42362016, -45301326,
        -30891966, -6336741, 17644204, 31963433, 32187550, 20255555,
        2788246, -12126065, -17729078, -14652483,
    ],
    [
        11406116, 20092241, 28770866, 33444003, 30102214, 17905695,
        -2680791, -28525260, -54144836, -73028012, -79277679, -69235872,
        -42730097, -3866017, 40017507, 79711749, 105881276, 112049017,
        95656281, 59191677, 9838503, -42341214, -86290062, -112908710,
        -116787574, -97654828, -60233862, -12965578, 33844722, 70696102,
        90846335, 91615082, 74949739, 46319347, 13036073, -17194041,
        -38601678, -48351049, -46529432, -36144856, -21457075, -6921844,
        4372044, 9798301, 10327639, 8314068,
    ],
    [
        5242734, 12178360, 20873198, 30910823, 40929960, 49002970,
        53744523, 53743829, 48085323, 36459496, 19241688, -2424870,
        -26731157, -51475025, -74327134, -92901059, -105139922, -109472423,
        -105208547, -92333813, -71742448, -44984973, -14334522, 17501082,
        47907214, 74105018, 93939742, 105997365, 109385906, 104170793,
        91202540, 72129920, 48986224, 24198321, 119598, -21128293,
        -37813732, -48831021, -53861756, -53303254, -48164295, -39871293,
        -29780796, -19862715, -11402598, -4644754,
    ],
    [
        15295949, 22134723, 30115573, 39440203, 50609197, 61007224,
        69014223, 76020755, 81745519, 85388603, 86281698, 84699591,
        80875385, 74768149, 66395333, 55709537, 43341086, 29682349,
        15087427, -153144, -15430084, -30241517, -44064717, -56628204,
        -67552888, -76415182, -82948542, -87124140, -88867830, -88206043,
        -85131747, -79757884, -72821672, -64452533, -54881700, -44355487,
        -33619198, -23598752, -14364984, -5833728, 1858801, 6396539,
        8298513, 9915568, 11080885, 11603372,
    ],
    [
        9494373, 11314132, 13582923, 16530410, 20239418, 25003323,
        29207953, 32311352, 35781573, 39573875, 43409878, 46965211,
        50030642, 53003401, 56050665, 58910515, 61287304, 63279124,
        64973389, 66483249, 67692277, 68408812, 68656850, 68632760,
        68361182, 67634098, 66419347, 64869166, 63134952, 61123399,
        58753280, 55875779, 52794879, 49796311, 46741560, 43189085,
        39341121, 35513646, 32044892, 28958488, 24757380, 19977759,
        16276974, 13349957, 11125252, 9137984,
    ],
]

# Right endpoint, threshold, phase parameter and rows (frequency, mass, x, y).
HARMONICS = [
    (278151, 431351028, 0, [
        (297524272, 81006859, 2126007637, 446144266),
        (896058642, 11290115, 1939109617, 1225741745),
        (1500838668, 2958386, 1732612538, 1834049733),
        (2110535901, 2184727, 1581284991, 2353881006),
        (2723761718, 858127, 1481727572, 2846331489),
        (3339835925, 765482, 1416449331, 3336687325),
        (3958380591, 330724, 1372736403, 3832834778),
        (4579192214, 300228, 1342332662, 4336642852),
        (5202067269, 125737, 1320670644, 4847716572),
        (5826947299, 110002, 1304181671, 5365452807),
        (6453946503, 39688, 1292824404, 5888727826),
        (7083638234, 29925, 1281069018, 6418274472),
    ]),
    (313098, 382433412, 0, [
        (295571001, 81111829, 1878150980, 442498806),
        (891349180, 11488352, 1682764312, 1196154629),
        (1494749600, 2994522, 1488150264, 1773634360),
        (2103719163, 2178322, 1357725556, 2277708369),
        (2716680776, 808054, 1277030659, 2766526182),
        (3332951581, 733092, 1226248499, 3259403284),
        (3952140603, 259217, 1193055280, 3760814993),
        (4573992170, 275463, 1170605006, 4270806407),
        (5198387555, 54494, 1154475537, 4788548283),
        (5825417598, 96656, 1143734087, 5312793250),
    ]),
    (353640, 336954030, 0, [
        (293299333, 81275617, 1647214686, 436847513),
        (886074786, 11673228, 1446201344, 1160033513),
        (1488062384, 3102208, 1268669516, 1708019990),
        (2096389706, 2021840, 1159929757, 2200893222),
        (2709300050, 864064, 1096950485, 2689200371),
        (3326174100, 555589, 1058227875, 3186520034),
        (3946483636, 291308, 1034057500, 3693788175),
        (4570126831, 125341, 1017010860, 4210534006),
        (5197096383, 90806, 1006193079, 4734920235),
    ]),
    (405096, 292886802, 0, [
        (290501066, 81425654, 1422520604, 429472214),
        (879852161, 12096660, 1218894754, 1117092861),
        (1480335711, 2960653, 1063372122, 1637922482),
        (2088173244, 2047042, 976927619, 2124146842),
        (2701454373, 683065, 930138201, 2615248379),
        (3319597293, 529853, 901992273, 3118839749),
        (3942000308, 145810, 885117818, 3633357923),
        (4569178178, 111262, 872250834, 4158302824),
    ]),
    (468999, 251196322, 0, [
        (287072341, 81791445, 1209107740, 421040210),
        (872651000, 12312636, 1006062664, 1070319595),
        (1471608831, 3001540, 876474527, 1568961538),
        (2079350116, 1834461, 810818273, 2054312189),
        (2693648252, 617025, 778460839, 2551542268),
        (3314154243, 340958, 758559464, 3063879068),
        (3940459015, 101934, 747874017, 3587852994),
    ]),
    (500000, 221746227, 0, [
        (283991035, 82105792, 1057716671, 412600247),
        (866509733, 12609791, 859311260, 1030778888),
        (1464385159, 2842818, 750926049, 1517072390),
        (2072521842, 1740764, 699405670, 2004792766),
        (2688431935, 431329, 675828866, 2508275181),
        (3312316063, 269505, 660479817, 3028465408),
    ]),
    (555408, 204200254, 13594072, [
        (281766146, 82429094, 967246681, 405119419),
        (862189675, 12668941, 774023805, 1003106930),
        (1459360566, 2783914, 679633250, 1482973192),
        (2068260910, 1572738, 635207079, 1973168600),
        (2685658882, 365821, 617838452, 2479986452),
        (3313683206, 179491, 600742896, 3006735060),
    ]),
    (626631, 179713677, 13525650, [
        (278155389, 83016571, 840338251, 397894642),
        (855849639, 12679185, 654293223, 969627354),
        (1452232580, 2749773, 579660951, 1445966949),
        (2062439724, 1272335, 545069748, 1943969342),
        (2682550640, 282136, 533822205, 2460471150),
    ]),
    (718920, 155189255, 13436890, [
        (273644176, 83682083, 712722051, 385967585),
        (848125960, 12889809, 540687662, 928748607),
        (1444216585, 2328504, 484832942, 1405610933),
        (2057025315, 1099604, 461804360, 1911935707),
    ]),
    (838140, 131049038, 13318510, [
        (267580690, 84836126, 587156433, 365522400),
        (838373528, 12517147, 434105067, 879377471),
        (1434886714, 1935653, 399117509, 1356772131),
        (2056043850, 711074, 375879540, 1875978356),
    ]),
    (992934, 108001063, 13166388, [
        (260567573, 86518899, 465684052, 352314653),
        (829329814, 11763381, 332014010, 848467224),
        (1425885295, 1683411, 314376923, 1338988419),
        (2053854084, 34309, 292904483, 1878881212),
    ]),
    (1205004, 86241321, 12954584, [
        (251189554, 88275265, 351548622, 327946406),
        (816978151, 11125940, 247458927, 806945092),
        (1421078094, 598796, 236708370, 1316433197),
    ]),
    (1496646, 65975755, 12646511, [
        (238653161, 90435648, 246735925, 294477293),
        (805266457, 9564352, 170963243, 768457915),
    ]),
    (1855908, 48325998, 12217787, [
        (221810343, 93589125, 156821198, 258633740),
        (794031864, 6410875, 106262981, 743955991),
    ]),
    (2296650, 34293134, 11664178, [
        (208073751, 97167326, 84093477, 233911235),
        (786207263, 2832674, 56966866, 753985894),
    ]),
    (2729823, 24171502, 10909673, [
        (196132707, 99051606, 31891131, 208160160),
        (780569078, 948394, 21983150, 766502516),
    ]),
    (2790000, 19822832, 10340394, [
        (190785368, 99683859, 9530887, 194698417),
        (775040487, 316141, 6421732, 770602060),
    ]),
]

if __name__ == "__main__":
    windows, frequencies = verify()
    print(f"Checked translated pulses, {windows} intervals with {frequencies}"
          " rotation pairs, and the final circular arc.")
