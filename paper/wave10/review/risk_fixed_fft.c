/* Optional acceleration of the exact integer reference in risk_integer.py.
   Column transform precedes row transform. All operations use signed int64
   except for the fixed-point product. Every butterfly has an input guard. */
#include <stdint.h>
#include <stddef.h>

#if !defined(__SIZEOF_INT128__) || ((-3 >> 1) != -2)
#error "Require a signed 128-bit product and arithmetic shift"
#endif
#define N 64
#define NN 4096
#define LIM (INT64_C(1)<<60)
#define Q (INT64_C(1)<<54)

static inline int64_t multiply(int64_t x, int64_t y) {
    __int128 z = (__int128)x * y + (Q >> 1);
    return (int64_t)(z >> 54);
}
static inline int bad(int64_t x) {
    return x < -LIM || x > LIM;
}
static int line(int64_t *re, int64_t *im, int inc,
                const int64_t *roots, const int64_t *order, int inv) {
    int64_t x[N], y[N];
    for (int i=0; i<N; ++i) {
        int j=(int)order[i]*inc;
        x[i]=re[j];
        y[i]=im[j];
        if (bad(x[i]) || bad(y[i])) return 2;
    }
    for (int m=1; m<N; m*=2) {
        for (int l=0; l<N; l+=2*m) {
            for (int t=0; t<m; ++t) {
                const int i=l+t, j=i+m;
                const int64_t a=x[i], b=y[i], c=x[j], d=y[j];
                const int64_t r=roots[m+t], s=roots[N+m+t];
                const int64_t z=multiply(c,r)-multiply(d,s);
                const int64_t w=multiply(c,s)+multiply(d,r);
                x[i]=(a+z+inv)>>inv;
                y[i]=(b+w+inv)>>inv;
                x[j]=(a-z+inv)>>inv;
                y[j]=(b-w+inv)>>inv;
                if (bad(x[i]) || bad(x[j]) || bad(y[i]) || bad(y[j])) return 3;
            }
        }
    }
    for (int i=0; i<N; ++i) {
        re[i*inc]=x[i];
        im[i*inc]=y[i];
    }
    return 0;
}

int fixed_transform(int64_t *data, size_t count, const int64_t *roots,
                    const int64_t *order, int inverse) {
    if (!count || count>256 || (inverse!=0 && inverse!=1)) return 1;
    for (int i=0; i<N; ++i) {
        if (order[i]<0 || order[i]>=N || roots[i] < -Q || roots[i]>Q ||
            roots[N+i]< -Q || roots[N+i]> Q) return 1;
    }
    for (size_t i=0; i<count; ++i) {
        int64_t *a=data+i*(2*NN);
        for (int p=0; p<2; ++p) {
            for (int j=0; j<N; ++j) {
                int k=p ? N*j : j;
                int code=line(a+k,a+k+NN,p ? 1 : N,roots,order,inverse);
                if (code) return code;
            }
        }
    }
    return 0;
}
