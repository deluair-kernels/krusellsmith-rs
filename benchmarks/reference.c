#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 160, T = 10000 };
typedef struct {
    double p;
    uint64_t index[N];
    double weight[N];
} Block;

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(int argc, char **argv) {
    FILE *file = argc == 2 ? fopen(argv[1], "rb") : NULL;
    Block *blocks = malloc(2 * T * sizeof(Block));
    double init[2*N], x[2*N], y[2*N];
    if (!file || !blocks || fread(init, sizeof(init), 1, file) != 1 ||
        fread(blocks, sizeof(Block), 2*T, file) != 2*T) return 1;
    fclose(file);
    for (int t = 0; t < 2*T; ++t)
        for (int i = 0; i < N; ++i)
            if (blocks[t].index[i] >= N-1) return 2;

    for (int run = 0; run < 10; ++run) {
        double *a = x, *b = y;
        memcpy(a, init, sizeof(x));
        uint64_t start = now();
        for (int t = 0; t < T; ++t) {
            memset(b, 0, sizeof(y));
            for (int s = 0; s < 2; ++s) {
                const Block *r = blocks + 2*t + s;
                for (int i = 0; i < N; ++i) {
                    size_t j = r->index[i];
                    double m = a[s*N+i], hi = m*r->weight[i], lo = m-hi;
                    b[j] += r->p*lo;
                    b[j+1] += r->p*hi;
                    b[N+j] += (1-r->p)*lo;
                    b[N+j+1] += (1-r->p)*hi;
                }
            }
            double *tmp = a;
            a = b;
            b = tmp;
        }
        uint64_t elapsed = now() - start;
        double sum = 0;
        for (int i = 0; i < 2*N; ++i) sum += (i+1)*a[i];
        printf("%llu %.17g\n", (unsigned long long)elapsed, sum);
    }
    free(blocks);
    return 0;
}
