#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <math.h>
#include <pthread.h>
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

static void report(uint64_t elapsed,const double *values,int n) {
    printf("%llu [", (unsigned long long)elapsed);
    for(int i=0;i<n;i++) printf("%s%.17g", i?",":"", values[i]);
    puts("]");
}

static int profile(const char *path,int serial);

int main(int argc, char **argv) {
    if (argc>=3) return profile(argv[1],argc==4);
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
        report(elapsed,a,2*N);
    }
    free(blocks);
    return 0;
}

enum { H=5, B=32, G=512, D=319 };
typedef double Row[B];
typedef struct { double a[H][H], l[H], grid[G], data[D]; } Inputs;
typedef struct { double ll, sigma, noise; } Estimate;

static inline void axpy(double *restrict y, double a, const double *restrict x) {
    for (int b=0;b<B;b++) y[b]+=a*x[b];
}

// Column-major transition on disk, so a[k][i] represents A_ik.
static void filter(const Inputs *restrict in, Estimate *restrict out,int from,int end) {
    for (int start=from;start<end;start+=B) {
        Row x[H]={0}, p[H][H]={0}, ss={0}, ld={0}, r;
        for (int b=0;b<B;b++) r[b]=in->grid[start+b]*in->grid[start+b];
        for (int t=0;t<D;t++) {
            Row tmp[H][H]={0}, next[H]={0};
            for (int i=0;i<H;i++) for (int k=0;k<H;k++) {
                axpy(next[i],in->a[k][i],x[k]);
                for (int j=0;j<H;j++) axpy(tmp[i][j],in->a[k][i],p[k][j]);
            }
            memcpy(x,next,sizeof x);
            for (int i=0;i<H;i++) for (int j=0;j<=i;j++) {
                Row row={0};
                for (int k=0;k<H;k++) axpy(row,in->a[k][j],tmp[i][k]);
                memcpy(p[i][j],row,sizeof row);
                memcpy(p[j][i],row,sizeof row);
            }
            Row v[H]={0}, s, e;
            for (int b=0;b<B;b++) {
                p[H-1][H-1][b]+=1;
                s[b]=r[b];
                e[b]=in->data[t];
            }
            for (int i=0;i<H;i++) {
                for (int j=0;j<H;j++) axpy(v[i],in->l[j],p[i][j]);
                axpy(s,in->l[i],v[i]);
                axpy(e,-in->l[i],x[i]);
            }
            for (int b=0;b<B;b++) {
                ld[b]+=log(s[b]);
                s[b]=1/s[b];
                ss[b]+=e[b]*e[b]*s[b];
            }
            for (int i=0;i<H;i++) {
                Row gain;
                for (int b=0;b<B;b++) {
                    gain[b]=v[i][b]*s[b];
                    x[i][b]+=gain[b]*e[b];
                }
                for (int j=0;j<=i;j++) for (int b=0;b<B;b++) {
                    p[i][j][b]-=gain[b]*v[j][b];
                    p[j][i][b]=p[i][j][b];
                }
            }
        }
        for (int b=0;b<B;b++) {
            double variance=ss[b]/D;
            out[start+b]=(Estimate){-0.5*(D*(1+log(6.283185307179586*variance))+ld[b]),
                                    sqrt(variance),in->grid[start+b]*sqrt(variance)};
        }
    }
}

typedef struct { const Inputs *in; Estimate *out; int id; } Chunk;
static void *worker(void *arg) {
    Chunk *part=arg;
    filter(part->in,part->out,part->id*(G/4),(part->id+1)*(G/4));
    return NULL;
}

static int profile(const char *path,int serial) {
    Inputs in;
    FILE *file=fopen(path,"rb");
    if (!file || fread(&in,sizeof in,1,file)!=1 || fgetc(file)!=EOF) return 1;
    fclose(file);
    for (int run=0;run<10;run++) {
        Estimate out[G];
        uint64_t start=now();
        if (serial) filter(&in,out,0,G);
        else {
            pthread_t threads[3];
            Chunk parts[3];
            for (int i=0;i<3;i++) {
                parts[i]=(Chunk){&in,out,i+1};
                if (pthread_create(threads+i,NULL,worker,parts+i)) return 3;
            }
            filter(&in,out,0,G/4);
            for (int i=0;i<3;i++) if (pthread_join(threads[i],NULL)) return 4;
        }
        uint64_t elapsed=now()-start;
        double values[G];
        for (int i=0;i<G;i++) {
            if (!isfinite(out[i].sigma+out[i].noise)) return 2;
            values[i]=out[i].ll;
        }
        report(elapsed,values,G);
    }
    return 0;
}
