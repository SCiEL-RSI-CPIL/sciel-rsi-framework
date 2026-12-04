#include <stdlib.h>
#include <string.h>

static int N, M, BEST;
static const int *E;
static int *ESZ;
static unsigned char *BESTST;
static long long NODES, LIMIT;

static int bound(const unsigned char *st, int *unhit, int *nu, int *pick, int *forced)
{
    int k = 0, used_cnt = 0, maxdeg = 0, i, j;
    unsigned char *used = calloc(N, 1);
    int *deg = calloc(N, sizeof(int));
    *forced = -1;
    for (i = 0; i < M; i++) {
        int hit = 0, u = 0, last = -1;
        for (j = 0; j < ESZ[i]; j++) {
            int v = E[4 * i + j];
            if (st[v] == 1) { hit = 1; break; }
            if (st[v] == 0) { u++; last = v; }
        }
        if (hit) continue;
        if (u == 0) { free(used); free(deg); return -1; }
        if (u == 1 && *forced < 0) *forced = last;
        unhit[k++] = i;
        for (j = 0; j < ESZ[i]; j++) { int v = E[4 * i + j]; if (st[v] == 0) deg[v]++; }
    }
    *nu = k;
    *pick = -1;
    for (i = 0; i < N; i++) if (deg[i] > maxdeg) { maxdeg = deg[i]; *pick = i; }
    for (int pass = 2; pass <= 4; pass++)
        for (i = 0; i < k; i++) {
            int e = unhit[i], u = 0, ok = 1;
            for (j = 0; j < ESZ[e]; j++) { int v = E[4 * e + j]; if (st[v] == 0) { u++; if (used[v]) ok = 0; } }
            if (u != pass && !(pass == 2 && u < 2)) continue;
            if (!ok) continue;
            for (j = 0; j < ESZ[e]; j++) { int v = E[4 * e + j]; if (st[v] == 0) used[v] = 1; }
            used_cnt++;
        }
    if (maxdeg > 0) { int alt = (k + maxdeg - 1) / maxdeg; if (alt > used_cnt) used_cnt = alt; }
    free(used); free(deg);
    return used_cnt;
}

static void rec(unsigned char *st, int cost)
{
    int *unhit = malloc(sizeof(int) * (M + 1));
    int nu, pick, forced, lb;
    NODES++;
    if (LIMIT > 0 && NODES > LIMIT) { free(unhit); return; }
    for (;;) {
        lb = bound(st, unhit, &nu, &pick, &forced);
        if (lb < 0) { free(unhit); return; }
        if (forced < 0) break;
        st[forced] = 1;
        cost++;
    }
    if (cost + lb >= BEST) { free(unhit); return; }
    if (nu == 0) {
        BEST = cost;
        memcpy(BESTST, st, N);
        free(unhit);
        return;
    }
    free(unhit);
    unsigned char *c = malloc(N);
    memcpy(c, st, N); c[pick] = 1; rec(c, cost + 1);
    memcpy(c, st, N); c[pick] = 2; rec(c, cost);
    free(c);
}

long long sidon_transversal(int n, int m, const int *edges, const int *sizes, int upper, long long limit, unsigned char *out)
{
    N = n; M = m; E = edges; ESZ = (int *)sizes; BEST = upper + 1; NODES = 0; LIMIT = limit;
    BESTST = calloc(n, 1);
    unsigned char *st = calloc(n, 1);
    rec(st, 0);
    for (int i = 0; i < n; i++) out[i] = BESTST[i] == 1;
    free(st); free(BESTST);
    if (LIMIT > 0 && NODES > LIMIT) return -1;
    return NODES;
}

int sidon_best(void) { return BEST; }
