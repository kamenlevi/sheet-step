/* solver.c - the two slow loops of sheet-step.
 *
 *   sample_map   reads the surface map along the normals of the start sheet
 *   lay_sheets   lays K ordered sheets at once in the resulting box
 *
 * Plain C, no libraries but libm. solver.py compiles it on first use.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DEPTH 256                      /* most depth classes a column may have */

/* ------------------------------------------------------------------ sample_map
 * The map is kept as bits, in blocks of 64 x 64 x 64 voxels.
 *   bits    the blocks one after another, 32768 bytes each
 *   table   for every block of the region: its number, -1 = empty, -2 = not available
 *   first, count   first block and number of blocks of the region (z, y, x)
 *   points, normals [n][3]   z y x in voxels
 * For point i and depth d the voxel nearest to points + normals * (first_depth + d) is read.
 *   out [n][depths]   1 = on a sheet, 0 = not, 2 = no data
 */
void sample_map(const uint8_t *bits, const int32_t *table, const int32_t *first, const int32_t *count,
                const float *points, const float *normals, int64_t n, float first_depth, int depths,
                uint8_t *out)
{
    for (int64_t i = 0; i < n; i++) {
        const float *p = points + 3 * i, *v = normals + 3 * i;
        for (int l = 0; l < depths; l++) {
            float d = first_depth + l;
            int z = (int)floorf(p[0] + v[0] * d + .5f);
            int y = (int)floorf(p[1] + v[1] * d + .5f);
            int x = (int)floorf(p[2] + v[2] * d + .5f);
            int a = (z >> 6) - first[0], b = (y >> 6) - first[1], c = (x >> 6) - first[2];
            uint8_t r = 2;
            if (a >= 0 && b >= 0 && c >= 0 && a < count[0] && b < count[1] && c < count[2]) {
                int t = table[(a * count[1] + b) * count[2] + c];
                if (t >= 0) {
                    int k = ((z & 63) * 64 + (y & 63)) * 64 + (x & 63);
                    r = (bits[(int64_t)t * 32768 + (k >> 3)] >> (7 - (k & 7))) & 1;
                } else if (t == -1)
                    r = 0;
            }
            out[i * depths + l] = r;
        }
    }
}

/* ------------------------------------------------------------------ helpers
 * Quick exp and log. The search runs through some 10^9 of them; five digits are enough. */
static inline float quick_exp(float x)
{
    x = x < -80 ? -80 : x;
    float y = x * 1.44269504f, f = floorf(y);
    float r = y - f;
    float p = 1.f + r * (.6931472f + r * (.2402265f + r * (.0555041f + r * (.0096181f + r * .0013333f))));
    union { int32_t i; float f; } u;
    u.i = (int32_t)(f + 127.f) << 23;
    return p * u.f;
}

static inline float quick_log(float x)
{
    union { float f; int32_t i; } u;
    u.f = x;
    int e = ((u.i >> 23) & 255) - 127;
    u.i = (u.i & 0x7fffff) | 0x3f800000;
    float m = u.f - 1.f;
    return .6931472f * (float)e
         + m * (.9999964f + m * (-.4998741f + m * (.3317990f + m * (-.2407338f
         + m * (.1676541f + m * (-.0953294f + m * (.0360884f - m * .0064535f)))))));
}

static inline void normalise(float *o, int L)
{
    float m = 0;
    for (int i = 0; i < L; i++) m = o[i] > m ? o[i] : m;
    m = 1.f / m;
    for (int i = 0; i < L; i++) o[i] = o[i] * m + 1e-20f;
}

/* A message to a neighbouring column of the same sheet. A change of depth of up to `free` classes
 * costs nothing, every further class multiplies the weight by `keep`. */
static inline void pass_sideways(const float *restrict f, float *restrict o, int L, float keep, int free)
{
    float up[MAX_DEPTH], down[MAX_DEPTH], s = 0;
    for (int i = 0; i < L; i++) up[i] = s = s * keep + f[i];
    s = 0;
    for (int i = L - 1; i >= 0; i--) down[i] = s = s * keep + f[i];
    for (int i = 0; i < L; i++) o[i] = f[i];
    for (int z = 1; z <= free; z++) {
        for (int i = 0; i < L - z; i++) o[i] += f[i + z];
        for (int i = z; i < L; i++) o[i] += f[i - z];
    }
    for (int i = free + 1; i < L; i++) o[i] += keep * up[i - free - 1];
    for (int i = 0; i < L - free - 1; i++) o[i] += keep * down[i + free + 1];
    normalise(o, L);
}

/* A message to the next sheet (up = 1) or the one before (up = 0) in the same column. Sheets keep
 * `gap` classes apart; `leak` is the small weight left for a pair that doesn't. */
static inline void pass_across(const float *restrict f, float *restrict o, int L, int gap, int up, float leak)
{
    float s = 0, all = 0;
    for (int i = 0; i < L; i++) all += f[i];
    if (up)
        for (int i = 0; i < L; i++) { if (i >= gap) s += f[i - gap]; o[i] = s + leak * all; }
    else
        for (int i = L - 1; i >= 0; i--) { if (i + gap < L) s += f[i + gap]; o[i] = s + leak * all; }
    normalise(o, L);
}

/* ------------------------------------------------------------------ lay_sheets
 * Tree-reweighted sum-product message passing (Wainwright, Jaakkola, Willsky 2003), swept to and fro.
 * Every set of K ordered sheets counts with the weight exp(-cost / temperature).
 *   cost [H][W][K][L]   what sheet k pays for lying at depth l of column (h, w), over temperature
 *   right, down, next   messages, same shape, zero at the start; one slot an edge
 *   bend [H][W]         cost of one depth class of change between columns, over temperature
 *   depth [H][W][K]     answer: mean depth within +-window classes of the best place
 *   share [H][W][K]     answer: how much of all the weight lies in that window (0 to 1)
 */
#define AT(M, h, w, k) (M + ((((int64_t)(h) * W + (w)) * K + (k)) * L))

static inline void slots(float *e[6], float *right, float *down, float *next, int h, int w, int k,
                         int H, int W, int K, int L)
{
    e[0] = w > 0     ? AT(right, h, w - 1, k) : 0;      /* from the left   */
    e[1] = h > 0     ? AT(down, h - 1, w, k)  : 0;      /* from above      */
    e[2] = k > 0     ? AT(next, h, w, k - 1)  : 0;      /* from the sheet before */
    e[3] = w < W - 1 ? AT(right, h, w, k)     : 0;      /* from the right  */
    e[4] = h < H - 1 ? AT(down, h, w, k)      : 0;      /* from below      */
    e[5] = k < K - 1 ? AT(next, h, w, k)      : 0;      /* from the sheet after  */
}

static void send(const float *total, float *slot, int j, int id, const float *bend, int W, int K, int L,
                 int gap, int up, float leak, float rho, int free)
{
    float f[MAX_DEPTH], o[MAX_DEPTH], m = 1e30f;
    for (int i = 0; i < L; i++) { f[i] = total[i] - slot[i]; m = f[i] < m ? f[i] : m; }
    for (int i = 0; i < L; i++) f[i] = quick_exp(m - f[i]);
    if (j % 3 == 2)
        pass_across(f, o, L, gap, up, leak);
    else {
        int here = id / K;
        int there = j == 0 ? here - 1 : j == 1 ? here - W : j == 3 ? here + 1 : here + W;
        pass_sideways(f, o, L, quick_exp(-.5f * (bend[here] + bend[there]) / rho), free);
    }
    for (int i = 0; i < L; i++) slot[i] = -quick_log(o[i]);
}

void lay_sheets(const float *cost, float *right, float *down, float *next, int H, int W, int K, int L,
                const float *bend, int gap, int sweeps, int window, int free, float overlap, float rho,
                float *depth, float *share)
{
    float t[MAX_DEPTH], f[MAX_DEPTH], *e[6];
    int n = H * W * K;
    float leak = quick_exp(-overlap / rho);

    for (int it = 0; it < sweeps; it++)
        for (int back = 0; back < 2; back++)
            for (int q = 0; q < n; q++) {
                int id = back ? n - 1 - q : q, k = id % K, w = (id / K) % W, h = id / K / W;
                slots(e, right, down, next, h, w, k, H, W, K, L);
                memcpy(t, AT(cost, h, w, k), sizeof(float) * L);
                for (int j = 0; j < 6; j++)
                    if (e[j]) for (int i = 0; i < L; i++) t[i] += rho * e[j][i];
                for (int j = back ? 0 : 3; j < (back ? 3 : 6); j++)
                    if (e[j]) send(t, e[j], j, id, bend, W, K, L, gap, !back, leak, rho, free);
            }

    /* one more sweep forward; the shares are read off as it goes by */
    for (int id = 0; id < n; id++) {
        int k = id % K, w = (id / K) % W, h = id / K / W;
        slots(e, right, down, next, h, w, k, H, W, K, L);
        memcpy(t, AT(cost, h, w, k), sizeof(float) * L);
        for (int j = 0; j < 6; j++)
            if (e[j]) for (int i = 0; i < L; i++) t[i] += rho * e[j][i];
        float m = 1e30f, all = 0, best = -1;
        int place = 0;
        for (int i = 0; i < L; i++) m = t[i] < m ? t[i] : m;
        for (int i = 0; i < L; i++) all += f[i] = quick_exp(m - t[i]);
        for (int i = 0; i < L; i++) {
            float v = 0;
            for (int j = i - window < 0 ? 0 : i - window; j <= i + window && j < L; j++)
                v += f[j] * (1.f - .02f * abs(j - i));
            if (v > best) { best = v; place = i; }
        }
        float v = 0, c = 0;
        for (int j = place - window < 0 ? 0 : place - window; j <= place + window && j < L; j++) {
            v += f[j];
            c += f[j] * j;
        }
        share[id] = v / all;
        depth[id] = c / v;
        for (int j = 3; j < 6; j++)
            if (e[j]) send(t, e[j], j, id, bend, W, K, L, gap, 1, leak, rho, free);
    }
}
