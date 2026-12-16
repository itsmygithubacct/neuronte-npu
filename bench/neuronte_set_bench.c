/* Draw every character of a Neuronte file through a compiled set, compare
 * it with the reference CPU library, and time the two.
 *
 *   neuronte_set_bench --set FILE.set --net FILE.nrt [--runtime librknnrt.so]
 *       [--rounds N] [--cpu CORE] [--refine MARGIN] [--max-open N]
 *       [--fallback] [--members] [--all]
 *
 * The characters are those in the file's own range table; by default only
 * the ones a compiled member draws are timed, --all adds the rest. CPU and
 * set rounds alternate (CPU, set, set, CPU), after one set warm-up round.
 * Prints one JSON object. Exit status: 0 no binary difference, 1 some, 2 error.
 */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "neuronte.h"
#include "neuronte_npu.h"

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int die(const char *what, const char *why)
{
    fprintf(stderr, "neuronte_set_bench: %s%s%s\n", what, why && *why ? ": " : "", why ? why : "");
    return 2;
}

int main(int argc, char **argv)
{
    struct neuronte_npu_set_options o = {0};
    struct neuronte_npu_set_stats st, first;
    neuronte_npu_set *set = NULL;
    neuronte *net = NULL;
    int rounds = 5, core = -1, members = 0, all = 0, i, r, w, h, count = 0, cap = 0, rc;
    int flips = 0, bad_glyphs = 0, mflips[128] = {0}, mglyphs[128] = {0};
    uint32_t *scalars = NULL, c;
    float *ref, *got, worst = 0.0f, margin = 0.0f, mworst[128] = {0}, mmargin[128] = {0};
    uint64_t *tc, *ts, t0, open_ns;
    char reason[512] = "";
    size_t plane, q;

    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--members")) { members = 1; continue; }
        if (!strcmp(a, "--all")) { all = 1; continue; }
        if (!strcmp(a, "--fallback")) { o.flags |= NEURONTE_NPU_ALLOW_FALLBACK; continue; }
        if (!v)
            return die("missing value or unknown option", a);
        i++;
        if (!strcmp(a, "--set")) o.set_path = v;
        else if (!strcmp(a, "--net")) o.net_path = v;
        else if (!strcmp(a, "--runtime")) o.runtime_lib = v;
        else if (!strcmp(a, "--rounds")) rounds = atoi(v);
        else if (!strcmp(a, "--cpu")) core = atoi(v);
        else if (!strcmp(a, "--refine")) o.refine_margin = (float)atof(v);
        else if (!strcmp(a, "--max-open")) o.max_open = atoi(v);
        else return die("unknown option", a);
    }
    if (!o.set_path || !o.net_path || rounds < 1)
        return die("--set and --net are required", NULL);
    if (core >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(core, &cs);
        if (sched_setaffinity(0, sizeof cs, &cs))
            return die("cannot pin to the core", NULL);
    }
    t0 = now_ns();
    if (neuronte_npu_set_open(&o, &set, reason, sizeof reason))
        return die("cannot open the set", reason);
    open_ns = now_ns() - t0;
    if (neuronte_open_file(o.net_path, &net))
        return die("cannot open", o.net_path);
    for (c = 0; c <= 0x10FFFF; c++) {
        int npu;
        if ((c >= 0xD800 && c <= 0xDFFF) || neuronte_untrained(net, c))
            continue;
        neuronte_npu_set_member(set, c, &npu);
        if (!npu && !all && neuronte_npu_set_backend(set) == NEURONTE_NPU_RKNN)
            continue;
        if (count == cap) {
            cap = cap ? 2 * cap : 1024;
            if (!(scalars = realloc(scalars, (size_t)cap * sizeof *scalars)))
                return die("out of memory", NULL);
        }
        scalars[count++] = c;
        if (count > 100000) /* a file with no range table names no characters */
            return die("the file has no range table", NULL);
    }
    neuronte_npu_set_cell(set, &w, &h);
    plane = (size_t)w * (size_t)h;
    ref = malloc((size_t)count * plane * sizeof *ref);
    got = malloc((size_t)count * plane * sizeof *got);
    tc = malloc((size_t)rounds * sizeof *tc);
    ts = malloc((size_t)rounds * sizeof *ts);
    if (!count || !ref || !got || !tc || !ts)
        return die("nothing to draw, or out of memory", NULL);
    if ((rc = neuronte_npu_set_coverage(set, scalars, count, got, &first)))
        return die("drawing through the set failed", neuronte_npu_set_fallback_reason(set));
    for (r = 0; r < 2 * rounds; r++) {
        int cpu = r % 4 == 0 || r % 4 == 3;
        t0 = now_ns();
        if (cpu) {
            for (i = 0; i < count; i++)
                if (neuronte_coverage(net, scalars[i], w, h, 0, ref + (size_t)i * plane))
                    return die("neuronte_coverage failed", NULL);
        } else if (neuronte_npu_set_coverage(set, scalars, count, got, &st))
            return die("drawing through the set failed", neuronte_npu_set_fallback_reason(set));
        (cpu ? tc : ts)[r / 2] = now_ns() - t0;
        if (!cpu) {
            /* every set round is checked, against the last CPU round */
            for (i = 0; i < count; i++) {
                int m = neuronte_npu_set_member(set, scalars[i], NULL), f = 0;
                for (q = 0; q < plane; q++) {
                    float a = ref[(size_t)i * plane + q], b = got[(size_t)i * plane + q];
                    float d = a > b ? a - b : b - a, e = b > 0.5f ? b - 0.5f : 0.5f - b;
                    if (!(d <= mworst[m])) mworst[m] = d;
                    if ((a >= 0.5f) != (b >= 0.5f)) {
                        f++;
                        if (e > mmargin[m]) mmargin[m] = e;
                    }
                }
                mflips[m] += f;
                mglyphs[m] += f > 0;
            }
        }
    }
    for (i = 0; i < 128; i++) {
        flips += mflips[i];
        bad_glyphs += mglyphs[i];
        if (!(mworst[i] <= worst)) worst = mworst[i];
        if (mmargin[i] > margin) margin = mmargin[i];
    }
    qsort(tc, (size_t)rounds, sizeof *tc, cmp_u64);
    qsort(ts, (size_t)rounds, sizeof *ts, cmp_u64);
    /* flips and glyphs_with_flips are summed over the set rounds */
    printf("{\"set\": \"%s\", \"backend\": \"%s\", \"reason\": \"%s\", \"cell\": [%d, %d], \"glyphs\": %d, "
           "\"npu_glyphs\": %d, \"cpu_glyphs\": %d, \"launches\": %d, \"refined\": %d, \"rounds\": %d, "
           "\"open_ms\": %.2f, \"first_ms\": %.2f, \"cpu_us_per_glyph\": %.2f, \"set_us_per_glyph\": %.2f, "
           "\"speedup\": %.2f, \"max_abs\": %.6f, \"flips\": %d, \"glyphs_with_flips\": %d, "
           "\"flip_margin\": %.6f",
           o.set_path, neuronte_npu_backend_name(neuronte_npu_set_backend(set)),
           neuronte_npu_set_fallback_reason(set), w, h, count, st.npu_glyphs, st.cpu_glyphs, st.launches,
           st.refined, rounds, (double)open_ns / 1e6, (double)first.total / 1e6,
           (double)tc[rounds / 2] / 1e3 / count, (double)ts[rounds / 2] / 1e3 / count,
           (double)tc[rounds / 2] / (double)ts[rounds / 2], worst, flips, bad_glyphs, margin);
    if (members) {
        int sep = 0;
        printf(", \"members\": {");
        for (i = 0; i < 128; i++)
            if (mworst[i] > 0.0f || mflips[i]) {
                printf("%s\"%d\": {\"max_abs\": %.6f, \"flips\": %d, \"flip_margin\": %.6f}", sep ? ", " : "", i,
                       mworst[i], mflips[i], mmargin[i]);
                sep = 1;
            }
        printf("}");
    }
    printf("}\n");
    neuronte_npu_set_close(set);
    neuronte_close(net);
    free(scalars);
    free(ref);
    free(got);
    free(tc);
    free(ts);
    return flips != 0;
}
