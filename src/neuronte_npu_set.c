/* A whole Neuronte file on the NPU, member by member. See neuronte_npu.h. */
#define _GNU_SOURCE
#include "neuronte_npu.h"

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "neuronte.h"

#define MAX_MEMBERS 128 /* as many as the library opens */
#define DEFAULT_OPEN 16

struct member {
    int on_npu;
    char *meta, *rknn; /* full paths, NULL for a cpu member */
    neuronte_npu *npu; /* open while recently used */
    unsigned long used;
};

struct neuronte_npu_set {
    int backend;
    char reason[512];
    int cell_w, cell_h, count, open, max_open;
    unsigned long tick;
    struct member member[MAX_MEMBERS];
    neuronte *net;
    char *runtime_lib;
    struct neuronte_npu_options opt; /* what every member is opened with */
};

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static void say(char *buf, size_t len, const char *fmt, ...)
{
    va_list ap;
    if (!buf || !len)
        return;
    va_start(ap, fmt);
    vsnprintf(buf, len, fmt, ap);
    va_end(ap);
}

/* ---- SHA-256 (FIPS 180-4) ----------------------------------------------- */

static uint32_t ror(uint32_t v, int n) { return v >> n | v << (32 - n); }

static void sha_block(uint32_t *h, const unsigned char *p)
{
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64], v[8];
    int i;
    for (i = 0; i < 16; i++)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (; i < 64; i++)
        w[i] = w[i - 16] + w[i - 7] + (ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ w[i - 15] >> 3) +
               (ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ w[i - 2] >> 10);
    memcpy(v, h, sizeof v);
    for (i = 0; i < 64; i++) {
        uint32_t a = v[0], e = v[4];
        uint32_t t1 = v[7] + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & v[5]) ^ (~e & v[6])) + k[i] + w[i];
        uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & v[1]) ^ (a & v[2]) ^ (v[1] & v[2]));
        memmove(v + 1, v, 7 * sizeof *v);
        v[4] += t1;
        v[0] = t1 + t2;
    }
    for (i = 0; i < 8; i++)
        h[i] += v[i];
}

static void sha256_hex(const unsigned char *p, size_t len, char hex[65])
{
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char tail[128] = {0};
    size_t left = len % 64, i, n = left < 56 ? 64 : 128;
    for (i = 0; i + 64 <= len; i += 64)
        sha_block(h, p + i);
    memcpy(tail, p + i, left);
    tail[left] = 0x80;
    for (i = 0; i < 8; i++)
        tail[n - 1 - i] = (unsigned char)((uint64_t)len * 8 >> 8 * i);
    for (i = 0; i < n; i += 64)
        sha_block(h, tail + i);
    for (i = 0; i < 8; i++)
        snprintf(hex + 8 * i, 9, "%08x", h[i]);
}

/* ---- open ---------------------------------------------------------------- */

static unsigned char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = NULL;
    long size;
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (size = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (buf = malloc((size_t)size))) {
        *len = (size_t)size;
        if (fread(buf, 1, *len, f) != *len) {
            free(buf);
            buf = NULL;
        }
    }
    fclose(f);
    return buf;
}

/* `file` beside the set file. */
static char *beside(const char *set_path, const char *file)
{
    const char *slash = strrchr(set_path, '/');
    char *out = NULL;
    if (asprintf(&out, "%.*s%s", slash ? (int)(slash - set_path + 1) : 0, set_path, file) < 0)
        return NULL;
    return out;
}

static int parse_set(neuronte_npu_set *s, const char *path, char sha[65], char *err, size_t err_len)
{
    FILE *f = fopen(path, "r");
    char line[2048];
    int version = 0, seen = 0, want = 0;
    if (!f) {
        say(err, err_len, "cannot open set %s: %s", path, strerror(errno));
        return -1;
    }
    sha[0] = 0;
    while (fgets(line, sizeof line, f)) {
        char key[32], a[512], b[512], kind[8];
        int index, got;
        if (sscanf(line, "%31s", key) != 1)
            continue;
        if (!strcmp(key, "neuronte-npu-set"))
            sscanf(line, "%*s %d", &version);
        else if (!strcmp(key, "net"))
            sscanf(line, "%*s %*s %64s", sha);
        else if (!strcmp(key, "cell"))
            sscanf(line, "%*s %d %d", &s->cell_w, &s->cell_h);
        else if (!strcmp(key, "members"))
            sscanf(line, "%*s %d", &want);
        else if (!strcmp(key, "member")) {
            got = sscanf(line, "%*s %d %7s %511s %511s", &index, kind, a, b);
            if (got < 3 || index != seen || seen >= MAX_MEMBERS)
                goto bad;
            if (!strcmp(kind, "npu")) {
                struct member *m = &s->member[seen];
                if (got != 4 || !(m->meta = beside(path, a)) || !(m->rknn = beside(path, b)))
                    goto bad;
                m->on_npu = 1;
            } else if (strcmp(kind, "cpu"))
                goto bad;
            s->count = ++seen;
        }
    }
    if (version != 1 || strlen(sha) != 64 || seen != want || seen < 1 || s->cell_w < 1 || s->cell_h < 1)
        goto bad;
    fclose(f);
    return 0;
bad:
    fclose(f);
    say(err, err_len, "malformed set %s", path);
    return -1;
}

static void close_member(neuronte_npu_set *s, struct member *m)
{
    if (m->npu) {
        neuronte_npu_close(m->npu);
        m->npu = NULL;
        s->open--;
    }
}

/* Open member i if it is not open, closing the least recently used one when
 * max_open are. */
static int use_member(neuronte_npu_set *s, int i, int *opened, char *err, size_t err_len)
{
    struct member *m = &s->member[i];
    int w = 0, h = 0, rc;
    m->used = ++s->tick;
    if (m->npu)
        return 0;
    if (s->open >= s->max_open) {
        struct member *old = NULL;
        for (int j = 0; j < s->count; j++)
            if (s->member[j].npu && (!old || s->member[j].used < old->used))
                old = &s->member[j];
        if (old)
            close_member(s, old);
    }
    s->opt.meta_path = m->meta;
    s->opt.rknn_path = m->rknn;
    if ((rc = neuronte_npu_open(&s->opt, &m->npu, err, err_len)))
        return rc;
    s->open++;
    ++*opened;
    neuronte_npu_cell(m->npu, &w, &h);
    if (w != s->cell_w || h != s->cell_h) {
        close_member(s, m);
        say(err, err_len, "%s is for another cell size", m->meta);
        return -1;
    }
    return 0;
}

int neuronte_npu_set_open(const struct neuronte_npu_set_options *o, neuronte_npu_set **out, char *reason,
                          size_t reason_len)
{
    neuronte_npu_set *s;
    unsigned char *data = NULL;
    size_t len = 0;
    char err[512] = "", want[65], got[65];
    int i, rc, opened = 0;
    if (!o || !o->set_path || !o->net_path || !out)
        return -1;
    *out = NULL;
    s = calloc(1, sizeof *s);
    if (!s)
        return -1;
    if (parse_set(s, o->set_path, want, err, sizeof err))
        goto fail;
    if (!(data = read_file(o->net_path, &len))) {
        say(err, sizeof err, "cannot read %s", o->net_path);
        goto fail;
    }
    sha256_hex(data, len, got);
    if (strcmp(want, got)) {
        say(err, sizeof err, "%s is not the file this set was compiled from (sha256 %.12s, the set names %.12s)",
            o->net_path, got, want);
        goto fail;
    }
    rc = neuronte_open(data, len, &s->net);
    free(data);
    data = NULL;
    if (rc || neuronte_nets(s->net) != s->count) {
        say(err, sizeof err, "cannot open %s (%d), or its members do not match the set", o->net_path, rc);
        goto fail;
    }
    if (o->runtime_lib && !(s->runtime_lib = strdup(o->runtime_lib)))
        goto fail;
    s->max_open = o->max_open > 0 ? o->max_open : DEFAULT_OPEN;
    s->opt.runtime_lib = s->runtime_lib;
    /* a member never falls back by itself: the set decides, and counts it */
    s->opt.flags = o->flags & ~(NEURONTE_NPU_ALLOW_FALLBACK | NEURONTE_NPU_FORCE_CPU);
    s->opt.core_mask = o->core_mask;
    s->opt.refine_margin = o->refine_margin;
    s->opt.cpu_net = s->net;
    if (o->flags & NEURONTE_NPU_FORCE_CPU) {
        s->backend = NEURONTE_NPU_CPU;
        say(s->reason, sizeof s->reason, "CPU requested");
    } else {
        s->backend = NEURONTE_NPU_RKNN;
        for (i = 0; i < s->count && !s->member[i].on_npu; i++)
            ;
        if (i == s->count)
            say(err, sizeof err, "the set has no compiled member");
        if (i == s->count || use_member(s, i, &opened, err, sizeof err)) {
            if (!(o->flags & NEURONTE_NPU_ALLOW_FALLBACK))
                goto fail;
            s->backend = NEURONTE_NPU_CPU_FALLBACK;
            say(s->reason, sizeof s->reason, "%s", err);
        }
    }
    say(reason, reason_len, "%s", s->reason);
    *out = s;
    return 0;
fail:
    free(data);
    say(reason, reason_len, "%s", err[0] ? err : "out of memory");
    neuronte_npu_set_close(s);
    return -1;
}

void neuronte_npu_set_close(neuronte_npu_set *s)
{
    int i;
    if (!s)
        return;
    for (i = 0; i < MAX_MEMBERS; i++) {
        close_member(s, &s->member[i]);
        free(s->member[i].meta);
        free(s->member[i].rknn);
    }
    neuronte_close(s->net);
    free(s->runtime_lib);
    free(s);
}

int neuronte_npu_set_backend(const neuronte_npu_set *s) { return s ? s->backend : 0; }
const char *neuronte_npu_set_fallback_reason(const neuronte_npu_set *s) { return s ? s->reason : ""; }

int neuronte_npu_set_cell(const neuronte_npu_set *s, int *w, int *h)
{
    if (!s)
        return -1;
    *w = s->cell_w;
    *h = s->cell_h;
    return 0;
}

/* ---- draw ---------------------------------------------------------------- */

/* The library draws U+FFFD for what is not a character. */
static uint32_t normal(uint32_t c)
{
    return c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF) ? NEURONTE_REPLACEMENT : c;
}

int neuronte_npu_set_member(const neuronte_npu_set *s, uint32_t scalar, int *on_npu)
{
    int i;
    if (!s)
        return -1;
    i = neuronte_route(s->net, scalar);
    if (on_npu)
        *on_npu = i >= 0 && s->backend == NEURONTE_NPU_RKNN && s->member[i].on_npu;
    return i;
}

int neuronte_npu_set_coverage(neuronte_npu_set *s, const uint32_t *scalars, int count, float *out,
                              struct neuronte_npu_set_stats *stats)
{
    struct neuronte_npu_set_stats local;
    size_t plane;
    uint64_t t0 = now_ns();
    uint32_t *part = NULL;
    float *buf = NULL;
    int *where = NULL, *at = NULL, rc = 0, i, j, m, start[MAX_MEMBERS + 1] = {0};
    if (!s || !scalars || !out || count < 0)
        return -1;
    if (!stats)
        stats = &local;
    memset(stats, 0, sizeof *stats);
    if (count == 0)
        return 0;
    plane = (size_t)s->cell_w * (size_t)s->cell_h;
    where = malloc((size_t)count * sizeof *where); /* glyph -> NPU member, or -1 */
    at = malloc((size_t)count * sizeof *at);       /* glyphs, grouped by member */
    part = malloc((size_t)count * sizeof *part);
    if (!where || !at || !part) {
        rc = NEURONTE_ERR_NOMEM;
        goto done;
    }
    for (i = 0; i < count; i++) {
        int npu;
        m = neuronte_npu_set_member(s, scalars[i], &npu);
        where[i] = npu ? m : -1;
        if (npu)
            start[m + 1]++;
        else {
            if ((rc = neuronte_coverage(s->net, scalars[i], s->cell_w, s->cell_h, 0, out + (size_t)i * plane)))
                goto done;
            stats->cpu_glyphs++;
        }
    }
    for (m = 0; m < s->count; m++)
        start[m + 1] += start[m];
    for (i = 0; i < count; i++)
        if (where[i] >= 0)
            at[start[where[i]]++] = i; /* start[m] ends as the end of group m */
    for (m = 0; m < s->count; m++) {
        int first = m ? start[m - 1] : 0, n = start[m] - first;
        struct neuronte_npu_timing tm;
        char err[256] = "";
        if (n <= 0)
            continue;
        if (!buf && !(buf = malloc((size_t)count * plane * sizeof *buf))) {
            rc = NEURONTE_ERR_NOMEM;
            goto done;
        }
        if ((rc = use_member(s, m, &stats->opened, err, sizeof err))) {
            say(s->reason, sizeof s->reason, "member %d: %s", m, err);
            goto done;
        }
        for (j = 0; j < n; j++)
            part[j] = normal(scalars[at[first + j]]);
        if ((rc = neuronte_npu_coverage(s->member[m].npu, part, n, buf, &tm)))
            goto done;
        for (j = 0; j < n; j++)
            memcpy(out + (size_t)at[first + j] * plane, buf + (size_t)j * plane, plane * sizeof *out);
        stats->npu_glyphs += n;
        stats->launches += tm.launches;
        stats->refined += tm.refined;
    }
done:
    free(where);
    free(at);
    free(part);
    free(buf);
    stats->total = now_ns() - t0;
    return rc;
}
