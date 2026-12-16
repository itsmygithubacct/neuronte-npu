/* neuronte-npu: evaluate Neuronte distance networks on a Rockchip NPU.
 *
 * A compiled model covers one model set (one network, or a set of spatial
 * tiles), one cell size and one static batch. It is described by a .meta
 * file written by the exporter and compiled into an .rknn file.
 *
 * When the NPU cannot be used (no RKNPU device, no runtime library, a model
 * built for another platform, or a runtime error at open), the handle can
 * fall back to the reference CPU library with the same tiles. The active
 * backend is always reported; fallback results are CPU results.
 */
#ifndef NEURONTE_NPU_H
#define NEURONTE_NPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct neuronte_npu neuronte_npu;
struct neuronte; /* a handle of the reference CPU library */

enum neuronte_npu_backend {
    NEURONTE_NPU_RKNN = 1,         /* inference on the NPU */
    NEURONTE_NPU_CPU_FALLBACK = 2, /* the NPU was unavailable: reference CPU library */
    NEURONTE_NPU_CPU = 3,          /* the CPU path was requested explicitly */
};

enum neuronte_npu_flags {
    NEURONTE_NPU_ALLOW_FALLBACK = 1, /* fall back to the CPU instead of failing open */
    NEURONTE_NPU_FORCE_CPU = 2,      /* do not try the NPU */
    NEURONTE_NPU_ZERO_COPY = 4,      /* native-layout buffers, no runtime conversion */
    NEURONTE_NPU_NO_PIPELINE = 8,    /* host layer 1: do not overlap the next batch's fill with a run */
};

struct neuronte_npu_options {
    const char *meta_path;   /* required */
    const char *model_dir;   /* directory of the tile .nrt files named in the meta */
    const char *rknn_path;   /* compiled model; may be NULL with FORCE_CPU */
    const char *runtime_lib; /* librknnrt.so path; NULL searches the loader path */
    int flags;
    int core_mask;           /* RKNN core mask (1 = core 0, 2 = core 1, 4 = core 2, ...). 0 = automatic:
                              * core 0 when the RKNPU driver serves fewer than three cores (see
                              * neuronte_npu_info.npu_cores), else the runtime default; -1 = always
                              * the runtime default (no rknn_set_core_mask call). The runtime
                              * default spreads concurrent contexts over cores, and a job on a core
                              * whose interrupt the driver never registered hangs until the driver
                              * times out and resets the NPU. */
    unsigned init_flags;     /* extra rknn_init flags (RKNN_FLAG_*), for experiments; normally 0.
                              * Zero-copy handles always add the two DISABLE_FLUSH flags: the
                              * backend syncs its own buffers. */
    float refine_margin;     /* NPU path: recompute on the CPU every tile that has a pixel whose
                              * NPU coverage is within this distance of 0.5 (fp16 can flip
                              * pixels the CPU puts just past the threshold). 0 = the model's
                              * own margin (a "refine" line in its meta; none = off), > 0 =
                              * this margin, < 0 = off. */
    const struct neuronte *cpu_net; /* when set, the CPU paths use this open handle for every tile
                              * instead of opening the .nrt files; the caller keeps it open for
                              * the life of the neuronte_npu and closes it */
};

/* How an open handle evaluates. */
struct neuronte_npu_info {
    int layer1;         /* 0 CPU path, 1 layer 1 on the NPU, 2 layer 1 on the host (h1 input) */
    int zero_copy;      /* native-layout buffers bound with rknn_set_io_mem */
    int pipeline;       /* host fill of batch k+1 overlaps the NPU run of batch k */
    unsigned init_flags; /* flags given to rknn_init */
    float refine_margin; /* see neuronte_npu_options */
    int core_mask;      /* core mask applied with rknn_set_core_mask; 0 = runtime default */
    int npu_cores;      /* NPU cores whose completion interrupt the RKNPU driver registered
                         * (from /proc/interrupts); -1 = could not tell */
    int dtype;          /* NPU input type: 0 float32, 1 float16, 2 int8 (quantized model) */
};

/* Per-call stage times in nanoseconds. NPU stages are zero on the CPU path.
 * With the pipeline, `features` (the host fill) overlaps `run`, so the stage
 * sum can exceed `total`. */
struct neuronte_npu_timing {
    uint64_t features;  /* character features, or host layer 1, into the input buffer */
    uint64_t input;     /* rknn_inputs_set or cache sync to device (with the pipeline, the
                         * sync of batch k+1 runs on the fill thread and overlaps `run`) */
    uint64_t run;       /* rknn_run: the NPU executes the batch */
    uint64_t output;    /* rknn_outputs_get or cache sync from device */
    uint64_t assemble;  /* block coverage -> glyph masks (includes fp16 conversion) */
    uint64_t cpu_eval;  /* reference CPU evaluation: the CPU paths, or refined tiles */
    uint64_t total;
    int launches;       /* NPU runs for this call */
    int refined;        /* tiles recomputed on the CPU (refine_margin) */
};

int neuronte_npu_open(const struct neuronte_npu_options *opt, neuronte_npu **out, char *reason,
                      size_t reason_len);
void neuronte_npu_close(neuronte_npu *n);

int neuronte_npu_backend(const neuronte_npu *n);
const char *neuronte_npu_backend_name(int backend);
const char *neuronte_npu_fallback_reason(const neuronte_npu *n);
int neuronte_npu_batch(const neuronte_npu *n);
int neuronte_npu_cell(const neuronte_npu *n, int *w, int *h);
/* "api;driver" versions when the NPU is active, otherwise "". */
const char *neuronte_npu_versions(const neuronte_npu *n);
int neuronte_npu_info(const neuronte_npu *n, struct neuronte_npu_info *info);

/* Coverage for `count` scalars into out[count * cell_w * cell_h], row-major
 * per glyph, the same values neuronte_coverage gives for each tile. On the
 * NPU, counts above the batch run in several launches and a short final
 * batch is padded: a launch always computes a full batch. */
int neuronte_npu_coverage(neuronte_npu *n, const uint32_t *scalars, int count, float *out,
                          struct neuronte_npu_timing *timing);

/* ---- a whole Neuronte file --------------------------------------------- */

/* A set draws every character of one Neuronte file at one cell size. The
 * exporter (neuronte_npu.export_set) compiles each member the NPU can draw
 * and lists them in a .set file; the others (tiled, colour) are drawn by
 * the reference library. Characters go to members through the library's own
 * neuronte_route(), so a set draws what the file draws. */
typedef struct neuronte_npu_set neuronte_npu_set;

struct neuronte_npu_set_options {
    const char *set_path;    /* required; the compiled models are beside it */
    const char *net_path;    /* required: the weight file. Its SHA-256 must be the one the set was
                              * compiled from, so stale models are refused, never drawn */
    const char *runtime_lib; /* as in neuronte_npu_options, for every member */
    int flags;
    int core_mask;
    float refine_margin;
    int max_open;            /* most member models open at once; the least recently used is closed.
                              * 0 = 16 */
};

/* What one neuronte_npu_set_coverage call did. */
struct neuronte_npu_set_stats {
    int npu_glyphs;     /* drawn by compiled members on the NPU */
    int cpu_glyphs;     /* drawn by the CPU library: members marked cpu, or the whole set on the
                         * CPU paths */
    int launches;       /* NPU runs */
    int refined;        /* NPU glyphs recomputed on the CPU (refine_margin) */
    int opened;         /* member models opened during the call */
    uint64_t total;     /* nanoseconds */
};

/* Opens the weights and the first compiled member. If the NPU cannot be
 * used, fails, or with NEURONTE_NPU_ALLOW_FALLBACK draws the whole set on
 * the CPU and says so in neuronte_npu_set_backend/_fallback_reason. */
int neuronte_npu_set_open(const struct neuronte_npu_set_options *opt, neuronte_npu_set **out, char *reason,
                          size_t reason_len);
void neuronte_npu_set_close(neuronte_npu_set *s);
int neuronte_npu_set_backend(const neuronte_npu_set *s);
const char *neuronte_npu_set_fallback_reason(const neuronte_npu_set *s);
int neuronte_npu_set_cell(const neuronte_npu_set *s, int *w, int *h);
/* The member that draws `scalar`; *on_npu (may be NULL) tells whether it runs on the NPU. */
int neuronte_npu_set_member(const neuronte_npu_set *s, uint32_t scalar, int *on_npu);

/* Coverage for `count` scalars into out[count * cell_w * cell_h], in the
 * order given, the values neuronte_coverage gives with automatic samples. */
int neuronte_npu_set_coverage(neuronte_npu_set *s, const uint32_t *scalars, int count, float *out,
                              struct neuronte_npu_set_stats *stats);

#ifdef __cplusplus
}
#endif

#endif
