#pragma once
// code-predictor-graph.h: one static predictor graph per flavor and
// batch width, built lazily, allocated once, and replayed with an N
// code id upload per call. Positions, kv rows, and the causal mask
// bake in at build time because the frame cache layout repeats
// identically for every slot: the prefill always writes rows 0..1 and
// step g always appends at row g + 1.

#include "ggml-alloc.h"
#include "ggml.h"

struct CodePredGraph {
    struct ggml_context * ctx    = nullptr;
    struct ggml_cgraph *  gf     = nullptr;
    ggml_gallocr_t        galloc = nullptr;
    struct ggml_tensor *  ids_in = nullptr;  // [N] i32, one code id per slot
    struct ggml_tensor *  logits = nullptr;  // [Vg, N] f32
    int                   N      = 0;        // batch width this build covers
};

// Single fused graph covering all acoustic codebooks (prefill + 14 steps)
// with GPU-side top-k/top-p/multinomial sampling so the entire CodePredictor
// executes as one CUDA Graph launch with zero intermediate CPU<->GPU sync.
struct CodePredFusedGraph {
    struct ggml_context * ctx       = nullptr;
    struct ggml_cgraph *  gf        = nullptr;
    ggml_gallocr_t        galloc    = nullptr;
    struct ggml_tensor *  c0_in     = nullptr;  // [N] i32
    struct ggml_tensor *  u_in      = nullptr;  // [N, n_acoustic] f32
    struct ggml_tensor *  params_in = nullptr;  // [3, N] f32 {temp, top_k, top_p}
    struct ggml_tensor *  codes_out = nullptr;  // [N, n_acoustic] i32
    int                   N         = 0;
    int                   n_acoustic = 0;
};

static void code_predictor_graph_free(CodePredGraph * cp) {
    if (cp->galloc) {
        ggml_gallocr_free(cp->galloc);
        cp->galloc = nullptr;
    }
    if (cp->ctx) {
        ggml_free(cp->ctx);
        cp->ctx = nullptr;
    }
    cp->gf     = nullptr;
    cp->ids_in = nullptr;
    cp->logits = nullptr;
    cp->N      = 0;
}

static void code_predictor_fused_graph_free(CodePredFusedGraph * cp) {
    if (cp->galloc) {
        ggml_gallocr_free(cp->galloc);
        cp->galloc = nullptr;
    }
    if (cp->ctx) {
        ggml_free(cp->ctx);
        cp->ctx = nullptr;
    }
    cp->gf         = nullptr;
    cp->c0_in      = nullptr;
    cp->u_in       = nullptr;
    cp->params_in  = nullptr;
    cp->codes_out  = nullptr;
    cp->N          = 0;
    cp->n_acoustic = 0;
}
