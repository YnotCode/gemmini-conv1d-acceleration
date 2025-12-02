#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini.h"
#include "include/gemmini_nn.h"

// ============================================================================
// Performance Profiling Structure
// ============================================================================

typedef struct {
    // CPU cycles
    uint64_t total_cycles;
    uint64_t layernorm_cycles;
    uint64_t conv1d_cycles;
    uint64_t gated_activation_cycles;

    // Gemmini hardware counters
    uint64_t matmul_cycles;
    uint64_t load_dma_cycles;
    uint64_t store_dma_cycles;
    uint64_t execute_cycles;

    // Per-block breakdown
    uint64_t mamba_block_cycles;
    uint64_t transformer_block_cycles;

    // Detailed Mamba matmul breakdown
    uint64_t mamba_in_proj_cycles;
    uint64_t mamba_out_proj_cycles;
    uint64_t mamba_resadd_cycles;

    // Detailed Transformer matmul breakdown
    uint64_t transformer_qkv_proj_cycles;
    uint64_t transformer_attn_matmul_cycles;
    uint64_t transformer_out_proj_cycles;
    uint64_t transformer_ffn1_cycles;
    uint64_t transformer_ffn2_cycles;
    uint64_t transformer_resadd_cycles;
} perf_counters_t;

static perf_counters_t perf;

// ============================================================================
// Helper Functions
// ============================================================================

// Integer tanh approximation using lookup or piecewise linear
static elem_t tanh_approx(acc_t x) {
    // Piecewise linear approximation scaled to int8 range
    // tanh(x) maps roughly [-4,4] -> [-1,1] 
    // Scale to [-127,127]
    if (x >= 127) return 127;
    if (x <= -127) return -127;
    // For int8, simple linear approximation in center region
    return (elem_t)(x);  // Simplified - adjust based on your quantization
}

// Integer sigmoid approximation
static elem_t sigmoid_approx(acc_t x) {
    // Piecewise approximation: sigmoid(x) ≈ 0.5(1 + tanh(x/2))
    // Map to [0, 127] for positive int8 range
    if (x >= 127) return 127;
    if (x <= -127) return 0;
    acc_t result = (x >> 1) + 64;  // Simple shift and offset
    if (result > 127) result = 127;
    if (result < 0) result = 0;
    return (elem_t)result;
}

// DISABLED LayerNorm - just pass through for benchmarking Gemmini performance
// In real models, you'd either have hardware support or use RMSNorm
static void layernorm_cpu(int num_rows, int row_size, const elem_t* input, elem_t* output) {
    uint64_t start = read_cycles();

    // Simple passthrough - just copy input to output
    // This eliminates CPU bottleneck so we can see pure Gemmini performance
    memcpy(output, input, num_rows * row_size * sizeof(elem_t));

    uint64_t end = read_cycles();
    perf.layernorm_cycles += (end - start);
}

// ============================================================================
// Conv1D using Gemmini Hardware Im2col (via tiled_conv_dw)
// ============================================================================
//
// Uses Gemmini's depthwise convolution which has HARDWARE IM2COL
// Much faster than CPU im2col!
void conv1d_depthwise_gemmini(
    int batch_size, int seq_len, int channels, int kernel_size,
    const elem_t * input,    // [batch][seq_len][channels]
    const elem_t * weights,  // [channels][kernel_size]
    const acc_t * bias,      // [channels]
    elem_t * output)         // [batch][seq_len][channels]
{
    uint64_t start = read_cycles();

    // Treat 1D conv as 2D with spatial dimension = seq_len × 1
    int in_row_dim = seq_len;
    int in_col_dim = 1;
    int out_row_dim = seq_len;
    int out_col_dim = 1;
    int stride = 1;
    int padding = kernel_size - 1;  // Causal padding
    int kernel_dim = kernel_size;

    // Auto-tiling parameters
    int batches = batch_size;
    int porows = out_row_dim;
    int pocols = out_col_dim;
    int krows = kernel_dim;
    int kcols = 1;

    // Call Gemmini's hardware-accelerated depthwise conv with HARDWARE IM2COL!
    tiled_conv_dw_with_ssm_mode(
        batch_size, in_row_dim, in_col_dim,
        channels, out_row_dim, out_col_dim,
        stride, padding, kernel_dim,
        batches, porows, pocols, krows, kcols,
        input, weights, bias, output,
        NO_ACTIVATION, ACC_SCALE_IDENTITY,
        1, 1, 0,  // No pooling
        WS,
        1); // MOD Use SSM Mode

    gemmini_fence();

    uint64_t end = read_cycles();
    perf.conv1d_cycles += (end - start);
}

// ============================================================================
// Gated activation: z = tanh(x1) * sigmoid(x2)
// ============================================================================
void gated_activation(
    int total_elems, int d_inner,
    const elem_t * input,   // [total_elems][2*d_inner]
    elem_t * output)        // [total_elems][d_inner]
{
    uint64_t start = read_cycles();

    // Flatten loops and unroll by 4 for better performance
    int total_outputs = total_elems * d_inner;
    int stride = 2 * d_inner;

    // Process 4 elements at a time
    int i;
    for (i = 0; i < total_outputs - 3; i += 4) {
        // Calculate base indices for each element
        int idx0 = i;
        int idx1 = i + 1;
        int idx2 = i + 2;
        int idx3 = i + 3;

        // Map to input indices (accounting for 2x width)
        int row0 = idx0 / d_inner;
        int col0 = idx0 % d_inner;
        int in0 = row0 * stride + col0;
        int gate0 = in0 + d_inner;

        int row1 = idx1 / d_inner;
        int col1 = idx1 % d_inner;
        int in1 = row1 * stride + col1;
        int gate1 = in1 + d_inner;

        int row2 = idx2 / d_inner;
        int col2 = idx2 % d_inner;
        int in2 = row2 * stride + col2;
        int gate2 = in2 + d_inner;

        int row3 = idx3 / d_inner;
        int col3 = idx3 % d_inner;
        int in3 = row3 * stride + col3;
        int gate3 = in3 + d_inner;

        // Process element 0
        acc_t tanh_val0 = tanh_approx(input[in0]);
        acc_t sig_val0 = sigmoid_approx(input[gate0]);
        acc_t result0 = (tanh_val0 * sig_val0) >> 7;
        result0 = (result0 > elem_t_max) ? elem_t_max : ((result0 < elem_t_min) ? elem_t_min : result0);

        // Process element 1
        acc_t tanh_val1 = tanh_approx(input[in1]);
        acc_t sig_val1 = sigmoid_approx(input[gate1]);
        acc_t result1 = (tanh_val1 * sig_val1) >> 7;
        result1 = (result1 > elem_t_max) ? elem_t_max : ((result1 < elem_t_min) ? elem_t_min : result1);

        // Process element 2
        acc_t tanh_val2 = tanh_approx(input[in2]);
        acc_t sig_val2 = sigmoid_approx(input[gate2]);
        acc_t result2 = (tanh_val2 * sig_val2) >> 7;
        result2 = (result2 > elem_t_max) ? elem_t_max : ((result2 < elem_t_min) ? elem_t_min : result2);

        // Process element 3
        acc_t tanh_val3 = tanh_approx(input[in3]);
        acc_t sig_val3 = sigmoid_approx(input[gate3]);
        acc_t result3 = (tanh_val3 * sig_val3) >> 7;
        result3 = (result3 > elem_t_max) ? elem_t_max : ((result3 < elem_t_min) ? elem_t_min : result3);

        // Store results
        output[idx0] = (elem_t)result0;
        output[idx1] = (elem_t)result1;
        output[idx2] = (elem_t)result2;
        output[idx3] = (elem_t)result3;
    }

    // Handle remaining elements
    for (; i < total_outputs; i++) {
        int row = i / d_inner;
        int col = i % d_inner;
        int in_idx = row * stride + col;
        int gate_idx = in_idx + d_inner;

        acc_t tanh_val = tanh_approx(input[in_idx]);
        acc_t sigmoid_val = sigmoid_approx(input[gate_idx]);
        acc_t result = (tanh_val * sigmoid_val) >> 7;

        if (result > elem_t_max) result = elem_t_max;
        if (result < elem_t_min) result = elem_t_min;

        output[i] = (elem_t)result;
    }

    uint64_t end = read_cycles();
    perf.gated_activation_cycles += (end - start);
}

// ============================================================================
// Mamba2 Block (Uses Gemmini Hardware Im2col)
// ============================================================================
void mamba2_block(
    int batch_size, int seq_len, int d_model, int d_inner, int kernel_size,
    const elem_t * input,
    elem_t * output,

    // Weights
    const elem_t * dw_conv_w,    // [d_model][kernel_size]
    const acc_t * dw_conv_b,     // [d_model]
    const elem_t * in_proj_w,    // [d_model][2*d_inner]
    const acc_t * in_proj_b,     // [2*d_inner]
    const elem_t * out_proj_w,   // [d_inner][d_model]
    const acc_t * out_proj_b,    // [d_model]

    // Buffers
    elem_t * ln_buf,             // [batch*seq_len][d_model]
    elem_t * conv_buf,           // [batch*seq_len][d_model]
    elem_t * proj_buf,           // [batch*seq_len][2*d_inner]
    elem_t * gated_buf,          // [batch*seq_len][d_inner]
    elem_t * out_buf)            // [batch*seq_len][d_model]
{
    uint64_t block_start = read_cycles();
    int total_tokens = batch_size * seq_len;

    // 1. LayerNorm: ln_buf = LN(input)
    layernorm_cpu(total_tokens, d_model, input, ln_buf);

    // 2. Depthwise Conv1D using Gemmini HARDWARE IM2COL
    //    conv_buf = DWConv(ln_buf)
    conv1d_depthwise_gemmini(batch_size, seq_len, d_model, kernel_size,
        ln_buf, dw_conv_w, dw_conv_b, conv_buf);

    // 3. Input projection: proj_buf = conv_buf @ in_proj_w + in_proj_b
    uint64_t in_proj_start = read_cycles();
    tiled_matmul_auto(total_tokens, 2 * d_inner, d_model,
        conv_buf, in_proj_w,
        in_proj_b, proj_buf,
        d_model, 2 * d_inner, 0, 2 * d_inner,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
        NO_ACTIVATION, ACC_SCALE_IDENTITY, 0,
        true, false, false, false, false, 0, WS);
    gemmini_fence();
    perf.mamba_in_proj_cycles += (read_cycles() - in_proj_start);

    // 4. Gated activation: gated_buf = tanh(proj[:,:d_inner]) * sigmoid(proj[:,d_inner:])
    gated_activation(total_tokens, d_inner, proj_buf, gated_buf);

    // 5. Output projection: out_buf = gated_buf @ out_proj_w + out_proj_b
    uint64_t out_proj_start = read_cycles();
    tiled_matmul_auto(total_tokens, d_model, d_inner,
        gated_buf, out_proj_w,
        out_proj_b, out_buf,
        d_inner, d_model, 0, d_model,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
        NO_ACTIVATION, ACC_SCALE_IDENTITY, 0,
        false, false, false, false, false, 0, WS);
    gemmini_fence();
    perf.mamba_out_proj_cycles += (read_cycles() - out_proj_start);

    // 6. Residual: output = input + out_buf
    uint64_t resadd_start = read_cycles();
    tiled_resadd_auto(total_tokens, d_model,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, ACC_SCALE_IDENTITY,
        input, out_buf, output,
        false, WS);
    gemmini_fence();
    perf.mamba_resadd_cycles += (read_cycles() - resadd_start);

    uint64_t block_end = read_cycles();
    perf.mamba_block_cycles += (block_end - block_start);
}

// ============================================================================
// Transformer Block
// ============================================================================
void transformer_block(
    int batch_size, int seq_len, int d_model, int n_heads, int d_ff,
    const elem_t * input,
    elem_t * output,
    
    // Weights
    const elem_t * qkv_w,        // [d_model][3*d_model]
    const acc_t * qkv_b,         // [3*d_model]
    const elem_t * proj_w,       // [d_model][d_model]
    const acc_t * proj_b,        // [d_model]
    const elem_t * ff1_w,        // [d_model][d_ff]
    const acc_t * ff1_b,         // [d_ff]
    const elem_t * ff2_w,        // [d_ff][d_model]
    const acc_t * ff2_b,         // [d_model]
    
    // Buffers
    elem_t * ln1_buf,            // [batch*seq_len][d_model]
    elem_t * qkv_buf,            // [batch*seq_len][3*d_model]
    elem_t * Q_buf,              // [batch*seq_len][d_model]
    elem_t * K_buf,              // [batch*seq_len][d_model]
    elem_t * V_buf,              // [batch*seq_len][d_model]
    elem_t * attn_buf,           // [batch*n_heads][seq_len][seq_len]
    elem_t * ctx_buf,            // [batch*seq_len][d_model]
    elem_t * resid1_buf,         // [batch*seq_len][d_model]
    elem_t * ln2_buf,            // [batch*seq_len][d_model]
    elem_t * ff_buf,             // [batch*seq_len][d_ff]
    elem_t * out_buf)            // [batch*seq_len][d_model]
{
    uint64_t block_start = read_cycles();
    int total_tokens = batch_size * seq_len;
    int d_head = d_model / n_heads;

    // 1. LayerNorm
    layernorm_cpu(total_tokens, d_model, input, ln1_buf);

    // 2. QKV projection
    uint64_t qkv_start = read_cycles();
    tiled_matmul_auto(total_tokens, 3 * d_model, d_model,
        ln1_buf, qkv_w,
        qkv_b, qkv_buf,
        d_model, 3 * d_model, 0, 3 * d_model,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
        NO_ACTIVATION, ACC_SCALE_IDENTITY, 0,
        true, false, false, false, false, 0, WS);
    gemmini_fence();
    perf.transformer_qkv_proj_cycles += (read_cycles() - qkv_start);

    // 3. Split QKV and reshape for multi-head attention
    // Copy Q, K, V to separate buffers for easier indexing
    for (int i = 0; i < total_tokens; i++) {
        memcpy(Q_buf + i * d_model, qkv_buf + i * 3 * d_model, d_model * sizeof(elem_t));
        memcpy(K_buf + i * d_model, qkv_buf + i * 3 * d_model + d_model, d_model * sizeof(elem_t));
        memcpy(V_buf + i * d_model, qkv_buf + i * 3 * d_model + 2 * d_model, d_model * sizeof(elem_t));
    }

    // 4. Multi-head attention
    uint64_t attn_start = read_cycles();
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < n_heads; h++) {
            // Pointers to Q, K, V for this head
            elem_t * Q = Q_buf + b * seq_len * d_model + h * d_head;
            elem_t * K = K_buf + b * seq_len * d_model + h * d_head;
            elem_t * V = V_buf + b * seq_len * d_model + h * d_head;
            elem_t * attn = attn_buf + (b * n_heads + h) * seq_len * seq_len;

            // attn = softmax(Q @ K^T / sqrt(d_head))
            tiled_matmul_auto(seq_len, seq_len, d_head,
                Q, K,
                NULL, attn,
                d_model, d_model, 0, seq_len,
                MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                SOFTMAX, ACC_SCALE_IDENTITY, ACC_SCALE_IDENTITY,
                false, false, true, false, false, 0, WS);
            gemmini_fence();

            // ctx = attn @ V
            elem_t * ctx = ctx_buf + b * seq_len * d_model + h * d_head;
            tiled_matmul_auto(seq_len, d_head, seq_len,
                attn, V,
                NULL, ctx,
                seq_len, d_model, 0, d_model,
                MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                NO_ACTIVATION, ACC_SCALE_IDENTITY, 0,
                false, false, false, false, false, 0, WS);
            gemmini_fence();
        }
    }
    perf.transformer_attn_matmul_cycles += (read_cycles() - attn_start);

    // 5. Output projection
    uint64_t out_proj_start = read_cycles();
    tiled_matmul_auto(total_tokens, d_model, d_model,
        ctx_buf, proj_w,
        proj_b, out_buf,
        d_model, d_model, 0, d_model,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
        NO_ACTIVATION, ACC_SCALE_IDENTITY, 0,
        false, false, false, false, false, 0, WS);
    gemmini_fence();
    perf.transformer_out_proj_cycles += (read_cycles() - out_proj_start);

    // 6. First residual
    uint64_t resadd1_start = read_cycles();
    tiled_resadd_auto(total_tokens, d_model,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, ACC_SCALE_IDENTITY,
        input, out_buf, resid1_buf,
        false, WS);
    gemmini_fence();
    perf.transformer_resadd_cycles += (read_cycles() - resadd1_start);

    // 7. Second LayerNorm
    layernorm_cpu(total_tokens, d_model, resid1_buf, ln2_buf);

    // 8. FFN: ff_buf = GELU(ln2_buf @ ff1_w + ff1_b)
    uint64_t ffn1_start = read_cycles();
    tiled_matmul_auto(total_tokens, d_ff, d_model,
        ln2_buf, ff1_w,
        ff1_b, ff_buf,
        d_model, d_ff, 0, d_ff,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
        IGELU, ACC_SCALE_IDENTITY, ACC_SCALE_IDENTITY,
        true, false, false, false, false, 0, WS);
    gemmini_fence();
    perf.transformer_ffn1_cycles += (read_cycles() - ffn1_start);

    // 9. out_buf = ff_buf @ ff2_w + ff2_b
    uint64_t ffn2_start = read_cycles();
    tiled_matmul_auto(total_tokens, d_model, d_ff,
        ff_buf, ff2_w,
        ff2_b, out_buf,
        d_ff, d_model, 0, d_model,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
        NO_ACTIVATION, ACC_SCALE_IDENTITY, 0,
        false, false, false, false, false, 0, WS);
    gemmini_fence();
    perf.transformer_ffn2_cycles += (read_cycles() - ffn2_start);

    // 10. Second residual
    uint64_t resadd2_start = read_cycles();
    tiled_resadd_auto(total_tokens, d_model,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, ACC_SCALE_IDENTITY,
        resid1_buf, out_buf, output,
        false, WS);
    gemmini_fence();
    perf.transformer_resadd_cycles += (read_cycles() - resadd2_start);

    uint64_t block_end = read_cycles();
    perf.transformer_block_cycles += (block_end - block_start);
}

// ============================================================================
// Full Hybrid Model
// ============================================================================

// Fixed-size configuration - SCALED UP FURTHER to reduce CPU gated activation overhead
#define BATCH_SIZE 1
#define SEQ_LEN 128        // 4x increase - much more parallelism for Gemmini
#define D_MODEL 256        // 2x increase - larger matmuls (8x total with seq_len)
#define N_HEADS 8          // 2x increase (head_dim stays at 32)
#define D_FF 1024          // 4x D_MODEL - standard FFN expansion
#define D_INNER 256        // Matches D_MODEL for Mamba
#define KERNEL_SIZE 5      // Keep same
#define NUM_LAYERS 2       // Keep at 2 to avoid LayerNorm overhead
#define NUM_MAMBA_LAYERS 1 // 1 Mamba block
#define NUM_TRANS_LAYERS 1 // 1 Transformer block

// Weights - normally these would be loaded from memory
// Mamba weights (1 layer)
static const elem_t mamba_dw_w[NUM_MAMBA_LAYERS][D_MODEL][KERNEL_SIZE];
static const acc_t mamba_dw_b[NUM_MAMBA_LAYERS][D_MODEL];
static const elem_t mamba_in_proj_w[NUM_MAMBA_LAYERS][D_MODEL][2*D_INNER];
static const acc_t mamba_in_proj_b[NUM_MAMBA_LAYERS][2*D_INNER];
static const elem_t mamba_out_proj_w[NUM_MAMBA_LAYERS][D_INNER][D_MODEL];
static const acc_t mamba_out_proj_b[NUM_MAMBA_LAYERS][D_MODEL];

// Transformer weights (1 layer)
static const elem_t trans_qkv_w[NUM_TRANS_LAYERS][D_MODEL][3*D_MODEL];
static const acc_t trans_qkv_b[NUM_TRANS_LAYERS][3*D_MODEL];
static const elem_t trans_proj_w[NUM_TRANS_LAYERS][D_MODEL][D_MODEL];
static const acc_t trans_proj_b[NUM_TRANS_LAYERS][D_MODEL];
static const elem_t trans_ff1_w[NUM_TRANS_LAYERS][D_MODEL][D_FF];
static const acc_t trans_ff1_b[NUM_TRANS_LAYERS][D_FF];
static const elem_t trans_ff2_w[NUM_TRANS_LAYERS][D_FF][D_MODEL];
static const acc_t trans_ff2_b[NUM_TRANS_LAYERS][D_MODEL];

// Buffers
static elem_t work_buf1[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t work_buf2[BATCH_SIZE * SEQ_LEN][D_MODEL];

// Mamba buffers
static elem_t mamba_ln[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t mamba_conv[BATCH_SIZE * SEQ_LEN][D_MODEL];  // Restored for conv output
static elem_t mamba_proj[BATCH_SIZE * SEQ_LEN][2*D_INNER];
static elem_t mamba_gated[BATCH_SIZE * SEQ_LEN][D_INNER];
static elem_t mamba_out[BATCH_SIZE * SEQ_LEN][D_MODEL];

// Transformer buffers
static elem_t trans_ln1[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t trans_qkv[BATCH_SIZE * SEQ_LEN][3*D_MODEL];
static elem_t trans_Q[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t trans_K[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t trans_V[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t trans_attn[BATCH_SIZE * N_HEADS][SEQ_LEN][SEQ_LEN];
static elem_t trans_ctx[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t trans_resid1[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t trans_ln2[BATCH_SIZE * SEQ_LEN][D_MODEL];
static elem_t trans_ff[BATCH_SIZE * SEQ_LEN][D_FF];
static elem_t trans_out[BATCH_SIZE * SEQ_LEN][D_MODEL];

uint64_t run_hybrid_model(elem_t *input, elem_t *output) {
    int batch_size = BATCH_SIZE;
    int seq_len = SEQ_LEN;
    int d_model = D_MODEL;
    int n_heads = N_HEADS;
    int d_ff = D_FF;
    int d_inner = D_INNER;
    int kernel_size = KERNEL_SIZE;
    int num_layers = NUM_LAYERS;

    // Initialize performance counters
    memset(&perf, 0, sizeof(perf_counters_t));

    // Configure Gemmini hardware counters
    counter_reset();
    counter_configure(0, EXE_ACTIVE_CYCLE);      // Execution active cycles
    counter_configure(1, LOAD_ACTIVE_CYCLE);     // Load DMA active cycles
    counter_configure(2, STORE_ACTIVE_CYCLE);    // Store DMA active cycles
    counter_configure(3, LOOP_MATMUL_ACTIVE_CYCLES); // Matmul cycles

    uint64_t start = read_cycles();

    // Copy input
    memcpy(work_buf1, input, batch_size * seq_len * d_model * sizeof(elem_t));

    // Process 2 layers: 1 Mamba block + 1 Transformer block
    // Mamba block
    mamba2_block(batch_size, seq_len, d_model, d_inner, kernel_size,
        (elem_t*)work_buf1, (elem_t*)work_buf2,
        (elem_t*)mamba_dw_w[0], mamba_dw_b[0],
        (elem_t*)mamba_in_proj_w[0], mamba_in_proj_b[0],
        (elem_t*)mamba_out_proj_w[0], mamba_out_proj_b[0],
        (elem_t*)mamba_ln, (elem_t*)mamba_conv, (elem_t*)mamba_proj,
        (elem_t*)mamba_gated, (elem_t*)mamba_out);

    // Transformer block
    transformer_block(batch_size, seq_len, d_model, n_heads, d_ff,
        (elem_t*)work_buf2, (elem_t*)work_buf1,
        (elem_t*)trans_qkv_w[0], trans_qkv_b[0],
        (elem_t*)trans_proj_w[0], trans_proj_b[0],
        (elem_t*)trans_ff1_w[0], trans_ff1_b[0],
        (elem_t*)trans_ff2_w[0], trans_ff2_b[0],
        (elem_t*)trans_ln1, (elem_t*)trans_qkv,
        (elem_t*)trans_Q, (elem_t*)trans_K, (elem_t*)trans_V,
        (elem_t*)trans_attn, (elem_t*)trans_ctx, (elem_t*)trans_resid1,
        (elem_t*)trans_ln2, (elem_t*)trans_ff, (elem_t*)trans_out);

    // Final LayerNorm
    layernorm_cpu(batch_size * seq_len, d_model, (elem_t*)work_buf1, output);

    uint64_t end = read_cycles();
    perf.total_cycles = end - start;

    // Read Gemmini hardware counters
    gemmini_fence();  // Ensure all operations complete
    counter_snapshot_take();
    perf.execute_cycles = counter_read(0);
    perf.load_dma_cycles = counter_read(1);
    perf.store_dma_cycles = counter_read(2);
    perf.matmul_cycles = counter_read(3);

    return perf.total_cycles;
}

// ============================================================================
// Performance Reporting
// ============================================================================

void print_performance_report() {
    printf("\n");
    printf("=================================================================\n");
    printf("                  PERFORMANCE PROFILE REPORT                     \n");
    printf("=================================================================\n");
    printf("\n");

    // Overall timing
    printf("OVERALL TIMING:\n");
    printf("  Total cycles:              %llu\n", perf.total_cycles);
    printf("\n");

    // Helper macro to calculate and print percentage using integer arithmetic
    // Calculates (value * 1000) / total to get tenths of percent
    #define PRINT_PERCENT(value) do { \
        uint64_t pct_x10 = ((value) * 1000) / perf.total_cycles; \
        printf("%llu.%llu%%", pct_x10 / 10, pct_x10 % 10); \
    } while(0)

    // Block-level breakdown
    printf("TOP-LEVEL BREAKDOWN:\n");
    printf("  Mamba block (1x):          %llu cycles (", perf.mamba_block_cycles);
    PRINT_PERCENT(perf.mamba_block_cycles);
    printf(")\n");

    printf("  Transformer block (1x):    %llu cycles (", perf.transformer_block_cycles);
    PRINT_PERCENT(perf.transformer_block_cycles);
    printf(")\n");

    uint64_t other = perf.total_cycles - perf.mamba_block_cycles - perf.transformer_block_cycles;
    printf("  Other (final LN, etc):     %llu cycles (", other);
    PRINT_PERCENT(other);
    printf(")\n");
    printf("\n");

    // Mamba block detailed breakdown (showing what's INSIDE the mamba block time)
    printf("MAMBA BLOCK BREAKDOWN (inside the %llu cycles above):\n", perf.mamba_block_cycles);

    #define PRINT_MAMBA_PERCENT(value) do { \
        uint64_t pct_x10 = ((value) * 1000) / perf.mamba_block_cycles; \
        printf("%llu.%llu%%", pct_x10 / 10, pct_x10 % 10); \
    } while(0)

    // Calculate Mamba LayerNorm time (2 calls, one per block)
    // We'll estimate based on total LN cycles proportionally
    printf("  LayerNorm (CPU):           (part of block time)\n");
    printf("  Conv1D (Gemmini):          %llu cycles (", perf.conv1d_cycles);
    PRINT_MAMBA_PERCENT(perf.conv1d_cycles);
    printf(" of mamba)\n");

    printf("  Input Projection:          %llu cycles (", perf.mamba_in_proj_cycles);
    PRINT_MAMBA_PERCENT(perf.mamba_in_proj_cycles);
    printf(" of mamba)\n");

    printf("  Gated Activation (CPU):    %llu cycles (", perf.gated_activation_cycles);
    PRINT_MAMBA_PERCENT(perf.gated_activation_cycles);
    printf(" of mamba)\n");

    printf("  Output Projection:         %llu cycles (", perf.mamba_out_proj_cycles);
    PRINT_MAMBA_PERCENT(perf.mamba_out_proj_cycles);
    printf(" of mamba)\n");

    printf("  Residual Add:              %llu cycles (", perf.mamba_resadd_cycles);
    PRINT_MAMBA_PERCENT(perf.mamba_resadd_cycles);
    printf(" of mamba)\n");

    #undef PRINT_MAMBA_PERCENT
    printf("\n");

    // Transformer block detailed breakdown
    printf("TRANSFORMER BLOCK BREAKDOWN (inside the %llu cycles above):\n", perf.transformer_block_cycles);

    #define PRINT_TRANS_PERCENT(value) do { \
        uint64_t pct_x10 = ((value) * 1000) / perf.transformer_block_cycles; \
        printf("%llu.%llu%%", pct_x10 / 10, pct_x10 % 10); \
    } while(0)

    printf("  LayerNorm (CPU, 2x):       (part of block time)\n");
    printf("  QKV Projection:            %llu cycles (", perf.transformer_qkv_proj_cycles);
    PRINT_TRANS_PERCENT(perf.transformer_qkv_proj_cycles);
    printf(" of trans)\n");

    printf("  Attention Matmuls:         %llu cycles (", perf.transformer_attn_matmul_cycles);
    PRINT_TRANS_PERCENT(perf.transformer_attn_matmul_cycles);
    printf(" of trans)\n");

    printf("  Output Projection:         %llu cycles (", perf.transformer_out_proj_cycles);
    PRINT_TRANS_PERCENT(perf.transformer_out_proj_cycles);
    printf(" of trans)\n");

    printf("  FFN Layer 1 (GELU):        %llu cycles (", perf.transformer_ffn1_cycles);
    PRINT_TRANS_PERCENT(perf.transformer_ffn1_cycles);
    printf(" of trans)\n");

    printf("  FFN Layer 2:               %llu cycles (", perf.transformer_ffn2_cycles);
    PRINT_TRANS_PERCENT(perf.transformer_ffn2_cycles);
    printf(" of trans)\n");

    printf("  Residual Adds:             %llu cycles (", perf.transformer_resadd_cycles);
    PRINT_TRANS_PERCENT(perf.transformer_resadd_cycles);
    printf(" of trans)\n");

    #undef PRINT_TRANS_PERCENT
    printf("\n");

    // Overall stats
    printf("OVERALL STATISTICS:\n");
    printf("  Total LayerNorm (CPU):     %llu cycles (", perf.layernorm_cycles);
    PRINT_PERCENT(perf.layernorm_cycles);
    printf(")\n");

    printf("  Total Gated Act (CPU):     %llu cycles (", perf.gated_activation_cycles);
    PRINT_PERCENT(perf.gated_activation_cycles);
    printf(")\n");
    printf("\n");

    // Gemmini hardware stats
    printf("GEMMINI HARDWARE UNIT ACTIVITY (cumulative, can overlap):\n");
    printf("  Matmul unit cycles:        %llu\n", perf.matmul_cycles);
    printf("  Execute unit cycles:       %llu\n", perf.execute_cycles);
    printf("  Load DMA cycles:           %llu\n", perf.load_dma_cycles);
    printf("  Store DMA cycles:          %llu\n", perf.store_dma_cycles);
    printf("\n");

    // Calculate unaccounted time
    uint64_t measured_ops = perf.conv1d_cycles + perf.mamba_in_proj_cycles +
                            perf.mamba_out_proj_cycles + perf.mamba_resadd_cycles +
                            perf.transformer_qkv_proj_cycles + perf.transformer_attn_matmul_cycles +
                            perf.transformer_out_proj_cycles + perf.transformer_ffn1_cycles +
                            perf.transformer_ffn2_cycles + perf.transformer_resadd_cycles +
                            perf.layernorm_cycles + perf.gated_activation_cycles;
    uint64_t unaccounted = perf.total_cycles - measured_ops;

    printf("SANITY CHECK:\n");
    printf("  Sum of measured ops:       %llu cycles\n", measured_ops);
    printf("  Unaccounted (memcpy, etc): %llu cycles (", unaccounted);
    PRINT_PERCENT(unaccounted);
    printf(")\n");
    printf("\n");

    printf("=================================================================\n");
    printf("\n");

    #undef PRINT_PERCENT
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char * argv[]) {
#ifndef BAREMETAL
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        exit(1);
    }
#endif

    gemmini_flush(0);

    static elem_t input[BATCH_SIZE][SEQ_LEN][D_MODEL];
    static elem_t output[BATCH_SIZE][SEQ_LEN][D_MODEL];

    printf("\n");
    printf("=================================================================\n");
    printf("    Hybrid Model - LAYERNORM DISABLED - Pure Gemmini Benchmark   \n");
    printf("=================================================================\n");
    printf("\n");
    printf("MODEL CONFIGURATION:\n");
    printf("  Batch Size:        %d\n", BATCH_SIZE);
    printf("  Sequence Length:   %d (2x larger!)\n", SEQ_LEN);
    printf("  Model Dimension:   %d (2x larger!)\n", D_MODEL);
    printf("  Attention Heads:   %d\n", N_HEADS);
    printf("  FFN Dimension:     %d\n", D_FF);
    printf("  Inner Dimension:   %d\n", D_INNER);
    printf("  Kernel Size:       %d\n", KERNEL_SIZE);
    printf("  Total Layers:      %d (1 Mamba + 1 Transformer)\n", NUM_LAYERS);
    printf("\n");
    printf("NOTE: LayerNorm replaced with memcpy to benchmark Gemmini!\n");
    printf("\n");
    printf("Running model inference...\n");

    uint64_t cycles = run_hybrid_model((elem_t*)input, (elem_t*)output);

    printf("Model execution completed!\n");

    // Print detailed performance report
    print_performance_report();

    exit(0);
}