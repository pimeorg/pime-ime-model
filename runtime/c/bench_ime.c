/*
 * bench_ime.c - Native C11 CPU latency, memory, parity & interactive IME test suite
 */

#include "ime_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}
static double peak_rss_mb(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static double peak_rss_mb(void) { return 0.0; }
#endif

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.imebin> [--parity]\n", argv[0]);
        return 1;
    }

    double t0 = now_ms();
    ime_model_t *m = ime_model_load_file(argv[1]);
    double t_load = now_ms() - t0;
    if (!m) {
        fprintf(stderr, "Failed to load %s\n", argv[1]);
        return 1;
    }

    ime_model_info_t info;
    ime_model_get_info(m, &info);
    printf("=== IME Native C11 Runtime Benchmark ===\n");
    printf("Model     : %s\n", argv[1]);
    printf("Config    : vocab=%u emb=%u hidden=%u layers=%u heads=%u/%u ffn=%u quant=%s\n",
           info.vocab_size, info.emb_dim, info.hidden_dim, info.n_layers,
           info.n_heads, info.n_kv_heads, info.ffn_dim,
           info.quant_mode == 2 ? "Q4_G32+W8" : "W8");
    printf("Cold mmap : %.3f ms\n", t_load);

    ime_ctx_t *ctx = ime_ctx_create(m);

    /* Optional exact numerical parity test against PyTorch (fixed token IDs [1, 6, 100, 200, 300, 400, 500]) */
    if (argc >= 3 && strcmp(argv[2], "--parity") == 0) {
        uint16_t pids[7] = {1, 6, 100, 200, 300, 400, 500};
        ime_ctx_feed_tokens(ctx, pids, 7);
        const float *lg = ime_ctx_last_logits(ctx);
        printf("PARITY_LOGITS:");
        for (int i = 0; i < 8; i++) printf(" %.6f", lg[i]);
        printf("\n");
        ime_ctx_reset(ctx);
    }

    /* 1. Single-step decode latency benchmark (context len ~24..88 realistic typing) */
    uint16_t dummy_tok = 100;
    int warmup = 10, iters = 64;
    ime_ctx_feed_text(ctx, "今天下午开完会之后帮我 review 一下这个 Python 脚本", IME_TOK_APP_CODE);
    for (int i = 0; i < warmup; i++) {
        ime_ctx_feed_tokens(ctx, &dummy_tok, 1);
    }
    ime_ctx_reset(ctx);
    ime_ctx_feed_text(ctx, "今天下午开完会之后帮我 review 一下这个 Python 脚本", IME_TOK_APP_CODE);
    double s_dec = now_ms();
    for (int i = 0; i < iters; i++) {
        ime_ctx_feed_tokens(ctx, &dummy_tok, 1);
    }
    double sum_ms = now_ms() - s_dec;
    printf("Single-step CPU decode (full-vocab logits): %.3f ms/token (%.0f tok/s)\n",
           sum_ms / iters, 1000.0 / (sum_ms / iters));

    /* 2. Prefix-Tree Rescoring benchmark (10 mixed CN+EN candidates) */
    const char *cands[10] = {
        " Python", "朋友", "拼音", "配置", "评价",
        " PyTorch", " PR", " PDF", "平台", "苹果"
    };
    float scores[10];
    ime_ctx_reset(ctx);
    ime_ctx_feed_text(ctx, "我准备用", IME_TOK_APP_CODE);
    double s_tree = now_ms();
    int tree_nodes = 0;
    for (int i = 0; i < 50; i++) {
        tree_nodes = ime_score_candidates(ctx, cands, 10, 0.0f, 0, scores);
    }
    double tree_ms = (now_ms() - s_tree) / 50.0;
    printf("Prefix-Tree Rescore (10 cands, %d shared nodes): %.3f ms\n", tree_nodes, tree_ms);

    /* 3. Interactive prediction showcase */
    const char *prompts[5] = {
        "今天天气真",
        "帮我 review 一下这个",
        "我用",
        "Docker 容器起不来，看下",
        "Let's deploy the new"
    };
    int doms[5] = {IME_TOK_APP_IM, IME_TOK_APP_CODE, IME_TOK_APP_CODE, IME_TOK_APP_CODE, IME_TOK_APP_CODE};

    printf("\n=== Live Predictions & Ghost-Text ===\n");
    for (int i = 0; i < 5; i++) {
        ime_ctx_reset(ctx);
        ime_ctx_feed_text(ctx, prompts[i], doms[i]);
        ime_pred_t preds[5];
        ime_predict_next(ctx, 5, preds, 0);
        char ghost[128];
        ime_predict_ghost(ctx, 6, ghost, sizeof(ghost));
        printf("Prompt: \"%s\"\n  Top5 : ", prompts[i]);
        for (int k = 0; k < 5; k++) printf("[%s %.1f%%] ", preds[k].text, preds[k].prob * 100.0f);
        printf("\n  Ghost: \"%s\"\n", ghost);
    }

    /* 4. FIM cursor-middle editing test */
    ime_ctx_set_fim(ctx, "今天下午去", "喝杯咖啡", IME_TOK_APP_IM);
    ime_pred_t fim_preds[5];
    ime_predict_next(ctx, 5, fim_preds, 0);
    printf("\n=== Cursor FIM Test: \"今天下午去[CURSOR]喝杯咖啡\" ===\n  Top5 : ");
    for (int k = 0; k < 5; k++) printf("[%s %.1f%%] ", fim_preds[k].text, fim_preds[k].prob * 100.0f);
    printf("\n");

    /* 5. Backspace rollback check */
    ime_ctx_reset(ctx);
    ime_ctx_feed_text(ctx, "我用 Python", IME_TOK_APP_CODE);
    int len_before = ime_ctx_len(ctx);
    double s_rb = now_ms();
    ime_ctx_rollback(ctx, 1);
    double rb_ms = now_ms() - s_rb;
    printf("\nBackspace rollback (%d -> %d tokens): %.3f ms\n", len_before, ime_ctx_len(ctx), rb_ms);
    printf("Peak Process RSS: %.2f MB\n", peak_rss_mb());

    ime_ctx_free(ctx);
    ime_model_free(m);
    return 0;
}
