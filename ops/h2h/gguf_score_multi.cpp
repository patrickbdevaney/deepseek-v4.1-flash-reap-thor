// H2H-ISTA scorer: ops/gguf/gguf_score.cpp with the model loaded ONCE for many rows (SPRINT_LOG 12-07 H2H-ISTA
// implementation note). Per row the computation is gguf_score's, line for line: a FRESH llama_context (n_ctx,
// n_batch = n_ubatch = 512, n_seq_max 1), positions 0..n-1 in 512-token chunks with logits for every position, and the
// logits of positions 0..n-2 streamed as raw f32 [n-1, n_vocab] to the row's FIFO. Only the model load is shared.
//   gguf_score_multi model ngl n_ctx        then one command per stdin line: "<tokens.txt> <out_fifo>"
//   stdout per row: "OK <written>" or "ERR <msg>"; "READY <n_vocab>" after the load; exits on EOF.
// Build glue: -DH2H_UPSTREAM sets load_mode = NONE and lazy_mode = ON explicitly. Upstream b11870 resolves lazy AUTO to
// OFF on an integrated GPU (Thor), which would read the 110.6 GB Engram table into RAM. load_mode NONE: the backbone
// shards are read with plain sequential reads (mmap page faults over the Seagate's fuseblk mount are far slower,
// measured 12-07); the lazy Engram tensor is still mapped (llama-model-loader init_mappings maps lazy files always).
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static int score_row(llama_model * model, int n_ctx, const std::string & tok_path, const std::string & out_path, std::string & err) {
    std::vector<llama_token> toks;
    FILE * ft = fopen(tok_path.c_str(), "r");
    if (!ft) { err = "cannot open tokens"; return -1; }
    int v;
    while (fscanf(ft, "%d", &v) == 1) toks.push_back(v);
    fclose(ft);
    const int n = (int) toks.size();
    if (n < 2 || n > n_ctx) { err = "row length outside [2, n_ctx]"; return -1; }
    llama_context_params cp = llama_context_default_params();
    const int CH = 512;
    cp.n_ctx = n_ctx; cp.n_batch = CH; cp.n_ubatch = CH; cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { err = "ctx failed"; return -1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * fo = fopen(out_path.c_str(), "wb");
    if (!fo) { llama_free(ctx); err = "cannot open out"; return -1; }
    llama_batch b = llama_batch_init(CH, 0, 1);
    int written = 0, rc = 0;
    for (int s = 0; s < n && rc == 0; s += CH) {
        const int m = (n - s < CH) ? n - s : CH;
        for (int j = 0; j < m; j++) {
            b.token[j] = toks[s + j]; b.pos[j] = s + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1;
        }
        b.n_tokens = m;
        if (llama_decode(ctx, b) != 0) { err = "decode failed at " + std::to_string(s); rc = -1; break; }
        for (int j = 0; j < m && s + j < n - 1; j++) {
            if (fwrite(llama_get_logits_ith(ctx, j), sizeof(float), nv, fo) != (size_t) nv) { err = "write failed"; rc = -1; break; }
            written++;
        }
    }
    fclose(fo);
    llama_batch_free(b);
    llama_free(ctx);
    return rc == 0 ? written : -1;
}

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s model ngl n_ctx  (rows on stdin: tokens.txt out_fifo)\n", argv[0]); return 2; }
    const int ngl = atoi(argv[2]), n_ctx = atoi(argv[3]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
#ifdef H2H_UPSTREAM
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
#endif
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 3; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::cout << "READY " << nv << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string tp, op;
        if (!(is >> tp >> op)) continue;
        std::string err;
        const int w = score_row(model, n_ctx, tp, op, err);
        if (w < 0) std::cout << "ERR " << err << std::endl;
        else std::cout << "OK " << w << std::endl;
        fprintf(stderr, "[gguf_score_multi] %s written %d %s\n", tp.c_str(), w, err.c_str());
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
