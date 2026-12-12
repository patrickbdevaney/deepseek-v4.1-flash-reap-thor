// gguf_validate (FP-9): teacher-forced scoring of one row with the patched llama.cpp fork.
//   gguf_score model.gguf tokens.txt out ngl n_ctx
// tokens.txt = the full row (whitespace-separated ids). Decodes in chunks of n_ubatch (512) with logits for every
// position and streams logits of positions 0..n-2 (the predictions of tokens 1..n-1) as raw f32 [n-1, n_vocab] to
// `out` (a FIFO read by ops/gguf/validate.py, so nothing large touches the disk). Single sequence, positions 0..n-1.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 6) { fprintf(stderr, "usage: %s model tokens out ngl n_ctx\n", argv[0]); return 2; }
    std::vector<llama_token> toks;
    FILE * ft = fopen(argv[2], "r");
    if (!ft) { perror("tokens"); return 2; }
    int v;
    while (fscanf(ft, "%d", &v) == 1) toks.push_back(v);
    fclose(ft);
    const int ngl = atoi(argv[4]), n_ctx = atoi(argv[5]);
    const int n = (int) toks.size();
    if (n < 2 || n > n_ctx) { fprintf(stderr, "row length %d outside [2, n_ctx %d]\n", n, n_ctx); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 3; }
    llama_context_params cp = llama_context_default_params();
    const int CH = 512;
    cp.n_ctx = n_ctx; cp.n_batch = CH; cp.n_ubatch = CH; cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 3; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * fo = fopen(argv[3], "wb");
    if (!fo) { perror("out"); return 2; }
    llama_batch b = llama_batch_init(CH, 0, 1);
    int written = 0;
    for (int s = 0; s < n; s += CH) {
        const int m = (n - s < CH) ? n - s : CH;
        for (int j = 0; j < m; j++) {
            b.token[j] = toks[s + j]; b.pos[j] = s + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1;
        }
        b.n_tokens = m;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", s); return 4; }
        for (int j = 0; j < m && s + j < n - 1; j++) {
            if (fwrite(llama_get_logits_ith(ctx, j), sizeof(float), nv, fo) != (size_t) nv) { perror("write"); return 5; }
            written++;
        }
    }
    fclose(fo);
    fprintf(stderr, "[gguf_score] %s ngl %d n_tok %d written %d n_vocab %d ok\n", argv[1], ngl, n, written, nv);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
