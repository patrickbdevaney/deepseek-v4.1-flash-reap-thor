// FP-9 pooltest: load a GGUF with the fork's libllama, decode one fixed token sequence in one batch, write every
// position's logits (float32, n_tok x n_vocab, row-major) to <out>. No sampling, no KV reuse.
//   logits_dump <model.gguf> <tokens.txt (whitespace-separated ids)> <out.f32> <ngl: 0=CPU only, 99=CUDA>
//   env LD_DUMP=name1,name2 (diagnostic): also write each computed graph tensor with that exact name to
//   <out>.<name>.<k>.bin (raw host bytes; ne/type/k on stderr), k = occurrence index within the graph.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static std::vector<std::string> g_names;
static std::string g_out;
static std::map<std::string, int> g_seen;

static bool dump_cb(struct ggml_tensor * t, bool ask, void *) {
    bool hit = false;
    for (auto & n : g_names) hit |= n == t->name;
    if (ask || !hit) return hit;
    const int k = g_seen[t->name]++;
    std::vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    const std::string f = g_out + "." + t->name + "." + std::to_string(k) + ".bin";
    FILE * fo = fopen(f.c_str(), "wb"); fwrite(buf.data(), 1, buf.size(), fo); fclose(fo);
    fprintf(stderr, "[logits_dump] dump %s k %d type %s ne %lld %lld %lld %lld contiguous %d\n", t->name, k,
            ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
            (long long) t->ne[3], (int) ggml_is_contiguous(t));
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s model tokens out ngl\n", argv[0]); return 2; }
    std::vector<llama_token> toks;
    FILE * ft = fopen(argv[2], "r");
    if (!ft) { perror("tokens"); return 2; }
    int v;
    while (fscanf(ft, "%d", &v) == 1) toks.push_back(v);
    fclose(ft);
    const int ngl = atoi(argv[4]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 3; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1;
    cp.n_threads = 12; cp.n_threads_batch = 12;
    cp.op_offload = ngl > 0;   // CPU arm: never offload host ops to the GPU
    cp.no_perf = true;
    if (const char * e = getenv("LD_DUMP")) {
        std::string l = e; size_t a = 0;
        while (a <= l.size()) { size_t z = l.find(',', a); if (z == std::string::npos) z = l.size();
            if (z > a) g_names.push_back(l.substr(a, z - a)); a = z + 1; }
        g_out = argv[3];
        cp.cb_eval = dump_cb; cp.cb_eval_user_data = nullptr;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 3; }
    const int n = (int) toks.size();
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 4; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * fo = fopen(argv[3], "wb");
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, fo);
    fclose(fo);
    fprintf(stderr, "[logits_dump] %s ngl %d n_tok %d n_vocab %d ok\n", argv[1], ngl, n, nv);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
