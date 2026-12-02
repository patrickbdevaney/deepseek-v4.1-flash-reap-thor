// dequantize ggml IQ2_XXS / IQ2_XS / IQ1_M blocks with llama.cpp's own dequantize_row_* (ggml-quants.c)
#include "ggml-quants.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char** argv) {
    if (argc != 5) { fprintf(stderr, "usage: ggml_deq FMT(0 iq2_xxs,1 iq2_xs,2 iq1_m) blocks.bin n_values out.f32\n"); return 2; }
    const int f = atoi(argv[1]); const long n = atol(argv[3]);
    const size_t bb = f == 0 ? sizeof(block_iq2_xxs) : f == 1 ? sizeof(block_iq2_xs) : sizeof(block_iq1_m);
    FILE* in = fopen(argv[2], "rb"); if (!in) return 1;
    void* b = malloc(n / 256 * bb); if (fread(b, bb, n / 256, in) != (size_t)(n / 256)) return 1; fclose(in);
    float* y = malloc(n * sizeof(float));
    if (f == 0) dequantize_row_iq2_xxs(b, y, n); else if (f == 1) dequantize_row_iq2_xs(b, y, n); else dequantize_row_iq1_m(b, y, n);
    FILE* o = fopen(argv[4], "wb"); fwrite(y, sizeof(float), n, o); fclose(o); return 0;
}
