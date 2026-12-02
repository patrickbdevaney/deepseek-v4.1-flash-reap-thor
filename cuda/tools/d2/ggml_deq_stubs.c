#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
void ggml_abort(const char* file, int line, const char* fmt, ...) { fprintf(stderr, "ggml_abort %s:%d\n", file, line); abort(); }
size_t ggml_row_size(int t, long ne) { (void)t; (void)ne; abort(); }
const char* ggml_type_name(int t) { (void)t; return "?"; }
size_t ggml_type_size(int t) { (void)t; abort(); }
