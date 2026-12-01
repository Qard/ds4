#include "ds4_ergo_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    char err[256];
    ds4_ergo_tokenizer *tokenizer = ds4_ergo_tokenizer_open(argv[1], err, sizeof(err));
    if (!tokenizer) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    for (int arg = 2; arg < argc; arg++) {
        ds4_tokens tokens = {0};
        ds4_ergo_tokenize(tokenizer, argv[arg], &tokens);
        for (int i = 0; i < tokens.len; i++) printf("%s%d", i ? " " : "", tokens.v[i]);
        puts("");
        for (int i = 0; i < tokens.len; i++) {
            size_t n;
            char *piece = ds4_ergo_token_text(tokenizer, tokens.v[i], &n);
            fwrite(piece, 1, n, stdout);
            free(piece);
        }
        ds4_tokens_free(&tokens);
    }
    ds4_ergo_tokenizer_close(tokenizer);
    return 0;
}
