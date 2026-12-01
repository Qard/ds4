#ifndef DS4_ERGO_TOKENIZER_H
#define DS4_ERGO_TOKENIZER_H
#include "ds4.h"

typedef struct ds4_ergo_tokenizer ds4_ergo_tokenizer;
ds4_ergo_tokenizer *ds4_ergo_tokenizer_open(const char *snapshot, char *err, size_t errlen);
void ds4_ergo_tokenizer_close(ds4_ergo_tokenizer *tokenizer);
void ds4_ergo_tokenize(const ds4_ergo_tokenizer *tokenizer, const char *text,
                      ds4_tokens *out);
char *ds4_ergo_token_text(const ds4_ergo_tokenizer *tokenizer, int id, size_t *len);
#endif
