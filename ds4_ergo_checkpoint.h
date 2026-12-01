#ifndef DS4_ERGO_CHECKPOINT_H
#define DS4_ERGO_CHECKPOINT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The snapshot stays in its original shards. Tensor handles borrow file
 * descriptors from the checkpoint and are valid until close. */
typedef struct ds4_ergo_checkpoint ds4_ergo_checkpoint;
typedef enum {
    DS4_ERGO_U8, DS4_ERGO_BF16, DS4_ERGO_F32
} ds4_ergo_dtype;
typedef struct {
    int fd;
    ds4_ergo_dtype dtype;
    uint32_t rank;
    uint64_t shape[4];
    uint64_t offset, bytes;
} ds4_ergo_tensor;

ds4_ergo_checkpoint *ds4_ergo_checkpoint_open(const char *directory,
                                             char *err, size_t errlen);
/* Validate the released model semantics before creating a decoder. */
bool ds4_ergo_checkpoint_validate_config(const ds4_ergo_checkpoint *checkpoint,
                                         char *err, size_t errlen);
void ds4_ergo_checkpoint_close(ds4_ergo_checkpoint *checkpoint);
bool ds4_ergo_checkpoint_tensor(const ds4_ergo_checkpoint *checkpoint,
                                const char *name, ds4_ergo_tensor *out);
bool ds4_ergo_tensor_read(const ds4_ergo_tensor *tensor, uint64_t offset,
                          void *dst, size_t bytes);
/* Read one expert matrix into caller-owned Metal staging as GGUF MXFP4. */
bool ds4_ergo_read_mxfp4(const ds4_ergo_tensor *codes,
                        const ds4_ergo_tensor *scales, uint32_t expert,
                        void *dst, size_t bytes);
#endif
