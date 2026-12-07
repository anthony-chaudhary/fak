#ifndef FAK_CUDA_PINNED_RING_H
#define FAK_CUDA_PINNED_RING_H

#include <stddef.h>
#include <stdint.h>

#include "cuda_backend.h"

int fcuda_pinned_ring_configure(int slots, size_t slot_cap, int streams);
int fcuda_pinned_ring_acquire(size_t n, int *slot, uint64_t *gen, void **host_out, size_t *cap_out);
int fcuda_pinned_ring_release(int slot, uint64_t gen);
int fcuda_pinned_ring_submit(int slot, uint64_t gen, void *d, size_t n);
int fcuda_pinned_ring_fence(int slot, uint64_t gen, int block);
void fcuda_pinned_ring_stats(uint64_t *issued, uint64_t *busy, size_t *pinned, int *slots, int *streams);

#endif
