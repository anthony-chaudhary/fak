#ifndef FAK_CUDA_HOTRELOAD_PTX_CUH
#define FAK_CUDA_HOTRELOAD_PTX_CUH

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define FCUDA_HR_MAX_RESET_HOOKS 16
typedef void (*fcuda_hr_reset_hook_t)(void);
static fcuda_hr_reset_hook_t g_hr_reset_hooks[FCUDA_HR_MAX_RESET_HOOKS] = {};
static int g_hr_reset_hook_count = 0;

static inline int fcuda_hr_register_graph_reset(fcuda_hr_reset_hook_t fn) {
  if (!fn) return -1;
  for (int i = 0; i < g_hr_reset_hook_count; i++) {
    if (g_hr_reset_hooks[i] == fn) return 0;
  }
  if (g_hr_reset_hook_count >= FCUDA_HR_MAX_RESET_HOOKS) return -1;
  g_hr_reset_hooks[g_hr_reset_hook_count++] = fn;
  return 0;
}

static inline void fcuda_hr_run_graph_resets(void) {
  for (int i = 0; i < g_hr_reset_hook_count; i++) {
    if (g_hr_reset_hooks[i]) g_hr_reset_hooks[i]();
  }
}

#ifdef __linux__
#include <dlfcn.h>

typedef int fcuda_hr_result_t;
typedef void *fcuda_hr_module_t;
typedef void *fcuda_hr_function_t;

typedef fcuda_hr_result_t (*pfn_hr_cuModuleLoadData)(fcuda_hr_module_t *, const void *);
typedef fcuda_hr_result_t (*pfn_hr_cuModuleLoadDataEx)(fcuda_hr_module_t *, const void *, unsigned int, int *, void **);
typedef fcuda_hr_result_t (*pfn_hr_cuModuleUnload)(fcuda_hr_module_t);
typedef fcuda_hr_result_t (*pfn_hr_cuModuleGetFunction)(fcuda_hr_function_t *, fcuda_hr_module_t, const char *);
typedef fcuda_hr_result_t (*pfn_hr_cuLaunchKernel)(
    fcuda_hr_function_t,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void *, void **, void **);
typedef fcuda_hr_result_t (*pfn_hr_cuGetErrorString)(fcuda_hr_result_t, const char **);

struct fcuda_hr_driver_api {
  int loaded;
  int available;
  pfn_hr_cuModuleLoadData module_load_data;
  pfn_hr_cuModuleLoadDataEx module_load_data_ex;
  pfn_hr_cuModuleUnload module_unload;
  pfn_hr_cuModuleGetFunction module_get_function;
  pfn_hr_cuLaunchKernel launch_kernel;
  pfn_hr_cuGetErrorString get_error_string;
};

struct fcuda_hr_slot {
  fcuda_hr_module_t mod;
  fcuda_hr_function_t fn;
  int block_dim;
  int shared_mem_bytes;
  int owns_mod;
  uint64_t launches;
  uint64_t generation;
};

static fcuda_hr_driver_api g_hr_api = {0};
static fcuda_hr_slot g_hr_slots[FCUDA_HR_SLOT_COUNT] = {};
static uint64_t g_hr_graph_generation = 0;
static uint32_t g_hr_active_mask = 0;
static uint64_t g_hr_launch_errors[FCUDA_HR_SLOT_COUNT] = {};

static int fcuda_hr_ensure_loaded(void) {
  if (g_hr_api.loaded) {
    return g_hr_api.available;
  }
  g_hr_api.loaded = 1;
  void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) {
    return 0;
  }
  g_hr_api.module_load_data = (pfn_hr_cuModuleLoadData)dlsym(lib, "cuModuleLoadData");
  g_hr_api.module_load_data_ex = (pfn_hr_cuModuleLoadDataEx)dlsym(lib, "cuModuleLoadDataEx");
  g_hr_api.module_unload = (pfn_hr_cuModuleUnload)dlsym(lib, "cuModuleUnload");
  g_hr_api.module_get_function = (pfn_hr_cuModuleGetFunction)dlsym(lib, "cuModuleGetFunction");
  g_hr_api.launch_kernel = (pfn_hr_cuLaunchKernel)dlsym(lib, "cuLaunchKernel");
  g_hr_api.get_error_string = (pfn_hr_cuGetErrorString)dlsym(lib, "cuGetErrorString");
  if (g_hr_api.module_load_data && g_hr_api.module_unload &&
      g_hr_api.module_get_function && g_hr_api.launch_kernel) {
    g_hr_api.available = 1;
  }
  return g_hr_api.available;
}

static void fcuda_hr_write_err(char *buf, int cap, const char *msg, fcuda_hr_result_t rc) {
  if (!buf || cap <= 0) return;
  const char *err_str = nullptr;
  if (rc != 0 && g_hr_api.get_error_string) {
    g_hr_api.get_error_string(rc, &err_str);
  }
  if (err_str) {
    snprintf(buf, (size_t)cap, "%s: %s (code %d)", msg, err_str, rc);
  } else if (rc != 0) {
    snprintf(buf, (size_t)cap, "%s (code %d)", msg, rc);
  } else {
    snprintf(buf, (size_t)cap, "%s", msg);
  }
}

extern "C" int fcuda_hotreload_available(void) {
  return fcuda_hr_ensure_loaded();
}

static void fcuda_hr_set_slot(
    int slot, fcuda_hr_module_t mod, fcuda_hr_function_t fn,
    int block_dim, int shared_mem_bytes, int owns_mod) {
  if (g_hr_slots[slot].mod && g_hr_slots[slot].owns_mod && g_hr_api.module_unload) {
    g_hr_api.module_unload(g_hr_slots[slot].mod);
  }
  g_hr_slots[slot].mod = mod;
  g_hr_slots[slot].fn = fn;
  g_hr_slots[slot].block_dim = block_dim;
  g_hr_slots[slot].shared_mem_bytes = shared_mem_bytes;
  g_hr_slots[slot].owns_mod = owns_mod;
  g_hr_slots[slot].launches = 0;
  g_hr_graph_generation++;
  g_hr_slots[slot].generation = g_hr_graph_generation;
  g_hr_active_mask |= (1u << (unsigned int)slot);
}

extern "C" int fcuda_hotreload_load_ptx(
    int slot, const void *image, size_t image_bytes, const char *symbol,
    int block_dim, int shared_mem_bytes, char *err_buf, int err_cap) {
  if (err_buf && err_cap > 0) err_buf[0] = '\0';
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) {
    fcuda_hr_write_err(err_buf, err_cap, "invalid hotreload slot", 0);
    return -1;
  }
  if (!image || image_bytes == 0 || !symbol || symbol[0] == '\0') {
    fcuda_hr_write_err(err_buf, err_cap, "image and symbol are required", 0);
    return -1;
  }
  if (block_dim <= 0) block_dim = 256;
  if (block_dim < 32 || block_dim > 1024 || shared_mem_bytes < 0) {
    fcuda_hr_write_err(err_buf, err_cap, "invalid block_dim or shared_mem_bytes", 0);
    return -1;
  }
  if (g_capture_open) {
    fcuda_hr_write_err(err_buf, err_cap, "refused: cuda graph capture open", 0);
    return -2;
  }
  if (!fcuda_hr_ensure_loaded()) {
    fcuda_hr_write_err(err_buf, err_cap, "libcuda.so.1 driver API unavailable", 0);
    return -3;
  }

  cudaFree(0);

  std::vector<char> nul_img(image_bytes + 1);
  memcpy(nul_img.data(), image, image_bytes);
  nul_img[image_bytes] = '\0';

  fcuda_hr_module_t new_mod = nullptr;
  fcuda_hr_result_t rc = 0;
  char jit_err[512] = {0};
  if (g_hr_api.module_load_data_ex) {
    int opts[2] = {5, 6};
    void *opt_vals[2] = {(void *)jit_err, (void *)(uintptr_t)(sizeof(jit_err) - 1)};
    rc = g_hr_api.module_load_data_ex(&new_mod, nul_img.data(), 2, opts, opt_vals);
  } else {
    rc = g_hr_api.module_load_data(&new_mod, nul_img.data());
  }
  if (rc != 0 || !new_mod) {
    if (jit_err[0] != '\0') {
      snprintf(err_buf, (size_t)(err_cap > 0 ? err_cap : 0), "cuModuleLoadDataEx failed (code %d): %s", rc, jit_err);
    } else {
      fcuda_hr_write_err(err_buf, err_cap, "cuModuleLoadData failed", rc);
    }
    return rc != 0 ? rc : -4;
  }

  fcuda_hr_function_t new_fn = nullptr;
  rc = g_hr_api.module_get_function(&new_fn, new_mod, symbol);
  if (rc != 0 || !new_fn) {
    g_hr_api.module_unload(new_mod);
    fcuda_hr_write_err(err_buf, err_cap, "cuModuleGetFunction failed", rc);
    return rc != 0 ? rc : -5;
  }

  cudaError_t sync_err = cudaStreamSynchronize(g_stream);
  if (sync_err != cudaSuccess) {
    g_hr_api.module_unload(new_mod);
    fcuda_hr_write_err(err_buf, err_cap, "cudaStreamSynchronize failed", (int)sync_err);
    return 1000 + (int)sync_err;
  }

  fcuda_hr_set_slot(slot, new_mod, new_fn, block_dim, shared_mem_bytes, 1);
  return 0;
}

extern "C" int fcuda_hotreload_unload(int slot) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return -1;
  if (g_capture_open) return -2;
  cudaStreamSynchronize(g_stream);
  if (g_hr_slots[slot].mod && g_hr_slots[slot].owns_mod && g_hr_api.module_unload) {
    g_hr_api.module_unload(g_hr_slots[slot].mod);
  }
  g_hr_slots[slot].mod = nullptr;
  g_hr_slots[slot].fn = nullptr;
  g_hr_slots[slot].block_dim = 0;
  g_hr_slots[slot].shared_mem_bytes = 0;
  g_hr_slots[slot].owns_mod = 0;
  g_hr_slots[slot].launches = 0;
  g_hr_graph_generation++;
  g_hr_slots[slot].generation = g_hr_graph_generation;
  g_hr_active_mask &= ~(1u << (unsigned int)slot);
  return 0;
}

extern "C" int fcuda_hotreload_bind_slot(
    int slot, void *mod, void *fn, int block_dim, int shared_mem_bytes) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return -1;
  if (!fn) return fcuda_hotreload_unload(slot);
  if (block_dim <= 0) block_dim = 256;
  if (block_dim < 32 || block_dim > 1024 || shared_mem_bytes < 0) return -1;
  if (g_capture_open) return -2;
  if (!fcuda_hr_ensure_loaded()) return -3;
  cudaError_t sync_err = cudaStreamSynchronize(g_stream);
  if (sync_err != cudaSuccess) return 1000 + (int)sync_err;
  fcuda_hr_set_slot(slot, (fcuda_hr_module_t)mod, (fcuda_hr_function_t)fn, block_dim, shared_mem_bytes, 0);
  return 0;
}

extern "C" uint64_t fcuda_hotreload_graph_generation(void) {
  return g_hr_graph_generation;
}

extern "C" uint64_t fcuda_hotreload_slot_generation(int slot) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return 0;
  return g_hr_slots[slot].generation;
}

extern "C" uint64_t fcuda_hotreload_launches(int slot) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return 0;
  return g_hr_slots[slot].launches;
}

extern "C" void fcuda_hotreload_reset_launches(int slot) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return;
  g_hr_slots[slot].launches = 0;
}

extern "C" int fcuda_hotreload_active(int slot) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return 0;
  return g_hr_slots[slot].fn != nullptr ? 1 : 0;
}

extern "C" uint32_t fcuda_hotreload_active_mask(void) {
  return g_hr_active_mask;
}

static inline int fcuda_hotreload_try_rmsnorm(
    const float *dX, const float *dW, float *dY, int rows, int n, float eps) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_RMSNORM)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_RMSNORM];
  if (!s->fn || rows <= 0) return 0;
  void *params[] = {(void *)&dX, (void *)&dW, (void *)&dY, &rows, &n, &eps};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)rows, 1, 1, (unsigned int)s->block_dim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_RMSNORM]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload rmsnorm launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_swiglu(
    const float *dG, const float *dU, float *dY, int n) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_SWIGLU)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_SWIGLU];
  if (!s->fn || n <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int grid = ((unsigned int)n + bdim - 1u) / bdim;
  void *params[] = {(void *)&dG, (void *)&dU, (void *)&dY, &n};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid, 1, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_SWIGLU]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload swiglu launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_add(float *dDst, const float *dSrc, int n) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_ADD)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ADD];
  if (!s->fn || n <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int grid = ((unsigned int)n + bdim - 1u) / bdim;
  void *params[] = {(void *)&dDst, (void *)&dSrc, &n};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid, 1, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_ADD]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload add launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_argmax(const float *dLogits, int n, int *outIdx) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_ARGMAX)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ARGMAX];
  if (!s->fn || !dLogits || n <= 0 || !outIdx) return 0;
  void *params[] = {(void *)&dLogits, &n, (void *)&outIdx};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, 1, 1, 1, (unsigned int)s->block_dim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_ARGMAX]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload argmax launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q4k_gemv(
    const unsigned char *Q4K, const float2 *coeff, const float *X, float *Y, int out, int in, int P) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_Q4K_GEMV)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_Q4K_GEMV];
  if (!s->fn || out <= 0 || in <= 0 || P <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int rows_per_block = bdim >= 128u ? (bdim / 128u) : 1u;
  unsigned int grid_x = ((unsigned int)out + rows_per_block - 1u) / rows_per_block;
  void *params[] = {(void *)&Q4K, (void *)&coeff, (void *)&X, (void *)&Y, &out, &in, &P};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid_x, (unsigned int)P, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_Q4K_GEMV]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload q4k_gemv launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q8_0_gemv(
    const signed char *W, const float *Wscale, const signed char *qX, const float *xScale,
    float *Y, int out, int in, int P, int block) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_Q8_0_GEMV)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_Q8_0_GEMV];
  if (!s->fn || out <= 0 || in <= 0 || P <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int warps = bdim >= 32u ? (bdim / 32u) : 1u;
  unsigned int grid_x = ((unsigned int)out + warps - 1u) / warps;
  void *params[] = {(void *)&W, (void *)&Wscale, (void *)&qX, (void *)&xScale, (void *)&Y, &out, &in, &P, &block};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid_x, (unsigned int)P, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_Q8_0_GEMV]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload q8_0_gemv launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_rope(float *dX, int pos, int nHeads, int headDim, double theta) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_ROPE)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ROPE];
  int total = nHeads * (headDim / 2);
  if (!s->fn || total <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int grid = ((unsigned int)total + bdim - 1u) / bdim;
  const int *pos_ptr = nullptr;
  void *params[] = {(void *)&dX, &pos, &nHeads, &headDim, &theta, (void *)&pos_ptr};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid, 1, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_ROPE]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload rope launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_flash_attention(
    const float *dQ, const float *dK, const float *dV, float *dOut,
    int nPos, int nH, int nKV, int hd, float scale) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_FLASH_ATTENTION)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_FLASH_ATTENTION];
  if (!s->fn || nPos <= 0 || nH <= 0 || nKV <= 0 || hd <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int shmem = s->shared_mem_bytes > 0
      ? (unsigned int)s->shared_mem_bytes
      : (unsigned int)(((size_t)hd + (size_t)bdim) * sizeof(float));
  const int *pos_ptr = nullptr;
  void *params[] = {(void *)&dQ, (void *)&dK, (void *)&dV, (void *)&dOut, &nPos, &nH, &nKV, &hd, &scale, (void *)&pos_ptr};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)nH, 1, 1, bdim, 1, 1,
      shmem, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_FLASH_ATTENTION]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload flash_attention launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_gdn_decode(
    const float *mixed, const float *a, const float *b,
    const float *aLog, const float *dtBias, float *state,
    const float *z, const float *norm, float *core,
    int tokens, int nK, int nV, int convDim, float eps) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_GDN_DECODE)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_GDN_DECODE];
  if (!s->fn || nV <= 0 || tokens <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
  void *params[] = {(void *)&mixed, (void *)&a, (void *)&b, (void *)&aLog,
                    (void *)&dtBias, (void *)&state, (void *)&z, (void *)&norm,
                    (void *)&core, &tokens, &nK, &nV, &convDim, &eps};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)nV, 1, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_GDN_DECODE]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload gdn_decode launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_routed_expert_gemv(
    const uint8_t *W, const uint8_t *scales, const int *ids, const float *X,
    int xStride, float *Y, int k, int rows, int in, const float *escale,
    int situW, double beta, double lb) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_ROUTED_EXPERT_GEMV)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ROUTED_EXPERT_GEMV];
  if (!s->fn || k <= 0 || rows <= 0 || in <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
  unsigned int warps = bdim >= 32u ? (bdim / 32u) : 1u;
  unsigned int grid_x = ((unsigned int)rows + warps - 1u) / warps;
  unsigned int shmem = s->shared_mem_bytes > 0
      ? (unsigned int)s->shared_mem_bytes
      : (unsigned int)((size_t)in * sizeof(float));
  void *params[] = {(void *)&W, (void *)&scales, (void *)&ids, (void *)&X,
                    &xStride, (void *)&Y, &rows, &in, (void *)&escale,
                    &situW, &beta, &lb};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid_x, (unsigned int)k, 1, bdim, 1, 1,
      shmem, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_ROUTED_EXPERT_GEMV]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload routed_expert_gemv launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_qknorm_rope_cache(
    const float *Q, const float *K, const float *V,
    const float *QW, const float *KW, float *QOut,
    float *KRawCache, float *KCache, float *VCache,
    int row, int position, int nq, int nk, int hd, int rotary_pairs,
    float eps, double theta) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_QKNORM_ROPE_CACHE)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_QKNORM_ROPE_CACHE];
  if (!s->fn || nq <= 0 || nk <= 0 || hd <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 128u;
  int threads_per_head = (hd == 192 && rotary_pairs * 2 > 128) ? 32 :
      (hd <= 64 ? 8 : (hd <= 192 ? 16 : 32));
  int heads_per_block = (int)bdim / threads_per_head;
  if (heads_per_block <= 0) heads_per_block = 1;
  unsigned int blocks = (unsigned int)(((long long)nq + 2LL * nk + heads_per_block - 1) / heads_per_block);
  unsigned int shmem = s->shared_mem_bytes > 0
      ? (unsigned int)s->shared_mem_bytes
      : (unsigned int)((size_t)heads_per_block * (size_t)hd * sizeof(float));
  void *params[] = {(void *)&Q, (void *)&K, (void *)&V, (void *)&QW, (void *)&KW,
                    (void *)&QOut, (void *)&KRawCache, (void *)&KCache, (void *)&VCache,
                    &row, &position, &nq, &nk, &hd, &rotary_pairs, &eps, &theta};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, blocks, 1, 1, bdim, 1, 1,
      shmem, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_QKNORM_ROPE_CACHE]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload qknorm_rope_cache launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

extern "C" int fcuda_hotreload_try_ple_hash(
    const int64_t *input_ids, const int64_t *ngram_context,
    const int32_t *cu_seqlens, const int64_t *multipliers,
    const int64_t *vocab_sizes, const int64_t *offsets, int64_t *rows,
    int tokens, int requests, int context_len, int ngram_size,
    int heads_per_ngram, int num_heads, int64_t boundary_token) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_PLE_HASH)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_PLE_HASH];
  if (!s->fn || !input_ids || !ngram_context || !cu_seqlens || !multipliers ||
      !vocab_sizes || !offsets || !rows || tokens <= 0 || requests <= 0 ||
      num_heads <= 0) return 0;
  int threads = 32;
  while (threads < num_heads) threads <<= 1;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : (unsigned int)threads;
  void *params[] = {(void *)&input_ids, (void *)&ngram_context, (void *)&cu_seqlens,
                    (void *)&multipliers, (void *)&vocab_sizes, (void *)&offsets,
                    (void *)&rows, &tokens, &requests, &context_len, &ngram_size,
                    &heads_per_ngram, &num_heads, &boundary_token};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)tokens, 1, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_PLE_HASH]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload ple_hash launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q4k_mmvq(
    const void *vx, const void *y, float *dst, int ncols_x, int nrows_x) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_Q4K_MMVQ)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_Q4K_MMVQ];
  if (!s->fn || !vx || !y || !dst || ncols_x <= 0 || nrows_x <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 128u;
  unsigned int warps = bdim >= 32u ? (bdim / 32u) : 1u;
  void *params[] = {(void *)&vx, (void *)&y, (void *)&dst, &ncols_x, &nrows_x};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)nrows_x, 1, 1, 32u, warps, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_Q4K_MMVQ]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload q4k_mmvq launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q6k_lm_head(
    const unsigned char *W, const float *X, float *Y, int out, int in, int P) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_Q6K_LM_HEAD)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_Q6K_LM_HEAD];
  if (!s->fn || !W || !X || !Y || out <= 0 || in <= 0 || P <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
  unsigned int warps = bdim >= 32u ? (bdim / 32u) : 1u;
  unsigned int grid_x = ((unsigned int)out + warps - 1u) / warps;
  void *params[] = {(void *)&W, (void *)&X, (void *)&Y, &out, &in, &P};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid_x, (unsigned int)P, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_Q6K_LM_HEAD]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload q6k_lm_head launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_gdn_ssm_decode(
    const float *convOut, const float *qNorm, const float *kNorm,
    const float *z, const float *b, const float *a,
    const float *aLog, const float *dtBias, const float *norm,
    float *state, float *core,
    int nK, int nV, int kHd, int vHd, float eps) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_GDN_SSM_DECODE)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_GDN_SSM_DECODE];
  if (!s->fn || !convOut || !qNorm || !kNorm || !z || !b || !a ||
      !aLog || !dtBias || !norm || !state || !core ||
      nK <= 0 || nV <= 0 || kHd <= 0 || vHd <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 128u;
  unsigned int shmem = s->shared_mem_bytes > 0
      ? (unsigned int)s->shared_mem_bytes
      : (unsigned int)((size_t)bdim * sizeof(float));
  void *params[] = {(void *)&convOut, (void *)&qNorm, (void *)&kNorm,
                    (void *)&z, (void *)&b, (void *)&a, (void *)&aLog,
                    (void *)&dtBias, (void *)&norm, (void *)&state,
                    (void *)&core, &nK, &nV, &kHd, &vHd, &eps};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)nV, 1, 1, bdim, 1, 1,
      shmem, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_GDN_SSM_DECODE]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload gdn_ssm_decode launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q4k_mmq_prefill(
    const unsigned char *Q4K, const float *X, float *Y, int out, int in, int P) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_Q4K_MMQ_PREFILL)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_Q4K_MMQ_PREFILL];
  if (!s->fn || !Q4K || !X || !Y || out <= 0 || in <= 0 || P <= 1 || P > 65535) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
  unsigned int warps = bdim >= 32u ? (bdim / 32u) : 1u;
  unsigned int grid_x = ((unsigned int)out + warps - 1u) / warps;
  void *params[] = {(void *)&Q4K, (void *)&X, (void *)&Y, &out, &in, &P};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid_x, (unsigned int)P, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_Q4K_MMQ_PREFILL]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload q4k_mmq_prefill launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_cascade_attend(
    const float *q, const float *r, const float *sinks, const float *relBias,
    const float *prefKC, const float *prefVC, const float *sufKC, const float *sufVC,
    float *out, const float *meta, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int prefLen, int prefCap, int sufCap, float scale,
    int kvHalf, int C, long long qStride, long long rStride, long long sinksStride,
    long long kcStride, long long vcStride, long long outStride, long long metaStride) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_CASCADE_ATTEND)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_CASCADE_ATTEND];
  if (!s->fn || !q || !prefKC || !prefVC || !sufKC || !sufVC || !out || !meta ||
      heads <= 0 || kvHeads <= 0 || headDim <= 0 || C <= 0 || C > 65535) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
  void *params[] = {(void *)&q, (void *)&r, (void *)&sinks, (void *)&relBias,
                    (void *)&prefKC, (void *)&prefVC, (void *)&sufKC, (void *)&sufVC,
                    (void *)&out, (void *)&meta, &heads, &kvHeads, &headDim, &relLen,
                    &extent, &window, &prefLen, &prefCap, &sufCap, &scale, &kvHalf, &C,
                    &qStride, &rStride, &sinksStride, &kcStride, &vcStride, &outStride, &metaStride};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)heads, (unsigned int)C, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_CASCADE_ATTEND]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload cascade_attend launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q8_0_mmq_prefill(
    const signed char *W, const float *Wscale, const float *X,
    float *Y, int out, int in, int P, int block) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_Q8_0_MMQ_PREFILL)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_Q8_0_MMQ_PREFILL];
  if (!s->fn || !W || !Wscale || !X || !Y || out <= 0 || in <= 0 || P <= 1 || P > 65535 || block <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
  unsigned int warps = bdim >= 32u ? (bdim / 32u) : 1u;
  unsigned int grid_x = ((unsigned int)out + warps - 1u) / warps;
  void *params[] = {(void *)&W, (void *)&Wscale, (void *)&X, (void *)&Y, &out, &in, &P, &block};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid_x, (unsigned int)P, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_Q8_0_MMQ_PREFILL]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload q8_0_mmq_prefill launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_inkling2_iq_expert_gemv(
    int fmt, const uint8_t *W, const int *ids, const float *X,
    int xStride, float *Y, int k, int rows, int in, const float *escale,
    int situW, double beta, double lb) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_INKLING2_IQ_EXPERT_GEMV)) == 0, 1)) return 0;
  if (fmt != 1) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_INKLING2_IQ_EXPERT_GEMV];
  if (!s->fn || !W || !ids || !X || !Y || k <= 0 || rows <= 0 || in <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 256u;
  unsigned int warps = bdim >= 32u ? (bdim / 32u) : 1u;
  unsigned int grid_x = ((unsigned int)rows + warps - 1u) / warps;
  unsigned int shmem = s->shared_mem_bytes > 0
      ? (unsigned int)s->shared_mem_bytes
      : (unsigned int)((size_t)in * sizeof(float) + 512u * 8u + 128u);
  void *params[] = {&fmt, (void *)&W, (void *)&ids, (void *)&X, &xStride,
                    (void *)&Y, &rows, &in, (void *)&escale, &situW, &beta, &lb};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid_x, (unsigned int)k, 1, bdim, 1, 1,
      shmem, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_INKLING2_IQ_EXPERT_GEMV]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload inkling2_iq_expert_gemv launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_inkling2_attend_decode(
    const float *q, const float *r, const float *sinks, const float *relBias,
    const void *kcache, const void *vcache, double *scores, float *out,
    const float *meta, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int cap, float scale,
    const void *kscale, const void *vscale, int kvKind) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_INKLING2_ATTEND_DECODE)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_INKLING2_ATTEND_DECODE];
  if (!s->fn || !q || !kcache || !vcache || !scores || !out || !meta ||
      heads <= 0 || kvHeads <= 0 || headDim <= 0 || cap <= 0) return 0;
  unsigned int bdim = s->block_dim > 0 ? (unsigned int)s->block_dim : 512u;
  unsigned int shmem = s->shared_mem_bytes > 0
      ? (unsigned int)s->shared_mem_bytes
      : (unsigned int)((size_t)cap * sizeof(float));
  if (shmem > 48u * 1024u && s->shared_mem_bytes <= 0) return 0;
  void *params[] = {(void *)&q, (void *)&r, (void *)&sinks, (void *)&relBias,
                    (void *)&kcache, (void *)&vcache, (void *)&scores, (void *)&out,
                    (void *)&meta, &heads, &kvHeads, &headDim, &relLen,
                    &extent, &window, &cap, &scale,
                    (void *)&kscale, (void *)&vscale, &kvKind};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)heads, 1, 1, bdim, 1, 1,
      shmem, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    g_hr_launch_errors[FCUDA_HR_INKLING2_ATTEND_DECODE]++;
    if (!g_capture_open) {
      fprintf(stderr, "fak-cuda: hotreload inkling2_attend_decode launch failed (%d)\n", rc);
    }
    return 0;
  }
  s->launches++;
  return 1;
}

#else

extern "C" int fcuda_hotreload_available(void) { return 0; }
extern "C" int fcuda_hotreload_load_ptx(
    int, const void *, size_t, const char *, int, int, char *err_buf, int err_cap) {
  if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "hotreload PTX requires Linux CUDA driver");
  return -3;
}
extern "C" int fcuda_hotreload_unload(int) { return -3; }
extern "C" int fcuda_hotreload_bind_slot(int, void *, void *, int, int) { return -3; }
extern "C" uint64_t fcuda_hotreload_launches(int) { return 0; }
extern "C" void fcuda_hotreload_reset_launches(int) {}
extern "C" int fcuda_hotreload_active(int) { return 0; }
extern "C" uint32_t fcuda_hotreload_active_mask(void) { return 0; }
extern "C" uint64_t fcuda_hotreload_graph_generation(void) { return 0; }
extern "C" uint64_t fcuda_hotreload_slot_generation(int) { return 0; }
static inline int fcuda_hotreload_try_rmsnorm(const float *, const float *, float *, int, int, float) { return 0; }
static inline int fcuda_hotreload_try_swiglu(const float *, const float *, float *, int) { return 0; }
static inline int fcuda_hotreload_try_add(float *, const float *, int) { return 0; }
static inline int fcuda_hotreload_try_argmax(const float *, int, int *) { return 0; }
static inline int fcuda_hotreload_try_q4k_gemv(const unsigned char *, const float2 *, const float *, float *, int, int, int) { return 0; }
static inline int fcuda_hotreload_try_q8_0_gemv(const signed char *, const float *, const signed char *, const float *, float *, int, int, int, int) { return 0; }
static inline int fcuda_hotreload_try_rope(float *, int, int, int, double) { return 0; }
static inline int fcuda_hotreload_try_flash_attention(const float *, const float *, const float *, float *, int, int, int, int, float) { return 0; }
static inline int fcuda_hotreload_try_gdn_decode(const float *, const float *, const float *, const float *, const float *, float *, const float *, const float *, float *, int, int, int, int, float) { return 0; }
static inline int fcuda_hotreload_try_routed_expert_gemv(const uint8_t *, const uint8_t *, const int *, const float *, int, float *, int, int, int, const float *, int, double, double) { return 0; }
static inline int fcuda_hotreload_try_qknorm_rope_cache(const float *, const float *, const float *, const float *, const float *, float *, float *, float *, float *, int, int, int, int, int, int, float, double) { return 0; }
extern "C" int fcuda_hotreload_try_ple_hash(const int64_t *, const int64_t *, const int32_t *, const int64_t *, const int64_t *, const int64_t *, int64_t *, int, int, int, int, int, int, int64_t) { return 0; }
static inline int fcuda_hotreload_try_q4k_mmvq(const void *, const void *, float *, int, int) { return 0; }
static inline int fcuda_hotreload_try_q6k_lm_head(const unsigned char *, const float *, float *, int, int, int) { return 0; }
static inline int fcuda_hotreload_try_gdn_ssm_decode(const float *, const float *, const float *, const float *, const float *, const float *, const float *, const float *, const float *, float *, float *, int, int, int, int, float) { return 0; }
static inline int fcuda_hotreload_try_q4k_mmq_prefill(const unsigned char *, const float *, float *, int, int, int) { return 0; }
static inline int fcuda_hotreload_try_cascade_attend(const float *, const float *, const float *, const float *, const float *, const float *, const float *, const float *, float *, const float *, int, int, int, int, int, int, int, int, int, float, int, int, long long, long long, long long, long long, long long, long long, long long) { return 0; }
static inline int fcuda_hotreload_try_q8_0_mmq_prefill(const signed char *, const float *, const float *, float *, int, int, int, int) { return 0; }
static inline int fcuda_hotreload_try_inkling2_iq_expert_gemv(int, const uint8_t *, const int *, const float *, int, float *, int, int, int, const float *, int, double, double) { return 0; }
static inline int fcuda_hotreload_try_inkling2_attend_decode(const float *, const float *, const float *, const float *, const void *, const void *, double *, float *, const float *, int, int, int, int, int, int, int, float, const void *, const void *, int) { return 0; }

#endif
#endif
