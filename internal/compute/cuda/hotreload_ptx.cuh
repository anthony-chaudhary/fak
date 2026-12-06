#ifndef FAK_CUDA_HOTRELOAD_PTX_CUH
#define FAK_CUDA_HOTRELOAD_PTX_CUH

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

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
  uint64_t launches;
  uint64_t generation;
};

static fcuda_hr_driver_api g_hr_api = {0};
static fcuda_hr_slot g_hr_slots[FCUDA_HR_SLOT_COUNT] = {};
static uint64_t g_hr_graph_generation = 0;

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

  if (g_hr_slots[slot].mod) {
    g_hr_api.module_unload(g_hr_slots[slot].mod);
  }
  g_hr_slots[slot].mod = new_mod;
  g_hr_slots[slot].fn = new_fn;
  g_hr_slots[slot].block_dim = block_dim;
  g_hr_slots[slot].shared_mem_bytes = shared_mem_bytes;
  g_hr_slots[slot].launches = 0;
  g_hr_graph_generation++;
  g_hr_slots[slot].generation = g_hr_graph_generation;
  return 0;
}

extern "C" int fcuda_hotreload_unload(int slot) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return -1;
  if (g_capture_open) return -2;
  cudaStreamSynchronize(g_stream);
  if (g_hr_slots[slot].mod && g_hr_api.module_unload) {
    g_hr_api.module_unload(g_hr_slots[slot].mod);
  }
  g_hr_slots[slot].mod = nullptr;
  g_hr_slots[slot].fn = nullptr;
  g_hr_slots[slot].block_dim = 0;
  g_hr_slots[slot].shared_mem_bytes = 0;
  g_hr_slots[slot].launches = 0;
  g_hr_graph_generation++;
  g_hr_slots[slot].generation = g_hr_graph_generation;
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

extern "C" int fcuda_hotreload_active(int slot) {
  if (slot < 0 || slot >= FCUDA_HR_SLOT_COUNT) return 0;
  return g_hr_slots[slot].fn != nullptr ? 1 : 0;
}

static inline int fcuda_hotreload_try_rmsnorm(
    const float *dX, const float *dW, float *dY, int rows, int n, float eps) {
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_RMSNORM];
  if (!s->fn || rows <= 0) return 0;
  void *params[] = {(void *)&dX, (void *)&dW, (void *)&dY, &rows, &n, &eps};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, (unsigned int)rows, 1, 1, (unsigned int)s->block_dim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    fprintf(stderr, "fak-cuda: hotreload rmsnorm launch failed (%d)\n", rc);
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_swiglu(
    const float *dG, const float *dU, float *dY, int n) {
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_SWIGLU];
  if (!s->fn || n <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int grid = ((unsigned int)n + bdim - 1u) / bdim;
  void *params[] = {(void *)&dG, (void *)&dU, (void *)&dY, &n};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid, 1, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    fprintf(stderr, "fak-cuda: hotreload swiglu launch failed (%d)\n", rc);
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_add(float *dDst, const float *dSrc, int n) {
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ADD];
  if (!s->fn || n <= 0) return 0;
  unsigned int bdim = (unsigned int)s->block_dim;
  unsigned int grid = ((unsigned int)n + bdim - 1u) / bdim;
  void *params[] = {(void *)&dDst, (void *)&dSrc, &n};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, grid, 1, 1, bdim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    fprintf(stderr, "fak-cuda: hotreload add launch failed (%d)\n", rc);
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_argmax(const float *dLogits, int n, int *outIdx) {
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ARGMAX];
  if (!s->fn || !dLogits || n <= 0 || !outIdx) return 0;
  void *params[] = {(void *)&dLogits, &n, (void *)&outIdx};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      s->fn, 1, 1, 1, (unsigned int)s->block_dim, 1, 1,
      (unsigned int)s->shared_mem_bytes, (void *)g_stream, params, nullptr);
  if (rc != 0) {
    fprintf(stderr, "fak-cuda: hotreload argmax launch failed (%d)\n", rc);
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q4k_gemv(
    const unsigned char *Q4K, const float2 *coeff, const float *X, float *Y, int out, int in, int P) {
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
    fprintf(stderr, "fak-cuda: hotreload q4k_gemv launch failed (%d)\n", rc);
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_q8_0_gemv(
    const signed char *W, const float *Wscale, const signed char *qX, const float *xScale,
    float *Y, int out, int in, int P, int block) {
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
    fprintf(stderr, "fak-cuda: hotreload q8_0_gemv launch failed (%d)\n", rc);
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_rope(float *dX, int pos, int nHeads, int headDim, double theta) {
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
    fprintf(stderr, "fak-cuda: hotreload rope launch failed (%d)\n", rc);
    return 0;
  }
  s->launches++;
  return 1;
}

static inline int fcuda_hotreload_try_flash_attention(
    const float *dQ, const float *dK, const float *dV, float *dOut,
    int nPos, int nH, int nKV, int hd, float scale) {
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
    fprintf(stderr, "fak-cuda: hotreload flash_attention launch failed (%d)\n", rc);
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
extern "C" uint64_t fcuda_hotreload_launches(int) { return 0; }
extern "C" int fcuda_hotreload_active(int) { return 0; }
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

#endif
#endif
