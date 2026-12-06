#ifndef FAK_CUDA_HOTRELOAD_NVRTC_CUH
#define FAK_CUDA_HOTRELOAD_NVRTC_CUH

#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <dlfcn.h>
#endif

typedef int fak_nvrtcResult;
typedef void *fak_nvrtcProgram;

typedef fak_nvrtcResult (*fn_nvrtcCreateProgram)(fak_nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
typedef fak_nvrtcResult (*fn_nvrtcDestroyProgram)(fak_nvrtcProgram *);
typedef fak_nvrtcResult (*fn_nvrtcCompileProgram)(fak_nvrtcProgram, int, const char *const *);
typedef fak_nvrtcResult (*fn_nvrtcGetPTXSize)(fak_nvrtcProgram, size_t *);
typedef fak_nvrtcResult (*fn_nvrtcGetPTX)(fak_nvrtcProgram, char *);
typedef fak_nvrtcResult (*fn_nvrtcGetProgramLogSize)(fak_nvrtcProgram, size_t *);
typedef fak_nvrtcResult (*fn_nvrtcGetProgramLog)(fak_nvrtcProgram, char *);
typedef const char *(*fn_nvrtcGetErrorString)(fak_nvrtcResult);

static void *g_nvrtc_handle = nullptr;
static fn_nvrtcCreateProgram p_nvrtcCreateProgram = nullptr;
static fn_nvrtcDestroyProgram p_nvrtcDestroyProgram = nullptr;
static fn_nvrtcCompileProgram p_nvrtcCompileProgram = nullptr;
static fn_nvrtcGetPTXSize p_nvrtcGetPTXSize = nullptr;
static fn_nvrtcGetPTX p_nvrtcGetPTX = nullptr;
static fn_nvrtcGetProgramLogSize p_nvrtcGetProgramLogSize = nullptr;
static fn_nvrtcGetProgramLog p_nvrtcGetProgramLog = nullptr;
static fn_nvrtcGetErrorString p_nvrtcGetErrorString = nullptr;
static int g_nvrtc_init_done = 0;
static int g_nvrtc_available = 0;

extern "C" int fcuda_nvrtc_init(void) {
#if !defined(__linux__)
  return 0;
#else
  if (g_nvrtc_init_done) return g_nvrtc_available;
  g_nvrtc_init_done = 1;
  const char *candidates[] = {
      "libnvrtc.so",
      "libnvrtc.so.13",
      "libnvrtc.so.12",
      "/opt/cuda/targets/x86_64-linux/lib/libnvrtc.so",
      "/usr/local/cuda/lib64/libnvrtc.so",
      nullptr,
  };
  for (int i = 0; candidates[i] != nullptr; i++) {
    g_nvrtc_handle = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
    if (g_nvrtc_handle) break;
  }
  if (!g_nvrtc_handle) return 0;
  p_nvrtcCreateProgram = (fn_nvrtcCreateProgram)dlsym(g_nvrtc_handle, "nvrtcCreateProgram");
  p_nvrtcDestroyProgram = (fn_nvrtcDestroyProgram)dlsym(g_nvrtc_handle, "nvrtcDestroyProgram");
  p_nvrtcCompileProgram = (fn_nvrtcCompileProgram)dlsym(g_nvrtc_handle, "nvrtcCompileProgram");
  p_nvrtcGetPTXSize = (fn_nvrtcGetPTXSize)dlsym(g_nvrtc_handle, "nvrtcGetPTXSize");
  p_nvrtcGetPTX = (fn_nvrtcGetPTX)dlsym(g_nvrtc_handle, "nvrtcGetPTX");
  p_nvrtcGetProgramLogSize = (fn_nvrtcGetProgramLogSize)dlsym(g_nvrtc_handle, "nvrtcGetProgramLogSize");
  p_nvrtcGetProgramLog = (fn_nvrtcGetProgramLog)dlsym(g_nvrtc_handle, "nvrtcGetProgramLog");
  p_nvrtcGetErrorString = (fn_nvrtcGetErrorString)dlsym(g_nvrtc_handle, "nvrtcGetErrorString");
  if (!p_nvrtcCreateProgram || !p_nvrtcDestroyProgram || !p_nvrtcCompileProgram ||
      !p_nvrtcGetPTXSize || !p_nvrtcGetPTX) {
    return 0;
  }
  g_nvrtc_available = 1;
  return 1;
#endif
}

extern "C" int fcuda_nvrtc_compile(
    const char *src,
    const char *arch_opt,
    char **out_ptx,
    size_t *out_ptx_len,
    char **out_log) {
  *out_ptx = nullptr;
  *out_ptx_len = 0;
  *out_log = nullptr;
  if (!fcuda_nvrtc_init()) return -1;

  fak_nvrtcProgram prog = nullptr;
  fak_nvrtcResult rc = p_nvrtcCreateProgram(&prog, src, "kernel.cu", 0, nullptr, nullptr);
  if (rc != 0) {
    if (p_nvrtcGetErrorString) *out_log = strdup(p_nvrtcGetErrorString(rc));
    return rc;
  }

  const char *opts[2];
  int nopts = 0;
  if (arch_opt && arch_opt[0] != '\0') {
    opts[nopts++] = arch_opt;
  }

  rc = p_nvrtcCompileProgram(prog, nopts, nopts > 0 ? opts : nullptr);
  if (rc != 0) {
    size_t log_sz = 0;
    if (p_nvrtcGetProgramLogSize && p_nvrtcGetProgramLog &&
        p_nvrtcGetProgramLogSize(prog, &log_sz) == 0 && log_sz > 1) {
      char *buf = (char *)malloc(log_sz);
      if (buf) {
        p_nvrtcGetProgramLog(prog, buf);
        *out_log = buf;
      }
    } else if (p_nvrtcGetErrorString) {
      *out_log = strdup(p_nvrtcGetErrorString(rc));
    }
    p_nvrtcDestroyProgram(&prog);
    return rc;
  }

  size_t ptx_sz = 0;
  rc = p_nvrtcGetPTXSize(prog, &ptx_sz);
  if (rc != 0 || ptx_sz == 0) {
    if (p_nvrtcGetErrorString) *out_log = strdup(p_nvrtcGetErrorString(rc));
    p_nvrtcDestroyProgram(&prog);
    return rc != 0 ? rc : -2;
  }
  char *ptx = (char *)malloc(ptx_sz);
  if (!ptx) {
    p_nvrtcDestroyProgram(&prog);
    return -3;
  }
  rc = p_nvrtcGetPTX(prog, ptx);
  p_nvrtcDestroyProgram(&prog);
  if (rc != 0) {
    free(ptx);
    if (p_nvrtcGetErrorString) *out_log = strdup(p_nvrtcGetErrorString(rc));
    return rc;
  }
  while (ptx_sz > 0 && ptx[ptx_sz - 1] == '\0') ptx_sz--;
  *out_ptx = ptx;
  *out_ptx_len = ptx_sz;
  return 0;
}

extern "C" void fcuda_nvrtc_free(void *p) {
  free(p);
}

#endif
