#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
#define FCUDA_KSLOT_SUPPORTED 1
#else
#define FCUDA_KSLOT_SUPPORTED 0
#endif

#ifdef __linux__

extern "C" int fcuda_kslot_supported(void) { return fcuda_hr_ensure_loaded(); }

extern "C" int fcuda_kslot_load(const void *image, const char *entry, void **outLib, void **outKern) {
  if (!image || !entry || !outLib || !outKern) return 1;
  if (!fcuda_hr_ensure_loaded()) return 2;
  cudaFree(0);
  fcuda_hr_module_t mod = nullptr;
  fcuda_hr_result_t rc = 0;
  char jit_err[512] = {0};
  if (g_hr_api.module_load_data_ex) {
    int opts[2] = {5, 6};
    void *opt_vals[2] = {(void *)jit_err, (void *)(uintptr_t)(sizeof(jit_err) - 1)};
    rc = g_hr_api.module_load_data_ex(&mod, image, 2, opts, opt_vals);
  } else {
    rc = g_hr_api.module_load_data(&mod, image);
  }
  if (rc != 0 || !mod) return 1000 + (rc != 0 ? (int)rc : 1);
  fcuda_hr_function_t fn = nullptr;
  rc = g_hr_api.module_get_function(&fn, mod, entry);
  if (rc != 0 || !fn) {
    g_hr_api.module_unload(mod);
    return 1000 + (rc != 0 ? (int)rc : 1);
  }
  *outLib = (void *)mod;
  *outKern = (void *)fn;
  return 0;
}

extern "C" int fcuda_kslot_unload(void *lib) {
  if (!lib) return 0;
  if (!fcuda_hr_ensure_loaded()) return 2;
  fcuda_hr_result_t rc = g_hr_api.module_unload((fcuda_hr_module_t)lib);
  if (rc != 0) return 1000 + (int)rc;
  return 0;
}

extern "C" int fcuda_kslot_argmax_f32(void *kern, const float *dLogits, int n) {
  if (!kern || !fcuda_hr_ensure_loaded()) return -2;
  if (!ensure_argmax_idx()) return -1;
  const float *l = dLogits;
  int count = n;
  int *out = g_argmax_idx;
  void *args[] = {(void *)&l, (void *)&count, (void *)&out};
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(
      (fcuda_hr_function_t)kern, 1, 1, 1, 256, 1, 1, 0, (void *)g_stream, args, nullptr);
  if (rc != 0) return -(1000 + (int)rc);
  int hIdx = -1;
  fcuda_ts_untimed_transfer();
  cudaError_t e = cudaMemcpy(&hIdx, g_argmax_idx, sizeof(int), cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) { cudaGetLastError(); return -(1000 + (int)e); }
  g_host_bytes += sizeof(int);
  return hIdx;
}

#else

extern "C" int fcuda_kslot_supported(void) { return FCUDA_KSLOT_SUPPORTED; }

extern "C" int fcuda_kslot_load(const void *image, const char *entry, void **outLib, void **outKern) {
#if FCUDA_KSLOT_SUPPORTED
  if (!image || !entry || !outLib || !outKern) return 1;
  cudaLibrary_t lib = nullptr;
  cudaError_t e = cudaLibraryLoadData(&lib, image, nullptr, nullptr, 0, nullptr, nullptr, 0);
  if (e != cudaSuccess || !lib) { cudaGetLastError(); return 1000 + (int)e; }
  cudaKernel_t k = nullptr;
  e = cudaLibraryGetKernel(&k, lib, entry);
  if (e != cudaSuccess || !k) { cudaGetLastError(); cudaLibraryUnload(lib); return 1000 + (int)e; }
  *outLib = (void *)lib;
  *outKern = (void *)k;
  return 0;
#else
  (void)image; (void)entry; (void)outLib; (void)outKern;
  return 2;
#endif
}

extern "C" int fcuda_kslot_unload(void *lib) {
#if FCUDA_KSLOT_SUPPORTED
  if (!lib) return 0;
  cudaError_t e = cudaLibraryUnload((cudaLibrary_t)lib);
  if (e != cudaSuccess) { cudaGetLastError(); return 1000 + (int)e; }
  return 0;
#else
  (void)lib;
  return 2;
#endif
}

extern "C" int fcuda_kslot_argmax_f32(void *kern, const float *dLogits, int n) {
#if FCUDA_KSLOT_SUPPORTED
  if (!kern) return -2;
  if (!ensure_argmax_idx()) return -1;
  const float *l = dLogits;
  int count = n;
  int *out = g_argmax_idx;
  void *args[] = {(void *)&l, (void *)&count, (void *)&out};
  cudaError_t e = cudaLaunchKernel((const void *)(cudaKernel_t)kern, dim3(1), dim3(256), args, 0, g_stream);
  if (e != cudaSuccess) { cudaGetLastError(); return -(1000 + (int)e); }
  int hIdx = -1;
  fcuda_ts_untimed_transfer();
  e = cudaMemcpy(&hIdx, g_argmax_idx, sizeof(int), cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) { cudaGetLastError(); return -(1000 + (int)e); }
  g_host_bytes += sizeof(int);
  return hIdx;
#else
  (void)kern; (void)dLogits; (void)n;
  return -2;
#endif
}

#endif
