// Hot-swappable PTX kernel slots loaded through the CUDA runtime library API
// (cudaLibraryLoadData / cudaLibraryGetKernel), so the default build never links
// libcuda. Same translation unit as spec_graph.cuh: reuses g_stream and the
// persistent argmax index buffer.

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
#define FCUDA_KSLOT_SUPPORTED 1
#else
#define FCUDA_KSLOT_SUPPORTED 0
#endif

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

// Launch contract: kernel(const float *logits, int n, int *out_idx) on <<<1, 256>>>.
// Returns the index, or a negative value (-1 index buffer, -(1000+err) launch/copy).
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
  fcuda_ts_untimed_transfer();
  int hIdx = -1;
  e = cudaMemcpy(&hIdx, g_argmax_idx, sizeof(int), cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) { cudaGetLastError(); return -(1000 + (int)e); }
  g_host_bytes += sizeof(int);
  return hIdx;
#else
  (void)kern; (void)dLogits; (void)n;
  return -2;
#endif
}
