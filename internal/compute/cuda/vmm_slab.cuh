#ifndef FAK_CUDA_VMM_SLAB_CUH
#define FAK_CUDA_VMM_SLAB_CUH

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __linux__
#include <dlfcn.h>
#include <unistd.h>

typedef int fcuda_cu_result_t;
typedef int fcuda_cu_device_t;
typedef uint64_t fcuda_cu_devptr_t;
typedef uint64_t fcuda_cu_mem_handle_t;

typedef struct {
    int type;
    int id;
} fcuda_cu_mem_location_t;

typedef struct {
    int type;
    int requestedHandleTypes;
    fcuda_cu_mem_location_t location;
    void *win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
} fcuda_cu_mem_alloc_prop_t;

typedef struct {
    fcuda_cu_mem_location_t location;
    int flags;
} fcuda_cu_mem_access_desc_t;

enum {
    FCUDA_CU_SUCCESS = 0,
    FCUDA_CU_MEM_ALLOC_PINNED = 1,
    FCUDA_CU_MEM_LOC_DEVICE = 1,
    FCUDA_CU_MEM_HANDLE_POSIX_FD = 0x1,
    FCUDA_CU_MEM_GRAN_MINIMUM = 0,
    FCUDA_CU_MEM_ACCESS_READWRITE = 3,
    FCUDA_CU_MEM_ACCESS_READ = 1
};

typedef fcuda_cu_result_t (*pfn_cuDeviceGet)(fcuda_cu_device_t *, int);
typedef fcuda_cu_result_t (*pfn_cuMemGetAllocationGranularity)(size_t *, const fcuda_cu_mem_alloc_prop_t *, int);
typedef fcuda_cu_result_t (*pfn_cuMemCreate)(fcuda_cu_mem_handle_t *, size_t, const fcuda_cu_mem_alloc_prop_t *, unsigned long long);
typedef fcuda_cu_result_t (*pfn_cuMemAddressReserve)(fcuda_cu_devptr_t *, size_t, size_t, fcuda_cu_devptr_t, unsigned long long);
typedef fcuda_cu_result_t (*pfn_cuMemMap)(fcuda_cu_devptr_t, size_t, size_t, fcuda_cu_mem_handle_t, unsigned long long);
typedef fcuda_cu_result_t (*pfn_cuMemSetAccess)(fcuda_cu_devptr_t, size_t, const fcuda_cu_mem_access_desc_t *, size_t);
typedef fcuda_cu_result_t (*pfn_cuMemExportToShareableHandle)(void *, fcuda_cu_mem_handle_t, int, unsigned long long);
typedef fcuda_cu_result_t (*pfn_cuMemImportFromShareableHandle)(fcuda_cu_mem_handle_t *, void *, int);
typedef fcuda_cu_result_t (*pfn_cuMemUnmap)(fcuda_cu_devptr_t, size_t);
typedef fcuda_cu_result_t (*pfn_cuMemRelease)(fcuda_cu_mem_handle_t);
typedef fcuda_cu_result_t (*pfn_cuMemAddressFree)(fcuda_cu_devptr_t, size_t);

struct fcuda_vmm_api {
    int loaded;
    int available;
    pfn_cuDeviceGet device_get;
    pfn_cuMemGetAllocationGranularity get_granularity;
    pfn_cuMemCreate mem_create;
    pfn_cuMemAddressReserve addr_reserve;
    pfn_cuMemMap mem_map;
    pfn_cuMemSetAccess set_access;
    pfn_cuMemExportToShareableHandle export_handle;
    pfn_cuMemImportFromShareableHandle import_handle;
    pfn_cuMemUnmap mem_unmap;
    pfn_cuMemRelease mem_release;
    pfn_cuMemAddressFree addr_free;
};

static fcuda_vmm_api g_vmm_api = {0};

static int fcuda_vmm_ensure_loaded(void) {
    if (g_vmm_api.loaded) {
        return g_vmm_api.available;
    }
    g_vmm_api.loaded = 1;
    void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        return 0;
    }
    g_vmm_api.device_get = (pfn_cuDeviceGet)dlsym(lib, "cuDeviceGet");
    g_vmm_api.get_granularity = (pfn_cuMemGetAllocationGranularity)dlsym(lib, "cuMemGetAllocationGranularity");
    g_vmm_api.mem_create = (pfn_cuMemCreate)dlsym(lib, "cuMemCreate");
    g_vmm_api.addr_reserve = (pfn_cuMemAddressReserve)dlsym(lib, "cuMemAddressReserve");
    g_vmm_api.mem_map = (pfn_cuMemMap)dlsym(lib, "cuMemMap");
    g_vmm_api.set_access = (pfn_cuMemSetAccess)dlsym(lib, "cuMemSetAccess");
    g_vmm_api.export_handle = (pfn_cuMemExportToShareableHandle)dlsym(lib, "cuMemExportToShareableHandle");
    g_vmm_api.import_handle = (pfn_cuMemImportFromShareableHandle)dlsym(lib, "cuMemImportFromShareableHandle");
    g_vmm_api.mem_unmap = (pfn_cuMemUnmap)dlsym(lib, "cuMemUnmap");
    g_vmm_api.mem_release = (pfn_cuMemRelease)dlsym(lib, "cuMemRelease");
    g_vmm_api.addr_free = (pfn_cuMemAddressFree)dlsym(lib, "cuMemAddressFree");
    if (g_vmm_api.device_get && g_vmm_api.get_granularity && g_vmm_api.mem_create &&
        g_vmm_api.addr_reserve && g_vmm_api.mem_map && g_vmm_api.set_access &&
        g_vmm_api.export_handle && g_vmm_api.import_handle &&
        g_vmm_api.mem_unmap && g_vmm_api.mem_release && g_vmm_api.addr_free) {
        g_vmm_api.available = 1;
    }
    return g_vmm_api.available;
}

extern "C" int fcuda_vmm_available(void) {
    return fcuda_vmm_ensure_loaded();
}

extern "C" size_t fcuda_vmm_granularity(void) {
    if (!fcuda_vmm_ensure_loaded()) return 0;
    cudaFree(0);
    fcuda_cu_device_t dev = 0;
    if (g_vmm_api.device_get(&dev, 0) != FCUDA_CU_SUCCESS) return 0;
    fcuda_cu_mem_alloc_prop_t prop = {};
    prop.type = FCUDA_CU_MEM_ALLOC_PINNED;
    prop.requestedHandleTypes = FCUDA_CU_MEM_HANDLE_POSIX_FD;
    prop.location.type = FCUDA_CU_MEM_LOC_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    if (g_vmm_api.get_granularity(&gran, &prop, FCUDA_CU_MEM_GRAN_MINIMUM) != FCUDA_CU_SUCCESS) return 0;
    return gran;
}

extern "C" int fcuda_vmm_slab_create(size_t bytes, void **base_ptr, int *export_fd) {
    if (!base_ptr || !export_fd || bytes == 0 || !fcuda_vmm_ensure_loaded()) return -1;
    *base_ptr = nullptr;
    *export_fd = -1;
    cudaFree(0);
    fcuda_cu_device_t dev = 0;
    if (g_vmm_api.device_get(&dev, 0) != FCUDA_CU_SUCCESS) return -2;
    fcuda_cu_mem_alloc_prop_t prop = {};
    prop.type = FCUDA_CU_MEM_ALLOC_PINNED;
    prop.requestedHandleTypes = FCUDA_CU_MEM_HANDLE_POSIX_FD;
    prop.location.type = FCUDA_CU_MEM_LOC_DEVICE;
    prop.location.id = dev;
    fcuda_cu_mem_handle_t handle = 0;
    if (g_vmm_api.mem_create(&handle, bytes, &prop, 0) != FCUDA_CU_SUCCESS) return -3;
    fcuda_cu_devptr_t ptr = 0;
    if (g_vmm_api.addr_reserve(&ptr, bytes, 0, 0, 0) != FCUDA_CU_SUCCESS) {
        g_vmm_api.mem_release(handle);
        return -4;
    }
    if (g_vmm_api.mem_map(ptr, bytes, 0, handle, 0) != FCUDA_CU_SUCCESS) {
        g_vmm_api.addr_free(ptr, bytes);
        g_vmm_api.mem_release(handle);
        return -5;
    }
    fcuda_cu_mem_access_desc_t acc = {};
    acc.location.type = FCUDA_CU_MEM_LOC_DEVICE;
    acc.location.id = dev;
    acc.flags = FCUDA_CU_MEM_ACCESS_READWRITE;
    if (g_vmm_api.set_access(ptr, bytes, &acc, 1) != FCUDA_CU_SUCCESS) {
        g_vmm_api.mem_unmap(ptr, bytes);
        g_vmm_api.addr_free(ptr, bytes);
        g_vmm_api.mem_release(handle);
        return -6;
    }
    int fd = -1;
    if (g_vmm_api.export_handle(&fd, handle, FCUDA_CU_MEM_HANDLE_POSIX_FD, 0) != FCUDA_CU_SUCCESS) {
        g_vmm_api.mem_unmap(ptr, bytes);
        g_vmm_api.addr_free(ptr, bytes);
        g_vmm_api.mem_release(handle);
        return -7;
    }
    g_vmm_api.mem_release(handle);
    *base_ptr = (void *)(uintptr_t)ptr;
    *export_fd = fd;
    return 0;
}

extern "C" int fcuda_vmm_slab_import(int export_fd, size_t bytes, void **base_ptr) {
    if (!base_ptr || export_fd < 0 || bytes == 0 || !fcuda_vmm_ensure_loaded()) return -1;
    *base_ptr = nullptr;
    cudaFree(0);
    fcuda_cu_device_t dev = 0;
    if (g_vmm_api.device_get(&dev, 0) != FCUDA_CU_SUCCESS) return -2;
    fcuda_cu_mem_handle_t handle = 0;
    if (g_vmm_api.import_handle(&handle, (void *)(uintptr_t)export_fd, FCUDA_CU_MEM_HANDLE_POSIX_FD) != FCUDA_CU_SUCCESS) {
        return -3;
    }
    fcuda_cu_devptr_t ptr = 0;
    if (g_vmm_api.addr_reserve(&ptr, bytes, 0, 0, 0) != FCUDA_CU_SUCCESS) {
        g_vmm_api.mem_release(handle);
        return -4;
    }
    if (g_vmm_api.mem_map(ptr, bytes, 0, handle, 0) != FCUDA_CU_SUCCESS) {
        g_vmm_api.addr_free(ptr, bytes);
        g_vmm_api.mem_release(handle);
        return -5;
    }
    g_vmm_api.mem_release(handle);
    fcuda_cu_mem_access_desc_t acc = {};
    acc.location.type = FCUDA_CU_MEM_LOC_DEVICE;
    acc.location.id = dev;
    acc.flags = FCUDA_CU_MEM_ACCESS_READ;
    if (g_vmm_api.set_access(ptr, bytes, &acc, 1) != FCUDA_CU_SUCCESS) {
        g_vmm_api.mem_unmap(ptr, bytes);
        g_vmm_api.addr_free(ptr, bytes);
        return -6;
    }
    *base_ptr = (void *)(uintptr_t)ptr;
    return 0;
}

extern "C" int fcuda_vmm_slab_release(void *base_ptr, size_t bytes) {
    if (!base_ptr || bytes == 0 || !fcuda_vmm_ensure_loaded()) return -1;
    fcuda_cu_devptr_t ptr = (fcuda_cu_devptr_t)(uintptr_t)base_ptr;
    int r1 = g_vmm_api.mem_unmap(ptr, bytes);
    int r2 = g_vmm_api.addr_free(ptr, bytes);
    return (r1 == FCUDA_CU_SUCCESS && r2 == FCUDA_CU_SUCCESS) ? 0 : -2;
}

#else

extern "C" int fcuda_vmm_available(void) { return 0; }
extern "C" size_t fcuda_vmm_granularity(void) { return 0; }
extern "C" int fcuda_vmm_slab_create(size_t bytes, void **base_ptr, int *export_fd) {
    (void)bytes; (void)base_ptr; (void)export_fd;
    return -1;
}
extern "C" int fcuda_vmm_slab_import(int export_fd, size_t bytes, void **base_ptr) {
    (void)export_fd; (void)bytes; (void)base_ptr;
    return -1;
}
extern "C" int fcuda_vmm_slab_release(void *base_ptr, size_t bytes) {
    (void)base_ptr; (void)bytes;
    return -1;
}

#endif

extern "C" int fcuda_vmm_h2d_copy(void *dst_device, const void *src_host, size_t bytes) {
    if (!dst_device || !src_host || bytes == 0) return 0;
    fcuda_ts_untimed_transfer();
    return (int)cudaMemcpy(dst_device, src_host, bytes, cudaMemcpyHostToDevice);
}

extern "C" int fcuda_slab_pinned_alloc(size_t bytes, void **host_ptr) {
    if (!host_ptr || bytes == 0) return -1;
    *host_ptr = nullptr;
    return (int)cudaHostAlloc(host_ptr, bytes, cudaHostAllocDefault);
}

extern "C" void fcuda_slab_pinned_free(void *host_ptr) {
    if (host_ptr) cudaFreeHost(host_ptr);
}

extern "C" int fcuda_slab_h2d_multistream(void *dst_slab, const void *pinned_host_slab, size_t bytes, int num_streams) {
    if (!dst_slab || !pinned_host_slab || bytes == 0) return -1;
    if (num_streams < 1) num_streams = 1;
    if (num_streams > 8) num_streams = 8;
    cudaStream_t streams[8] = {};
    int created = 0;
    for (int i = 0; i < num_streams; i++) {
        if (cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking) != cudaSuccess) {
            for (int j = 0; j < created; j++) cudaStreamDestroy(streams[j]);
            return -2;
        }
        created++;
    }
    size_t chunk = (bytes + (size_t)num_streams - 1) / (size_t)num_streams;
    int err = 0;
    for (int i = 0; i < num_streams; i++) {
        size_t off = (size_t)i * chunk;
        if (off >= bytes) break;
        size_t len = bytes - off;
        if (len > chunk) len = chunk;
        fcuda_ts_untimed_transfer();
        if (cudaMemcpyAsync((char *)dst_slab + off, (const char *)pinned_host_slab + off, len, cudaMemcpyHostToDevice, streams[i]) != cudaSuccess) {
            err = -3;
            break;
        }
    }
    for (int i = 0; i < created; i++) {
        if (cudaStreamSynchronize(streams[i]) != cudaSuccess && err == 0) err = -4;
        cudaStreamDestroy(streams[i]);
    }
    return err;
}

#endif
