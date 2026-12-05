package compute

import (
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

func TestHotPathNext100Bug71_CUDADirectStorageSlabDoubleFree(t *testing.T) {
	t.Run("DoubleFreeAliasing", func(t *testing.T) {
		slab, err := NewCUDADirectStorageMemorySlab(CUDADirectStorageConfig{
			BlockSize:   4096,
			TotalBlocks: 2,
			BaseAddress: 0x8000000000,
		})
		if err != nil {
			t.Fatalf("NewCUDADirectStorageMemorySlab failed: %v", err)
		}

		blk, err := slab.AllocBlock(10)
		if err != nil {
			t.Fatalf("AllocBlock(10) failed: %v", err)
		}
		if err := slab.FreeBlock(blk.BlockID); err != nil {
			t.Fatalf("first FreeBlock(%d) failed: %v", blk.BlockID, err)
		}
		if err := slab.FreeBlock(blk.BlockID); err == nil {
			t.Fatalf("second FreeBlock(%d) succeeded, want double-free error", blk.BlockID)
		}

		b2, err := slab.AllocBlock(20)
		if err != nil {
			t.Fatalf("AllocBlock(20) failed: %v", err)
		}
		b3, err := slab.AllocBlock(30)
		if err != nil {
			t.Fatalf("AllocBlock(30) failed: %v", err)
		}
		if b2.BlockID == b3.BlockID || b2.VRAMAddress == b3.VRAMAddress {
			t.Fatalf("double-free aliased LBA 20 and LBA 30 to same block: b2=(%d, %#x) b3=(%d, %#x)",
				b2.BlockID, b2.VRAMAddress, b3.BlockID, b3.VRAMAddress)
		}

		stats := slab.Stats()
		if stats.FreeBlocks != 0 || stats.AllocatedBlocks != 2 {
			t.Fatalf("unexpected stats after full allocation: %+v", stats)
		}
		if _, err := slab.AllocBlock(40); err == nil {
			t.Fatalf("AllocBlock(40) succeeded on exhausted slab")
		}
	})

	t.Run("DoubleFreeDoesNotClobberLBA0", func(t *testing.T) {
		slab, err := NewCUDADirectStorageMemorySlab(CUDADirectStorageConfig{
			BlockSize:   4096,
			TotalBlocks: 2,
			BaseAddress: 0x8000000000,
		})
		if err != nil {
			t.Fatalf("NewCUDADirectStorageMemorySlab failed: %v", err)
		}

		b0, err := slab.AllocBlock(0)
		if err != nil {
			t.Fatalf("AllocBlock(0) failed: %v", err)
		}
		b1, err := slab.AllocBlock(1)
		if err != nil {
			t.Fatalf("AllocBlock(1) failed: %v", err)
		}
		if err := slab.FreeBlock(b1.BlockID); err != nil {
			t.Fatalf("first FreeBlock(%d) failed: %v", b1.BlockID, err)
		}
		if err := slab.FreeBlock(b1.BlockID); err == nil {
			t.Fatalf("second FreeBlock(%d) succeeded, want error", b1.BlockID)
		}

		hit0, err := slab.AllocBlock(0)
		if err != nil {
			t.Fatalf("AllocBlock(0) cache hit failed: %v", err)
		}
		if hit0.BlockID != b0.BlockID {
			t.Fatalf("AllocBlock(0) returned block %d, want %d", hit0.BlockID, b0.BlockID)
		}
	})

	t.Run("WriteReadAndEvictAllocationTracking", func(t *testing.T) {
		slab, err := NewCUDADirectStorageMemorySlab(CUDADirectStorageConfig{
			BlockSize:   4096,
			TotalBlocks: 2,
			BaseAddress: 0x8000000000,
		})
		if err != nil {
			t.Fatalf("NewCUDADirectStorageMemorySlab failed: %v", err)
		}

		if err := slab.FreeBlock(1); err == nil {
			t.Fatalf("FreeBlock(1) on unallocated block succeeded, want error")
		}

		if err := slab.WriteBlock(100, []byte("payload")); err != nil {
			t.Fatalf("WriteBlock(100) failed: %v", err)
		}
		writtenBlk := slab.GetLRUBlock()
		if writtenBlk == nil {
			t.Fatalf("expected non-nil block after WriteBlock")
		}
		if err := slab.FreeBlock(writtenBlk.BlockID); err != nil {
			t.Fatalf("FreeBlock after WriteBlock failed: %v", err)
		}
		if err := slab.FreeBlock(writtenBlk.BlockID); err == nil {
			t.Fatalf("second FreeBlock after WriteBlock succeeded, want error")
		}

		if _, err := slab.ReadBlock(200); err != nil {
			t.Fatalf("ReadBlock(200) failed: %v", err)
		}
		evicted, err := slab.EvictLRU()
		if err != nil {
			t.Fatalf("EvictLRU failed: %v", err)
		}
		if err := slab.FreeBlock(evicted.BlockID); err == nil {
			t.Fatalf("FreeBlock on evicted block %d succeeded, want error", evicted.BlockID)
		}

		stats := slab.Stats()
		if stats.FreeBlocks != 2 || stats.AllocatedBlocks != 0 {
			t.Fatalf("unexpected stats after cleanup: %+v", stats)
		}
	})
}

func TestHotPathNext100Bug72_CUDASessionReadArgmaxCloseRaceAndKVPos(t *testing.T) {
	raw, err := os.ReadFile("cuda_stream.go")
	if err != nil {
		t.Fatalf("read cuda_stream.go: %v", err)
	}
	rawStr := string(raw)
	pkgIdx := strings.Index(rawStr, "package compute")
	if pkgIdx < 0 {
		t.Fatal("missing package compute in cuda_stream.go")
	}
	streamSrc := rawStr[pkgIdx:]

	cgoOpen := string([]byte{'/', '*'})
	cgoClose := string([]byte{'*', '/'})
	stubSrc := "package compute\n\n" + cgoOpen + "\n#include \"cuda_backend.h\"\n" + cgoClose + "\nimport \"C\"\n\n" + bug72StubGoBody

	dir := t.TempDir()
	files := map[string]string{
		"go.mod":         "module cudastreamwitness\ngo 1.26\n",
		"cuda_stream.go": streamSrc,
		"cuda_backend.h": bug72BackendHeader,
		"mock_cuda.c":    bug72MockC,
		"stub.go":        stubSrc,
		"stream_test.go": bug72StreamTestGo,
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	goBin := filepath.Join(runtime.GOROOT(), "bin", "go")
	cmd := exec.CommandContext(t.Context(), goBin, "test", "-race", "-count=1", "-v", ".")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOWORK=off", "CGO_ENABLED=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("cuda_stream witness failed: %v\n%s", err, out)
	}
	_ = reflect.DeepEqual
}

const bug72BackendHeader = `
#ifndef FAK_CUDA_BACKEND_H
#define FAK_CUDA_BACKEND_H
#include <stddef.h>
#include <stdint.h>
typedef struct fcuda_session fcuda_session_t;
int fcuda_session_create(fcuda_session_t **out, int tf32);
void fcuda_session_destroy(fcuda_session_t *s);
void fcuda_session_set_tf32(fcuda_session_t *s, int on);
int fcuda_session_sync(fcuda_session_t *s);
void *fcuda_session_malloc(fcuda_session_t *s, size_t bytes);
void fcuda_session_free(fcuda_session_t *s, void *d);
size_t fcuda_session_live_allocations(fcuda_session_t *s);
int fcuda_session_h2d_async(fcuda_session_t *s, void *d, const void *h, size_t bytes);
int fcuda_session_d2h_async(fcuda_session_t *s, void *h, const void *d, size_t bytes);
int fcuda_session_d2d_async(fcuda_session_t *s, void *dst, const void *src, size_t bytes);
int fcuda_session_matmul_f32(fcuda_session_t *s, const float *dW, const float *dX, float *dY, int out, int in, int P);
int fcuda_session_matmul_f16(fcuda_session_t *s, const void *dWhalf, const float *dX, float *dY, int out, int in, int P, int colMajor);
int fcuda_session_q8_matmul_f32(fcuda_session_t *s, const int8_t *dW, const float *dScales, const float *dX, float *dY, int out, int in, int P, int block);
int fcuda_session_q4k_matmul_f32(fcuda_session_t *s, const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
void fcuda_session_rmsnorm_f32(fcuda_session_t *s, const float *dX, const float *dW, float *dY, int rows, int n, float eps);
void fcuda_session_rope_f32(fcuda_session_t *s, float *dX, int pos, int nHeads, int headDim, double theta);
void fcuda_session_swiglu_f32(fcuda_session_t *s, const float *dG, const float *dU, float *dY, int n);
void fcuda_session_add_f32(fcuda_session_t *s, float *dDst, const float *dSrc, int n);
void fcuda_session_add_bias_f32(fcuda_session_t *s, float *dDst, const float *dBias, int rows, int width);
void fcuda_session_flash_attention_f32(fcuda_session_t *s, const float *dQ, const float *dK, const float *dV, float *dOut, int nPos, int maxPos, int nH, int nKV, int hd, float scale);
void fcuda_session_kv_write(fcuda_session_t *s, float *dstBase, const float *src, int offset, int n);
int fcuda_session_argmax_f32(fcuda_session_t *s, const float *dLogits, int n);
int mock_uaf_count(void);
void mock_reset_uaf(void);
#endif
`

const bug72MockC = `
#include <stdlib.h>
#include <string.h>
#include "cuda_backend.h"
#ifdef _WIN32
#include <windows.h>
static void mock_yield(void) { SwitchToThread(); }
#else
#include <sched.h>
static void mock_yield(void) { sched_yield(); }
#endif

struct fcuda_session {
	int alive;
	int inflight;
};

static struct fcuda_session g_slots[2048];
static int g_next_slot = 0;
static int g_uaf = 0;

int mock_uaf_count(void) {
	return __atomic_load_n(&g_uaf, __ATOMIC_SEQ_CST);
}

void mock_reset_uaf(void) {
	__atomic_store_n(&g_uaf, 0, __ATOMIC_SEQ_CST);
}

int fcuda_session_create(fcuda_session_t **out, int tf32) {
	(void)tf32;
	if (!out) return 1;
	int idx = __atomic_fetch_add(&g_next_slot, 1, __ATOMIC_SEQ_CST) % 2048;
	fcuda_session_t *s = &g_slots[idx];
	__atomic_store_n(&s->inflight, 0, __ATOMIC_SEQ_CST);
	__atomic_store_n(&s->alive, 1, __ATOMIC_SEQ_CST);
	*out = s;
	return 0;
}

void fcuda_session_destroy(fcuda_session_t *s) {
	if (!s) return;
	if (__atomic_load_n(&s->inflight, __ATOMIC_SEQ_CST) > 0) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
	}
	if (__atomic_exchange_n(&s->alive, 0, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
	}
}

void fcuda_session_set_tf32(fcuda_session_t *s, int on) { (void)s; (void)on; }

int fcuda_session_sync(fcuda_session_t *s) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		return 1;
	}
	return 0;
}

void *fcuda_session_malloc(fcuda_session_t *s, size_t bytes) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		return NULL;
	}
	return calloc(1, bytes ? bytes : 1);
}

void fcuda_session_free(fcuda_session_t *s, void *d) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		return;
	}
	free(d);
}

size_t fcuda_session_live_allocations(fcuda_session_t *s) { (void)s; return 0; }

int fcuda_session_h2d_async(fcuda_session_t *s, void *d, const void *h, size_t bytes) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		return 1;
	}
	if (bytes > 0) memcpy(d, h, bytes);
	return 0;
}

int fcuda_session_d2h_async(fcuda_session_t *s, void *h, const void *d, size_t bytes) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		return 1;
	}
	__atomic_fetch_add(&s->inflight, 1, __ATOMIC_SEQ_CST);
	mock_yield();
	if (__atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		__atomic_fetch_sub(&s->inflight, 1, __ATOMIC_SEQ_CST);
		return 1;
	}
	if (bytes > 0 && d && h) memcpy(h, d, bytes);
	__atomic_fetch_sub(&s->inflight, 1, __ATOMIC_SEQ_CST);
	return 0;
}

int fcuda_session_d2d_async(fcuda_session_t *s, void *dst, const void *src, size_t bytes) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		return 1;
	}
	if (bytes > 0 && dst && src) memmove(dst, src, bytes);
	return 0;
}

int fcuda_session_matmul_f32(fcuda_session_t *s, const float *dW, const float *dX, float *dY, int out, int in, int P) {
	(void)s; (void)dW; (void)dX; (void)dY; (void)out; (void)in; (void)P;
	return 0;
}
int fcuda_session_matmul_f16(fcuda_session_t *s, const void *dWhalf, const float *dX, float *dY, int out, int in, int P, int colMajor) {
	(void)s; (void)dWhalf; (void)dX; (void)dY; (void)out; (void)in; (void)P; (void)colMajor;
	return 0;
}
int fcuda_session_q8_matmul_f32(fcuda_session_t *s, const int8_t *dW, const float *dScales, const float *dX, float *dY, int out, int in, int P, int block) {
	(void)s; (void)dW; (void)dScales; (void)dX; (void)dY; (void)out; (void)in; (void)P; (void)block;
	return 0;
}
int fcuda_session_q4k_matmul_f32(fcuda_session_t *s, const uint8_t *dW, const float *dX, float *dY, int out, int in, int P) {
	(void)s; (void)dW; (void)dX; (void)dY; (void)out; (void)in; (void)P;
	return 0;
}
void fcuda_session_rmsnorm_f32(fcuda_session_t *s, const float *dX, const float *dW, float *dY, int rows, int n, float eps) {
	(void)s; (void)dX; (void)dW; (void)dY; (void)rows; (void)n; (void)eps;
}
void fcuda_session_rope_f32(fcuda_session_t *s, float *dX, int pos, int nHeads, int headDim, double theta) {
	(void)s; (void)dX; (void)pos; (void)nHeads; (void)headDim; (void)theta;
}
void fcuda_session_swiglu_f32(fcuda_session_t *s, const float *dG, const float *dU, float *dY, int n) {
	(void)s; (void)dG; (void)dU; (void)dY; (void)n;
}
void fcuda_session_add_f32(fcuda_session_t *s, float *dDst, const float *dSrc, int n) {
	(void)s; (void)dDst; (void)dSrc; (void)n;
}
void fcuda_session_add_bias_f32(fcuda_session_t *s, float *dDst, const float *dBias, int rows, int width) {
	(void)s; (void)dDst; (void)dBias; (void)rows; (void)width;
}
void fcuda_session_flash_attention_f32(fcuda_session_t *s, const float *dQ, const float *dK, const float *dV, float *dOut, int nPos, int maxPos, int nH, int nKV, int hd, float scale) {
	(void)s; (void)dQ; (void)dK; (void)dV; (void)dOut; (void)nPos; (void)maxPos; (void)nH; (void)nKV; (void)hd; (void)scale;
}
void fcuda_session_kv_write(fcuda_session_t *s, float *dstBase, const float *src, int offset, int n) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		return;
	}
	if (dstBase && src && n > 0) memcpy(dstBase + offset, src, (size_t)n * sizeof(float));
}
int fcuda_session_argmax_f32(fcuda_session_t *s, const float *dLogits, int n) {
	if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1 || !dLogits || n <= 0) {
		if (!s || __atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
			__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		}
		return -1;
	}
	__atomic_fetch_add(&s->inflight, 1, __ATOMIC_SEQ_CST);
	mock_yield();
	if (__atomic_load_n(&s->alive, __ATOMIC_SEQ_CST) != 1) {
		__atomic_fetch_add(&g_uaf, 1, __ATOMIC_SEQ_CST);
		__atomic_fetch_sub(&s->inflight, 1, __ATOMIC_SEQ_CST);
		return -1;
	}
	int best = 0;
	for (int i = 1; i < n; i++) {
		if (dLogits[i] > dLogits[best]) best = i;
	}
	__atomic_fetch_sub(&s->inflight, 1, __ATOMIC_SEQ_CST);
	return best;
}
`

const bug72StubGoBody = `
import (
	"fmt"
	"sync"
	"unsafe"
)

type CorrectnessClass int
type Caps struct{ ConcurrentStreams bool }
type DeviceFaultLatch struct{}
type Dtype int

const (
	F32 Dtype = iota + 1
	F16
	Q8_0
	Q4_K
)

func (d Dtype) Bytes() int {
	switch d {
	case F16:
		return 2
	default:
		return 4
	}
}

func (d Dtype) String() string {
	return fmt.Sprintf("dtype(%d)", int(d))
}

type Layout int

const RowMajor Layout = 0

type MemoryClass int

const MemoryActivation MemoryClass = 1

type KVPrecision int

const KVPrecisionF32 KVPrecision = 0

type QuantSpec struct{ Block int }
type Buffer interface{}
type HostBuffer interface{ F32() []float32 }
type hostBuf []float32

func (h hostBuf) F32() []float32 { return h }

type Tensor struct {
	Shape  []int
	Dtype  Dtype
	Layout Layout
	Quant  QuantSpec
	buf    Buffer
}

func (t Tensor) Numel() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

type KVConfig struct {
	NumLayers  int
	NumKVHeads int
	HeadDim    int
	Precision  KVPrecision
	RopeTheta  float64
}

type KVStore interface {
	AppendKV(layer int, kRaw, kRoPE, v Tensor, pos int)
	Len() int
	KeysView(layer int) Tensor
	ValuesView(layer int) Tensor
	Pos() []int
	Evict(from, n int) int
	Clone() KVStore
	ResidentBytes() int64
	Free()
}

type Backend interface {
	Name() string
	Tier() string
	Class() CorrectnessClass
	Caps() Caps
	Host(t Tensor) ([]float32, bool)
	DeviceFaultLatch() *DeviceFaultLatch
	DeviceLocalCeiling() (int64, bool)
	SupportsDeviceWeightDtype(dt Dtype) bool
	GraphBegin() bool
	Upload(t Tensor, as Dtype) Tensor
	Read(t Tensor) []float32
	Argmax(logits Tensor) int
	Free(t Tensor)
	MatMul(w, x Tensor) Tensor
	BatchedMatMul(w, X Tensor, P int) Tensor
	RMSNorm(x, weight Tensor, eps float32) Tensor
	RoPE(x Tensor, pos, nHeads, headDim int, theta float64) Tensor
	SwiGLU(gate, up Tensor) Tensor
	AddInPlace(dst, src Tensor)
	AddBias(dst, bias Tensor)
	Attention(q Tensor, kv KVStore, layer int, causal bool, grp int, scale float32) Tensor
	NewKV(cfg KVConfig) KVStore
}

type CUDAOpError struct {
	Op    string
	Site  string
	Code  int
	Msg   string
	Class MemoryClass
}

func (e *CUDAOpError) Error() string {
	return fmt.Sprintf("%s/%s(%d): %s", e.Op, e.Site, e.Code, e.Msg)
}

type cudaBuf struct {
	ptr     unsafe.Pointer
	n       int
	class   MemoryClass
	sess    *cudaSession
	bornGen uint64
	view    bool
	scales  unsafe.Pointer
}

func (b *cudaBuf) invalidStateError(string) error { return nil }

type dslice struct {
	ptr unsafe.Pointer
	len int
	cap int
}

type cudaBackend struct{}

func (c *cudaBackend) Name() string                        { return "cuda" }
func (c *cudaBackend) Tier() string                        { return "gpu" }
func (c *cudaBackend) Class() CorrectnessClass             { return 0 }
func (c *cudaBackend) Caps() Caps                          { return Caps{ConcurrentStreams: true} }
func (c *cudaBackend) Host(Tensor) ([]float32, bool)       { return nil, false }
func (c *cudaBackend) DeviceFaultLatch() *DeviceFaultLatch { return nil }
func (c *cudaBackend) DeviceLocalCeiling() (int64, bool)   { return 0, false }
func (c *cudaBackend) SupportsDeviceWeightDtype(Dtype) bool { return true }
func (c *cudaBackend) GraphBegin() bool                    { return false }
func (c *cudaBackend) Upload(t Tensor, _ Dtype) Tensor     { return t }
func (c *cudaBackend) Read(Tensor) []float32               { return nil }
func (c *cudaBackend) Argmax(Tensor) int                   { return 0 }
func (c *cudaBackend) Free(Tensor)                         {}
func (c *cudaBackend) MatMul(Tensor, Tensor) Tensor        { return Tensor{} }
func (c *cudaBackend) BatchedMatMul(Tensor, Tensor, int) Tensor { return Tensor{} }
func (c *cudaBackend) RMSNorm(Tensor, Tensor, float32) Tensor   { return Tensor{} }
func (c *cudaBackend) RoPE(Tensor, int, int, int, float64) Tensor { return Tensor{} }
func (c *cudaBackend) SwiGLU(Tensor, Tensor) Tensor        { return Tensor{} }
func (c *cudaBackend) AddInPlace(Tensor, Tensor)           {}
func (c *cudaBackend) AddBias(Tensor, Tensor)              {}
func (c *cudaBackend) Attention(Tensor, KVStore, int, bool, int, float32) Tensor { return Tensor{} }
func (c *cudaBackend) NewKV(KVConfig) KVStore              { return nil }

var cudaMu sync.Mutex
var tf32Enabled bool

func AdmitDevice(Backend, string) error { return nil }

func makeTensor(_ *cudaBackend, dt Dtype, layout Layout, shape []int, _ any, b *cudaBuf) Tensor {
	return Tensor{Dtype: dt, Layout: layout, Shape: shape, buf: b}
}

func colMajorFlag(Tensor) C.int { return 0 }

func mockUAFCount() int { return int(C.mock_uaf_count()) }
func mockResetUAF()     { C.mock_reset_uaf() }
`

const bug72StreamTestGo = `package compute

import (
	"reflect"
	"sync"
	"testing"
)

func TestCUDASessionReadArgmaxCloseRace(t *testing.T) {
	mockResetUAF()
	be := &cudaBackend{}

	for i := 0; i < 32; i++ {
		sess, closeFn, err := be.NewStream()
		if err != nil {
			t.Fatalf("NewStream iter %d: %v", i, err)
		}
		ten := sess.Upload(Tensor{
			Dtype:  F32,
			Layout: RowMajor,
			Shape:  []int{4},
			buf:    hostBuf{1, 3, 2, 0},
		}, F32)

		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			defer func() { _ = recover() }()
			<-start
			_ = sess.Read(ten)
		}()
		go func() {
			defer wg.Done()
			<-start
			closeFn()
		}()
		close(start)
		wg.Wait()
	}

	for i := 0; i < 32; i++ {
		sess, closeFn, err := be.NewStream()
		if err != nil {
			t.Fatalf("NewStream argmax iter %d: %v", i, err)
		}
		ten := sess.Upload(Tensor{
			Dtype:  F32,
			Layout: RowMajor,
			Shape:  []int{4},
			buf:    hostBuf{1, 3, 2, 0},
		}, F32)

		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			defer func() { _ = recover() }()
			<-start
			_ = sess.Argmax(ten)
		}()
		go func() {
			defer wg.Done()
			<-start
			closeFn()
		}()
		close(start)
		wg.Wait()
	}

	if uaf := mockUAFCount(); uaf != 0 {
		t.Fatalf("detected %d use-after-free accesses on closed session", uaf)
	}

	sess, closeFn, err := be.NewStream()
	if err != nil {
		t.Fatalf("NewStream closed check: %v", err)
	}
	ten := sess.Upload(Tensor{
		Dtype:  F32,
		Layout: RowMajor,
		Shape:  []int{4},
		buf:    hostBuf{1, 3, 2, 0},
	}, F32)
	empty := Tensor{
		Dtype:  F32,
		Layout: RowMajor,
		Shape:  []int{0},
		buf:    &cudaBuf{},
	}
	closeFn()

	assertPanics := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s did not panic after close", name)
			}
		}()
		fn()
	}
	assertPanics("Read(empty)", func() { _ = sess.Read(empty) })
	assertPanics("Read(nonempty)", func() { _ = sess.Read(ten) })
	assertPanics("Argmax", func() { _ = sess.Argmax(ten) })

	if uaf := mockUAFCount(); uaf != 0 {
		t.Fatalf("post-close operations triggered %d invalid C calls", uaf)
	}
}

func TestCUDASessionKVResetAndEvictPos(t *testing.T) {
	be := &cudaBackend{}
	sess, closeFn, err := be.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer closeFn()

	cfg := KVConfig{NumLayers: 2, NumKVHeads: 2, HeadDim: 2}
	kv := sess.NewKV(cfg)
	defer kv.Free()

	w := cfg.NumKVHeads * cfg.HeadDim
	appendTok := func(pos int, base float32) {
		kHost := make(hostBuf, w)
		vHost := make(hostBuf, w)
		for i := 0; i < w; i++ {
			kHost[i] = base + float32(i)
			vHost[i] = base*10 + float32(i)
		}
		kDev := sess.Upload(Tensor{Dtype: F32, Layout: RowMajor, Shape: []int{w}, buf: kHost}, F32)
		vDev := sess.Upload(Tensor{Dtype: F32, Layout: RowMajor, Shape: []int{w}, buf: vHost}, F32)
		defer sess.Free(kDev)
		defer sess.Free(vDev)
		for l := 0; l < cfg.NumLayers; l++ {
			kv.AppendKV(l, kDev, kDev, vDev, pos)
		}
	}

	for p := 0; p < 4; p++ {
		appendTok(p, float32(p+1)*10)
	}
	if kv.Len() != 4 {
		t.Fatalf("Len() = %d, want 4", kv.Len())
	}
	if got := kv.Pos(); !reflect.DeepEqual(got, []int{0, 1, 2, 3}) {
		t.Fatalf("Pos() before Evict = %v, want [0 1 2 3]", got)
	}

	if removed := kv.Evict(0, 2); removed != 2 {
		t.Fatalf("Evict(0, 2) = %d, want 2", removed)
	}
	if kv.Len() != 2 {
		t.Fatalf("Len() after Evict = %d, want 2", kv.Len())
	}
	if got := kv.Pos(); !reflect.DeepEqual(got, []int{0, 1}) {
		t.Fatalf("Pos() after Evict(0, 2) = %v, want [0 1]", got)
	}

	gotK := sess.Read(kv.KeysView(0))
	wantK := []float32{30, 31, 32, 33, 40, 41, 42, 43}
	if !reflect.DeepEqual(gotK, wantK) {
		t.Fatalf("KeysView(0) after Evict(0, 2) = %v, want %v", gotK, wantK)
	}

	appendTok(2, 50)
	if kv.Len() != 3 {
		t.Fatalf("Len() after append post-Evict = %d, want 3", kv.Len())
	}
	if got := kv.Pos(); !reflect.DeepEqual(got, []int{0, 1, 2}) {
		t.Fatalf("Pos() after append post-Evict = %v, want [0 1 2]", got)
	}

	skv := kv.(*cudaSessionKV)
	skv.Reset()
	if kv.Len() != 0 {
		t.Fatalf("Len() after Reset = %d, want 0", kv.Len())
	}
	if got := kv.Pos(); len(got) != 0 {
		t.Fatalf("Pos() after Reset = %v, want empty", got)
	}

	appendTok(0, 60)
	if kv.Len() != 1 {
		t.Fatalf("Len() after append post-Reset = %d, want 1", kv.Len())
	}
	if got := kv.Pos(); !reflect.DeepEqual(got, []int{0}) {
		t.Fatalf("Pos() after append post-Reset = %v, want [0]", got)
	}
}
`
