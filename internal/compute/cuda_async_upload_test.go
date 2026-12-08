package compute

import (
	"bytes"
	"context"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestPinnedUploadRingConfigB300DefaultsAndOverrides(t *testing.T) {
	cfg := ResolveCUDAPinnedRingConfig(103, func(string) string { return "" })
	if cfg.Slots != 8 || cfg.SlotCapBytes != 64<<20 || cfg.Streams != 2 || cfg.MaxTotal != 512<<20 {
		t.Fatalf("unexpected B300 default config: %+v", cfg)
	}
	if total := int64(cfg.Slots) * int64(cfg.SlotCapBytes); total != 512<<20 {
		t.Fatalf("total ring = %d, want 512 MiB", total)
	}

	env := map[string]string{
		"FAK_CUDA_PINNED_SLOTS":       "16",
		"FAK_CUDA_PINNED_SLOT_CAP_MB": "64",
		"FAK_CUDA_COPY_STREAMS":       "4",
	}
	over := ResolveCUDAPinnedRingConfig(103, func(k string) string { return env[k] })
	if int64(over.Slots)*int64(over.SlotCapBytes) > MaxPinnedRingBytes {
		t.Fatalf("exceeded 512 MiB cap: %+v", over)
	}
	if over.Slots != 8 || over.Streams != 4 {
		t.Fatalf("unexpected clamped override config: %+v", over)
	}
}

func TestPinnedUploadSlotRingZeroCopyAcquireFillSubmitRecycle(t *testing.T) {
	ring := NewPinnedSlotRing(CUDAPinnedRingConfig{
		Slots:        2,
		SlotCapBytes: 4 << 20,
		Streams:      2,
		MaxTotal:     8 << 20,
	})

	s0, g0, buf0, err := ring.Acquire(1024)
	if err != nil {
		t.Fatalf("acquire 0: %v", err)
	}
	copy(buf0, bytes.Repeat([]byte{0xAA}, 1024))
	st0, err := ring.Submit(s0, g0)
	if err != nil {
		t.Fatalf("submit 0: %v", err)
	}

	s1, g1, buf1, err := ring.Acquire(2048)
	if err != nil {
		t.Fatalf("acquire 1: %v", err)
	}
	copy(buf1, bytes.Repeat([]byte{0xBB}, 2048))
	st1, err := ring.Submit(s1, g1)
	if err != nil {
		t.Fatalf("submit 1: %v", err)
	}
	if st0 == st1 {
		t.Fatalf("expected round-robin across copy streams, both got %d", st0)
	}

	if _, _, _, err := ring.Acquire(512); err != ErrPinnedRingBusy {
		t.Fatalf("expected ErrPinnedRingBusy, got %v", err)
	}

	if err := ring.Complete(s0, g0); err != nil {
		t.Fatalf("complete 0: %v", err)
	}
	s2, g2, buf2, err := ring.Acquire(1024)
	if err != nil {
		t.Fatalf("re-acquire after recycle: %v", err)
	}
	if s2 != s0 {
		t.Fatalf("expected recycled slot %d, got %d", s0, s2)
	}
	if &buf2[0] != &buf0[0] {
		t.Fatalf("expected zero-alloc slot reuse")
	}
	if err := ring.Release(s2, g2); err != nil {
		t.Fatalf("release aborted slot: %v", err)
	}
	s3, g3, _, err := ring.Acquire(1024)
	if err != nil || s3 != s0 {
		t.Fatalf("re-acquire after release failed: slot=%d err=%v", s3, err)
	}
	if _, err := ring.Submit(s3, g3); err != nil {
		t.Fatalf("submit 3: %v", err)
	}
	_ = ring.Complete(s1, g1)
	_ = ring.Complete(s3, g3)

	pinned, issued, recycled := ring.Stats()
	if pinned != 2<<20 || issued != 3 || recycled != 3 {
		t.Fatalf("unexpected stats pinned=%d issued=%d recycled=%d", pinned, issued, recycled)
	}
}

func TestCUDAAsyncUploadFastBootDefaultsAndOptOuts(t *testing.T) {
	empty := func(string) string { return "" }
	if !CUDAFastBootEnabled(empty) || !CUDAPinnedRingEnabled(empty) || !CUDAWeightArenaEnabled(empty) {
		t.Fatal("expected CUDA fast-boot, pinned ring, and weight arena enabled by default")
	}
	if CUDAFastBootEnabled(func(k string) string {
		if k == "FAK_CUDA_FAST_BOOT" {
			return "0"
		}
		return ""
	}) {
		t.Fatal("expected FAK_CUDA_FAST_BOOT=0 to disable fast boot")
	}
	if CUDAPinnedRingEnabled(func(k string) string {
		if k == "FAK_CUDA_PINNED_RING" {
			return "false"
		}
		return ""
	}) {
		t.Fatal("expected FAK_CUDA_PINNED_RING=false to disable pinned ring")
	}
	if CUDAWeightArenaEnabled(func(k string) string {
		if k == "FAK_CUDA_WEIGHT_ARENA" {
			return "off"
		}
		return ""
	}) {
		t.Fatal("expected FAK_CUDA_WEIGHT_ARENA=off to disable weight arena")
	}

	prevPinned := IsCUDAPinnedRingEnabled()
	prevArena := IsCUDAWeightArenaEnabled()
	t.Cleanup(func() {
		SetCUDAPinnedRingEnabled(prevPinned)
		SetCUDAWeightArenaEnabled(prevArena)
	})
	SetCUDAPinnedRingEnabled(false)
	if IsCUDAPinnedRingEnabled() {
		t.Fatal("expected IsCUDAPinnedRingEnabled=false after toggle")
	}
	SetCUDAPinnedRingEnabled(true)
	if !IsCUDAPinnedRingEnabled() {
		t.Fatal("expected IsCUDAPinnedRingEnabled=true after restore")
	}
	SetCUDAWeightArenaEnabled(false)
	if IsCUDAWeightArenaEnabled() {
		t.Fatal("expected IsCUDAWeightArenaEnabled=false after toggle")
	}
	SetCUDAWeightArenaEnabled(true)
	if !IsCUDAWeightArenaEnabled() {
		t.Fatal("expected IsCUDAWeightArenaEnabled=true after restore")
	}
}

func TestPinnedRingFreeDrainsPendingDMA(t *testing.T) {
	wanted := map[string]bool{
		"cudaPinnedRingFence":                false,
		"*cudaPinnedRingFence.pollLocked":    false,
		"cudaPinnedRingPending":              false,
		"awaitPinnedRingUploadLocked":        false,
		"*cudaBackend.cudaFreeStorageLocked": false,
	}
	var extracted strings.Builder
	for _, path := range []string{"cuda_async_upload.go", "cuda_residency.go"} {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		fs := token.NewFileSet()
		file, err := parser.ParseFile(fs, path, src, 0)
		if err != nil {
			t.Fatal(err)
		}
		emit := func(key string, node ast.Node, prefix string) {
			seen, ok := wanted[key]
			if !ok {
				return
			}
			if seen {
				t.Fatalf("duplicate declaration %s", key)
			}
			wanted[key] = true
			extracted.WriteString(prefix)
			extracted.Write(src[fs.Position(node.Pos()).Offset:fs.Position(node.End()).Offset])
			extracted.WriteByte('\n')
		}
		for _, decl := range file.Decls {
			switch node := decl.(type) {
			case *ast.GenDecl:
				for _, spec := range node.Specs {
					switch s := spec.(type) {
					case *ast.TypeSpec:
						emit(s.Name.Name, s, "type ")
					case *ast.ValueSpec:
						if len(s.Names) == 1 {
							emit(s.Names[0].Name, s, node.Tok.String()+" ")
						}
					}
				}
			case *ast.FuncDecl:
				key := node.Name.Name
				if node.Recv != nil && len(node.Recv.List) == 1 {
					r := node.Recv.List[0].Type
					prefix := ""
					if ptr, ok := r.(*ast.StarExpr); ok {
						prefix = "*"
						r = ptr.X
					}
					if id, ok := r.(*ast.Ident); ok {
						key = prefix + id.Name + "." + key
					}
				}
				emit(key, node, "")
			}
		}
	}
	for key, seen := range wanted {
		if !seen {
			t.Fatalf("missing production declaration %s", key)
		}
	}

	body := strings.ReplaceAll(extracted.String(), "C.int", "int")
	body = strings.ReplaceAll(body, "C.uint64_t", "uint64")
	program := pinnedRingFreeDrainHarness + "\n" + body + "\n" + pinnedRingFreeDrainMain
	dir := t.TempDir()
	goFile := filepath.Join(dir, "main.go")
	binary := filepath.Join(dir, "ringfree")
	if runtime.GOOS == "windows" {
		binary += ".exe"
	}
	if err := os.WriteFile(goFile, []byte(program), 0600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer cancel()
	goTool := "go"
	if root := runtime.GOROOT(); root != "" {
		goTool = filepath.Join(root, "bin", "go")
	}
	if resolved, err := exec.LookPath(goTool); err == nil {
		goTool = resolved
	} else if resolved, err := exec.LookPath("go"); err == nil {
		goTool = resolved
	} else {
		t.Fatalf("locate go toolchain for pinned ring free witness: %v", err)
	}
	build := exec.CommandContext(ctx, goTool, "build", "-o", binary, goFile)
	build.Env = append(os.Environ(), "CGO_ENABLED=0", "GOTOOLCHAIN=local", "GOFLAGS=")
	build.WaitDelay = time.Second
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("compile pinned ring free witness: %v\n%s", err, out)
	}
	run := exec.CommandContext(ctx, binary)
	run.WaitDelay = time.Second
	if out, err := run.CombinedOutput(); err != nil {
		t.Fatalf("pinned ring free witness failed: %v\n%s", err, out)
	}
}

const pinnedRingFreeDrainHarness = `package main

import (
	"fmt"
	"os"
	"strconv"
	"unsafe"
)

type MemoryClass string

const MemoryOffload MemoryClass = "offload"

type CUDAOpError struct {
	Op    string
	Site  string
	Code  int
	Msg   string
	Class MemoryClass
}

func (e *CUDAOpError) Error() string { return e.Msg }

type ucKey struct {
	host uintptr
	dt   int
	lo   int
}

type Tensor struct {
	buf any
}

type cudaBuf struct {
	ptr                 unsafe.Pointer
	n                   int
	view                bool
	host                uintptr
	hostDt              int
	hostLo              int
	hostKeep            any
	scales              unsafe.Pointer
	mappedHost          unsafe.Pointer
	device              int
	budgetedWeightBytes int64
	managedWeight       bool
}

type cudaBackend struct {
	dlUsed   int64
	managedN int
}

var uploadCache = map[ucKey]Tensor{}
var events []string
var fenceStatus = 1

func cudaQ56KMMVQReleaseBlocked() bool        { return false }
func awaitAsyncUploadLocked(_ unsafe.Pointer) {}

type fakeC struct{}

func (fakeC) fcuda_free(p unsafe.Pointer) {
	events = append(events, fmt.Sprintf("free:%p", p))
}
func (fakeC) fcuda_free_on(_ int, p unsafe.Pointer) {
	events = append(events, fmt.Sprintf("free_on:%p", p))
}
func (fakeC) fcuda_mapped_host_free(p unsafe.Pointer) int {
	events = append(events, fmt.Sprintf("free_mapped:%p", p))
	return 0
}
func (fakeC) fcuda_pinned_ring_fence(slot int, gen uint64, block int) int {
	events = append(events, fmt.Sprintf("fence:%d:%d:%d", slot, gen, block))
	return fenceStatus
}

var C fakeC
`

const pinnedRingFreeDrainMain = `
func assert(cond bool, msg string) {
	if !cond {
		fmt.Fprintln(os.Stderr, "FAIL:", msg)
		os.Exit(1)
	}
}

func main() {
	c := &cudaBackend{}

	buf1 := make([]byte, 256)
	p1 := unsafe.Pointer(&buf1[0])
	buf2 := make([]byte, 256)
	p2 := unsafe.Pointer(&buf2[0])

	f1 := &cudaPinnedRingFence{slot: 2, gen: 11}
	f2 := &cudaPinnedRingFence{slot: 5, gen: 22}
	cudaPinnedRingPending[p1] = f1
	cudaPinnedRingPending[p2] = f2

	events = nil
	c.cudaFreeStorageLocked(Tensor{buf: &cudaBuf{ptr: p1, n: len(buf1)}})
	assert(len(events) == 2 && events[0] == "fence:2:11:1" && events[1] == fmt.Sprintf("free:%p", p1), fmt.Sprintf("direct free order mismatch: %v", events))
	assert(f1.landed && cudaPinnedRingPending[p1] == nil, "p1 pending entry not cleared")
	assert(!f2.landed && cudaPinnedRingPending[p2] == f2, "unrelated p2 entry must remain pending")

	slab := make([]byte, 4096)
	slabBase := unsafe.Pointer(&slab[0])
	slabInterior := unsafe.Add(slabBase, 1024)
	fSlab := &cudaPinnedRingFence{slot: 3, gen: 33}
	cudaPinnedRingPending[slabInterior] = fSlab

	events = nil
	c.cudaFreeStorageLocked(Tensor{buf: &cudaBuf{ptr: slabBase, n: len(slab)}})
	assert(len(events) == 2 && events[0] == "fence:3:33:1" && events[1] == fmt.Sprintf("free:%p", slabBase), fmt.Sprintf("slab interior free order mismatch: %v", events))
	assert(fSlab.landed && cudaPinnedRingPending[slabInterior] == nil, "slab interior pending entry not cleared")
	assert(cudaPinnedRingPending[p2] == f2, "unrelated p2 still pending")

	fenceStatus = 1071
	var recovered any
	events = nil
	func() {
		defer func() { recovered = recover() }()
		c.cudaFreeStorageLocked(Tensor{buf: &cudaBuf{ptr: p2, n: len(buf2)}})
	}()
	opErr, ok := recovered.(*CUDAOpError)
	assert(ok && opErr.Code == 71, fmt.Sprintf("expected CUDAOpError(71), got %T %v", recovered, recovered))
	assert(len(events) == 1 && events[0] == "fence:5:22:1", fmt.Sprintf("failed fence must abort before free: %v", events))
}
`
