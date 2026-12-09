package model

import (
	"encoding/binary"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type immutableWeightRecordingBackend struct {
	compute.Backend
	mu            sync.Mutex
	weightUploads map[string]int
	weightBuffers map[compute.Buffer]string
	freeCalls     map[compute.Buffer]int
	dtypeUploads  map[compute.Dtype]int
}

func newImmutableWeightRecordingBackend() *immutableWeightRecordingBackend {
	return &immutableWeightRecordingBackend{
		Backend:       compute.Default(),
		weightUploads: make(map[string]int),
		weightBuffers: make(map[compute.Buffer]string),
		freeCalls:     make(map[compute.Buffer]int),
		dtypeUploads:  make(map[compute.Dtype]int),
	}
}

func (b *immutableWeightRecordingBackend) Upload(t compute.Tensor, as compute.Dtype) compute.Tensor {
	out := b.Backend.Upload(t, as)
	b.mu.Lock()
	b.dtypeUploads[as]++
	if as != compute.F32 {
		b.weightBuffers[out.Buf()] = "upload " + as.String()
	}
	b.mu.Unlock()
	return out
}

func (*immutableWeightRecordingBackend) Name() string                    { return "recording-device" }
func (*immutableWeightRecordingBackend) Tier() string                    { return "recording" }
func (*immutableWeightRecordingBackend) Class() compute.CorrectnessClass { return compute.Approx }
func (b *immutableWeightRecordingBackend) Caps() compute.Caps {
	caps := b.Backend.Caps()
	caps.DeviceMemory = true
	return caps
}

func (b *immutableWeightRecordingBackend) UploadClass(t compute.Tensor, as compute.Dtype, class compute.MemoryClass, site string) compute.Tensor {
	out := b.Backend.Upload(t, as)
	if class == compute.MemoryWeights {
		b.mu.Lock()
		b.weightUploads[site]++
		b.weightBuffers[out.Buf()] = site
		b.mu.Unlock()
	}
	return out
}

func (b *immutableWeightRecordingBackend) Free(t compute.Tensor) {
	b.mu.Lock()
	b.freeCalls[t.Buf()]++
	b.mu.Unlock()
	b.Backend.Free(t)
}

func (b *immutableWeightRecordingBackend) immutableUploadCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	total := 0
	for _, n := range b.weightUploads {
		total += n
	}
	return total
}

func (b *immutableWeightRecordingBackend) assertWeightFrees(t *testing.T, want int) {
	t.Helper()
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.weightBuffers) == 0 {
		t.Fatal("recording backend observed no immutable weight uploads")
	}
	for buf, site := range b.weightBuffers {
		if got := b.freeCalls[buf]; got != want {
			t.Errorf("immutable weight %q free calls=%d, want %d", site, got, want)
		}
	}
}

func immutableResidencyTestConfig() Config {
	return Config{
		HiddenSize:        16,
		NumLayers:         2,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           4,
		IntermediateSize:  32,
		VocabSize:         64,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
}

func TestDeviceImmutableWeightsSurviveSessionCloseAndServeSnapshotRestore(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	be := newImmutableWeightRecordingBackend()
	first, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{3, 7, 11, 19}
	first.Prefill(prompt)
	snapshot, err := first.PrefixSnapshot()
	if err != nil {
		t.Fatal(err)
	}
	defer snapshot.Close()

	continuation := []int{23, 29}
	want := make([][]float32, len(continuation))
	for i, token := range continuation {
		want[i] = first.Step(token)
	}
	uploads := be.immutableUploadCount()
	if uploads == 0 {
		t.Fatal("prefill staged no immutable weights")
	}
	first.Close()
	be.assertWeightFrees(t, 0)

	restored, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	if err := snapshot.Restore(restored); err != nil {
		restored.Close()
		t.Fatal(err)
	}
	for i, token := range continuation {
		assertSameF32(t, "restored continuation step "+itoa(i), want[i], restored.Step(token))
	}
	if got := be.immutableUploadCount(); got != uploads {
		t.Fatalf("restored session immutable uploads=%d, want original %d (no repeated staging)", got, uploads)
	}
	restored.Close()
	be.assertWeightFrees(t, 0)

	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
	be.assertWeightFrees(t, 1)
}

func TestDeviceImmutableWeightResidencyCoalescesConcurrentSessions(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	be := newImmutableWeightRecordingBackend()
	a, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	b, err := m.NewBackendSessionChecked(be)
	if err != nil {
		a.Close()
		t.Fatal(err)
	}

	const name = "model.norm.weight"
	start := make(chan struct{})
	resident := make(chan compute.Tensor, 2)
	for _, s := range []*Session{a, b} {
		go func(s *Session) {
			<-start
			resident <- s.weightHAL(name)
		}(s)
	}
	close(start)
	ta, tb := <-resident, <-resident
	if ta.Buf() != tb.Buf() {
		t.Fatal("concurrent sessions received different immutable weight handles")
	}
	if got := be.immutableUploadCount(); got != 1 {
		t.Fatalf("concurrent immutable uploads=%d, want 1", got)
	}
	a.Close()
	be.assertWeightFrees(t, 0)
	_ = b.Backend.Read(tb)
	b.Close()
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
	be.assertWeightFrees(t, 1)
}

func TestDeviceImmutableWeightResidencyIsBackendIdentityScoped(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	aBackend := newImmutableWeightRecordingBackend()
	bBackend := newImmutableWeightRecordingBackend()
	a, err := m.NewBackendSessionChecked(aBackend)
	if err != nil {
		t.Fatal(err)
	}
	b, err := m.NewBackendSessionChecked(bBackend)
	if err != nil {
		a.Close()
		t.Fatal(err)
	}

	const name = "model.norm.weight"
	if a.weightHAL(name).Buf() == b.weightHAL(name).Buf() {
		t.Fatal("same-named backend instances shared a device weight handle")
	}
	if aBackend.Name() != bBackend.Name() || aBackend.immutableUploadCount() != 1 || bBackend.immutableUploadCount() != 1 {
		t.Fatalf("backend-scoped uploads=%d/%d names=%q/%q", aBackend.immutableUploadCount(), bBackend.immutableUploadCount(), aBackend.Name(), bBackend.Name())
	}
	a.Close()
	b.Close()
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
	aBackend.assertWeightFrees(t, 1)
	bBackend.assertWeightFrees(t, 1)
}

func TestDeviceImmutableQ4KWeightUsesFormatScopedModelResidency(t *testing.T) {
	const out, in = 8, 256
	qt := quantizeQ4KFromRaw(buildRawQ4K(t, out, in, 9420), out, in)
	m := &Model{q4kw: map[string]*q4kTensor{"dense.weight": qt}}
	be := newImmutableWeightRecordingBackend()
	newSession := func() *Session {
		return &Session{
			M: m, Backend: be,
			halW: make(map[string]compute.Tensor), borrowedHALW: make(map[string]struct{}),
		}
	}
	first := newSession()
	firstWeight := first.weightHALQ4K("dense.weight", qt)
	first.Close()
	be.assertWeightFrees(t, 0)

	second := newSession()
	secondWeight := second.weightHALQ4K("dense.weight", qt)
	if firstWeight.Buf() != secondWeight.Buf() {
		t.Fatal("sequential Q4_K sessions received different immutable handles")
	}
	be.mu.Lock()
	uploads := be.dtypeUploads[compute.Q4_K]
	be.mu.Unlock()
	if uploads != 1 {
		t.Fatalf("Q4_K immutable uploads=%d, want 1", uploads)
	}
	second.Close()
	be.assertWeightFrees(t, 0)
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
	be.assertWeightFrees(t, 1)
}

func TestDeviceImmutableWeightDeferredModelCloseFreesOnce(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	be := newImmutableWeightRecordingBackend()
	s, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	_ = s.weightHAL("model.norm.weight")
	if err := m.CloseWeights(); err == nil {
		t.Fatal("CloseWeights admitted while a backend session still borrowed model residency")
	}
	be.assertWeightFrees(t, 0)
	s.Close()
	be.assertWeightFrees(t, 1)
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
	be.assertWeightFrees(t, 1)
}

func TestSessionCloseUsesBorrowedKeyOwnershipNotTensorIdentity(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	be := newImmutableWeightRecordingBackend()
	weight := compute.NewF32(compute.Default(), []int{1}, []float32{1})
	s := &Session{
		M: m, Backend: be,
		halW:         map[string]compute.Tensor{"borrowed": weight, "private": weight},
		borrowedHALW: map[string]struct{}{"borrowed": {}},
	}
	s.Close()
	be.mu.Lock()
	frees := be.freeCalls[weight.Buf()]
	be.mu.Unlock()
	if frees != 1 {
		t.Fatalf("same tensor under borrowed and private keys freed %d times, want private key exactly once", frees)
	}
}

func TestQwenHybridDerivedWeightsShareModelResidency(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	be := newRecordingQwen35Backend(m)
	be.deviceMemory = true
	countWeightUploads := func() int {
		total := 0
		for i, class := range be.classes {
			if class == compute.MemoryWeights && strings.HasPrefix(be.sites[i], "hal-weight ") {
				total++
			}
		}
		return total
	}
	assertWeightFrees := func(want int) {
		t.Helper()
		seen := 0
		for buf, site := range be.tensorSites {
			if !strings.HasPrefix(site, "hal-weight ") {
				continue
			}
			seen++
			if got := be.freeCalls[buf]; got != want {
				t.Errorf("Qwen immutable weight %q free calls=%d, want %d", site, got, want)
			}
		}
		if seen == 0 {
			t.Fatal("Qwen backend observed no immutable weight uploads")
		}
	}

	first, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	first.Prefill([]int{3, 7, 11})
	uploads := countWeightUploads()
	first.Close()
	assertWeightFrees(0)

	second, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	second.Prefill([]int{3, 7, 11})
	if got := countWeightUploads(); got != uploads {
		second.Close()
		t.Fatalf("second Qwen session immutable uploads=%d, want %d", got, uploads)
	}
	second.Close()
	assertWeightFrees(0)
	be.reference.Close()
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
	assertWeightFrees(1)
}

func TestCPUReferenceKeepsSessionLocalWeightMemoizer(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	s, err := m.NewBackendSessionChecked(compute.Default())
	if err != nil {
		t.Fatal(err)
	}
	const name = "model.norm.weight"
	_ = s.weightHAL(name)
	if _, ok := s.halW[name]; !ok {
		t.Fatal("cpu-ref immutable weight did not use the established session-local memoizer")
	}
	s.Close()
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
}

func TestImmutableWeightUploadSitesRemainWeightClassed(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	be := newImmutableWeightRecordingBackend()
	s, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	_ = s.weightHAL("model.norm.weight")
	be.mu.Lock()
	for site := range be.weightUploads {
		if !strings.HasPrefix(site, "hal-weight ") {
			t.Errorf("immutable upload site=%q, want hal-weight classification", site)
		}
	}
	be.mu.Unlock()
	s.Close()
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestImmutableDeviceWeightVisitorOnlyObservesExistingOwnedHandles(t *testing.T) {
	m := &Model{}
	be := newImmutableWeightRecordingBackend()
	calls := 0
	visit := func(compute.Tensor) bool { calls++; return true }
	if !m.VisitImmutableDeviceWeights(be, visit) || calls != 0 || m.weightCloser != nil {
		t.Fatal("empty observation created owner state or visited a tensor")
	}
	resident := m.immutableDeviceWeights(be)
	resident.getOrStage("one", func() compute.Tensor { return compute.Tensor{} })
	resident.getOrStage("two", func() compute.Tensor { return compute.Tensor{} })
	if !m.VisitImmutableDeviceWeights(be, visit) || calls != 2 || len(resident.weights) != 2 {
		t.Fatal("visitor lost or changed existing handles")
	}
	other := newImmutableWeightRecordingBackend()
	if !m.VisitImmutableDeviceWeights(other, visit) || calls != 2 || len(m.weightCloser.halWeights.backends) != 1 {
		t.Fatal("observation created or confused a backend owner")
	}
	if m.VisitImmutableDeviceWeights(be, func(compute.Tensor) bool { return false }) {
		t.Fatal("partial observation reported complete")
	}
	if be.immutableUploadCount() != 0 || len(be.freeCalls) != 0 {
		t.Fatal("metadata observation uploaded or freed storage")
	}
	m.weightCloser.closing = true
	if m.VisitImmutableDeviceWeights(be, visit) || calls != 2 {
		t.Fatal("closing owner allowed observation")
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestImmutableDeviceWeightVisitorReleasesLocksAfterRejectedObservation(t *testing.T) {
	m := &Model{}
	be := newImmutableWeightRecordingBackend()
	r := m.immutableDeviceWeights(be)
	r.getOrStage("one", func() compute.Tensor { return compute.Tensor{} })
	if m.VisitImmutableDeviceWeights(be, func(compute.Tensor) bool { return false }) {
		t.Fatal("expected unavailable")
	}
	if !m.VisitImmutableDeviceWeights(be, func(compute.Tensor) bool { return true }) {
		t.Fatal("owner locks retained after rejection")
	}
	if !m.VisitImmutableDeviceWeights(be, func(compute.Tensor) bool {
		if m.weightCloser.mu.TryLock() {
			m.weightCloser.mu.Unlock()
			t.Error("closer lock absent")
		}
		if m.weightCloser.halWeights.mu.TryLock() {
			m.weightCloser.halWeights.mu.Unlock()
			t.Error("registry lock absent")
		}
		if r.mu.TryLock() {
			r.mu.Unlock()
			t.Error("weight owner lock absent")
		}
		return true
	}) {
		t.Fatal("owned observation failed")
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestDeviceWeightResidencyTracksCumulativeResidentBytes(t *testing.T) {
	m := NewSynthetic(immutableResidencyTestConfig())
	be := newImmutableWeightRecordingBackend()
	other := newImmutableWeightRecordingBackend()

	if got := m.ResidentDeviceWeightBytes(be); got != 0 || m.weightCloser != nil {
		t.Fatalf("empty ResidentDeviceWeightBytes=%d closer=%v, want 0 and nil", got, m.weightCloser)
	}

	s1, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatal(err)
	}
	wNorm := s1.weightHAL("model.norm.weight")
	wantNorm := tensorBytesOf(wNorm)
	if wantNorm <= 0 {
		t.Fatalf("expected positive weight bytes, got %d", wantNorm)
	}
	resident := m.immutableDeviceWeights(be)
	if got := resident.ResidentBytes(); got != wantNorm {
		t.Fatalf("ResidentBytes after first weight = %d, want %d", got, wantNorm)
	}
	if got := m.ResidentDeviceWeightBytes(be); got != wantNorm {
		t.Fatalf("ResidentDeviceWeightBytes after first weight = %d, want %d", got, wantNorm)
	}
	if got := m.ResidentDeviceWeightBytes(other); got != 0 {
		t.Fatalf("unrelated backend ResidentDeviceWeightBytes = %d, want 0", got)
	}

	s2, err := m.NewBackendSessionChecked(be)
	if err != nil {
		s1.Close()
		t.Fatal(err)
	}
	_ = s2.weightHAL("model.norm.weight")
	if got := resident.ResidentBytes(); got != wantNorm {
		t.Fatalf("ResidentBytes after duplicate/borrowed weight = %d, want %d", got, wantNorm)
	}

	wEmbed := s2.weightHAL("model.embed_tokens.weight")
	wantTotal := wantNorm + tensorBytesOf(wEmbed)
	if got := resident.ResidentBytes(); got != wantTotal {
		t.Fatalf("ResidentBytes after second weight = %d, want %d", got, wantTotal)
	}
	if got := m.ResidentDeviceWeightBytes(be); got != wantTotal {
		t.Fatalf("ResidentDeviceWeightBytes after second weight = %d, want %d", got, wantTotal)
	}

	s1.Close()
	s2.Close()
	if err := m.CloseWeights(); err != nil {
		t.Fatal(err)
	}
	if got := resident.ResidentBytes(); got != 0 {
		t.Fatalf("ResidentBytes after CloseWeights = %d, want 0", got)
	}
	if got := m.ResidentDeviceWeightBytes(be); got != 0 {
		t.Fatalf("ResidentDeviceWeightBytes after CloseWeights = %d, want 0", got)
	}
}

type uploadCapArenaMockSlab struct {
	*computeArenaMockSlab
	owner compute.Backend
}

func (s *uploadCapArenaMockSlab) SliceTensor(offset int64, byteLen int, shape []int, dt compute.Dtype, lo compute.Layout, q *compute.QuantSpec) compute.Tensor {
	if offset%DefaultWeightArenaAlign != 0 {
		panic("unaligned slab slice")
	}
	raw := append([]byte(nil), s.mem[offset:offset+int64(byteLen)]...)
	if dt == compute.Q4_K {
		return compute.NewQ4K(s.owner, shape, raw)
	}
	return s.computeArenaMockSlab.SliceTensor(offset, byteLen, shape, dt, lo, q)
}

type uploadCapArenaMockBackend struct {
	*computeArenaMockBackend
	uploadCalls int
}

func (b *uploadCapArenaMockBackend) Caps() compute.Caps {
	c := b.computeArenaMockBackend.Caps()
	c.UploadDtype = true
	return c
}

func (b *uploadCapArenaMockBackend) SupportsDeviceWeightDtype(dt compute.Dtype) bool {
	return dt == compute.F32 || dt == compute.Q4_K || dt == compute.Q6_K
}

func (b *uploadCapArenaMockBackend) Upload(t compute.Tensor, as compute.Dtype) compute.Tensor {
	b.uploadCalls++
	return b.Backend.Upload(t, as)
}

func (b *uploadCapArenaMockBackend) AllocComputeWeightSlab(bytes int64, site string) (compute.WeightSlab, error) {
	rawSlab, err := b.computeArenaMockBackend.AllocComputeWeightSlab(bytes, site)
	if err != nil {
		return nil, err
	}
	return &uploadCapArenaMockSlab{computeArenaMockSlab: rawSlab.(*computeArenaMockSlab), owner: b}, nil
}

func TestStageBulkWeightsExecutesStageCallbackWithoutUninitializedSlab(t *testing.T) {
	prevArena := compute.IsCUDAWeightArenaEnabled()
	prevRing := compute.IsCUDAPinnedRingEnabled()
	t.Cleanup(func() {
		compute.SetCUDAWeightArenaEnabled(prevArena)
		compute.SetCUDAPinnedRingEnabled(prevRing)
	})
	compute.SetCUDAWeightArenaEnabled(true)
	compute.SetCUDAPinnedRingEnabled(true)

	ringCfg := compute.CUDAPinnedRingConfig{Slots: 2, SlotCapBytes: 4096, Streams: 2, MaxTotal: 8 << 20}

	t.Run("stage_only_specs_never_leave_uninitialized_slab", func(t *testing.T) {
		m := &Model{}
		be := newComputeArenaMockBackend(ringCfg)
		stageCalls := 0
		want0 := []float32{1.25, -2.5, 3.75, 4.5}
		want1 := []float32{9.0, 8.0, 7.0, 6.0}
		specs := []BulkWeightSpec{
			{
				Key:     "gguf.layer0.w",
				ByteLen: int64(len(want0) * 4),
				Shape:   []int{len(want0)},
				Dtype:   compute.F32,
				Layout:  compute.RowMajor,
				Stage: func() compute.Tensor {
					stageCalls++
					return compute.NewF32(be, []int{len(want0)}, append([]float32(nil), want0...))
				},
			},
			{
				Key:     "gguf.layer1.w",
				ByteLen: int64(len(want1) * 4),
				Shape:   []int{len(want1)},
				Dtype:   compute.F32,
				Layout:  compute.RowMajor,
				Stage: func() compute.Tensor {
					stageCalls++
					return compute.NewF32(be, []int{len(want1)}, append([]float32(nil), want1...))
				},
			},
		}
		got, err := m.StageBulkWeights(be, specs)
		if err != nil {
			t.Fatalf("StageBulkWeights: %v", err)
		}
		if be.allocCalls != 0 {
			t.Fatalf("allocCalls = %d, want 0 for stage-callback-only specs", be.allocCalls)
		}
		if stageCalls != 2 {
			t.Fatalf("stageCalls = %d, want 2", stageCalls)
		}
		assertSameF32(t, "stage_only[0]", want0, be.Read(got[0]))
		assertSameF32(t, "stage_only[1]", want1, be.Read(got[1]))
		if err := m.CloseWeights(); err != nil {
			t.Fatalf("CloseWeights: %v", err)
		}
		if got := m.ResidentDeviceWeightBytes(be); got != 0 {
			t.Fatalf("ResidentDeviceWeightBytes after close = %d, want 0", got)
		}
	})

	t.Run("mixed_hostdata_and_stage_only_specs", func(t *testing.T) {
		m := &Model{}
		be := newComputeArenaMockBackend(ringCfg)
		hostVals := []float32{0.5, 1.5, 2.5, 3.5}
		hostBytes := make([]byte, len(hostVals)*4)
		for i, v := range hostVals {
			binary.LittleEndian.PutUint32(hostBytes[i*4:(i+1)*4], math.Float32bits(v))
		}
		stageVals := []float32{-4.0, -3.0, -2.0, -1.0}
		stageCalls := 0
		specs := []BulkWeightSpec{
			{
				Key:      "host.weight",
				ByteLen:  int64(len(hostBytes)),
				Shape:    []int{len(hostVals)},
				Dtype:    compute.F32,
				Layout:   compute.RowMajor,
				HostData: hostBytes,
			},
			{
				Key:     "stage.weight",
				ByteLen: int64(len(stageVals) * 4),
				Shape:   []int{len(stageVals)},
				Dtype:   compute.F32,
				Layout:  compute.RowMajor,
				Stage: func() compute.Tensor {
					stageCalls++
					return compute.NewF32(be, []int{len(stageVals)}, append([]float32(nil), stageVals...))
				},
			},
		}
		got, err := m.StageBulkWeights(be, specs)
		if err != nil {
			t.Fatalf("StageBulkWeights mixed: %v", err)
		}
		if be.allocCalls != 1 {
			t.Fatalf("allocCalls = %d, want 1", be.allocCalls)
		}
		if stageCalls != 1 {
			t.Fatalf("stageCalls = %d, want 1", stageCalls)
		}
		assertSameF32(t, "mixed[0]", hostVals, be.Read(got[0]))
		assertSameF32(t, "mixed[1]", stageVals, be.Read(got[1]))
		if err := m.CloseWeights(); err != nil {
			t.Fatalf("CloseWeights: %v", err)
		}
		if be.freeCalls != 1 {
			t.Fatalf("freeCalls = %d, want 1", be.freeCalls)
		}
	})
}

func TestStageBulkWeightsModelStagesQ4KAndHonorsRingArenaOptOuts(t *testing.T) {
	t.Setenv(StageQuantWeightsEnv, "1")
	prevArena := compute.IsCUDAWeightArenaEnabled()
	prevRing := compute.IsCUDAPinnedRingEnabled()
	t.Cleanup(func() {
		compute.SetCUDAWeightArenaEnabled(prevArena)
		compute.SetCUDAPinnedRingEnabled(prevRing)
	})

	const out, in = 4, 256
	rawQ4K := buildRawQ4K(t, out, in, 777)
	makeModel := func() *Model {
		f32Raw := make([]byte, 16)
		binary.LittleEndian.PutUint32(f32Raw[0:4], math.Float32bits(1.0))
		return &Model{
			raw: f32Raw,
			manifest: map[string]tensorMeta{
				"model.norm.weight": {Dtype: "f32", Shape: []int{4}, Offset: 0, Nbytes: 16},
			},
			q4kw: map[string]*q4kTensor{
				"model.layers.0.self_attn.q_proj.weight": quantizeQ4KFromRaw(rawQ4K, out, in),
			},
		}
	}
	wantBytes := int64(16 + len(rawQ4K))
	ringCfg := compute.CUDAPinnedRingConfig{Slots: 2, SlotCapBytes: 4096, Streams: 2, MaxTotal: 8 << 20}

	compute.SetCUDAWeightArenaEnabled(true)
	compute.SetCUDAPinnedRingEnabled(true)
	mArena := makeModel()
	beArena := &uploadCapArenaMockBackend{computeArenaMockBackend: newComputeArenaMockBackend(ringCfg)}
	prof := NewStartupProfile()
	staged, err := mArena.StageModelWeights(beArena, prof)
	if err != nil {
		t.Fatalf("StageModelWeights arena+ring: %v", err)
	}
	if len(staged) != 2 {
		t.Fatalf("staged = %d, want 2", len(staged))
	}
	if beArena.allocCalls != 1 {
		t.Fatalf("allocCalls = %d, want 1", beArena.allocCalls)
	}
	_, issued, recycled := beArena.ring.Stats()
	if issued == 0 || issued != recycled {
		t.Fatalf("ring stats issued=%d recycled=%d, want >0 and equal", issued, recycled)
	}
	if got := mArena.ResidentDeviceWeightBytes(beArena); got != wantBytes {
		t.Fatalf("ResidentDeviceWeightBytes = %d, want %d", got, wantBytes)
	}
	_ = mArena.CloseWeights()

	compute.SetCUDAWeightArenaEnabled(true)
	compute.SetCUDAPinnedRingEnabled(false)
	mNoRing := makeModel()
	beNoRing := &uploadCapArenaMockBackend{computeArenaMockBackend: newComputeArenaMockBackend(ringCfg)}
	if _, err := mNoRing.StageModelWeights(beNoRing, nil); err != nil {
		t.Fatalf("StageModelWeights arena-no-ring: %v", err)
	}
	if beNoRing.allocCalls != 1 {
		t.Fatalf("allocCalls = %d, want 1", beNoRing.allocCalls)
	}
	if _, issuedOff, _ := beNoRing.ring.Stats(); issuedOff != 0 {
		t.Fatalf("ring issued = %d, want 0 when pinned ring disabled", issuedOff)
	}
	_ = mNoRing.CloseWeights()

	compute.SetCUDAWeightArenaEnabled(false)
	compute.SetCUDAPinnedRingEnabled(false)
	mNoArena := makeModel()
	beNoArena := &uploadCapArenaMockBackend{computeArenaMockBackend: newComputeArenaMockBackend(ringCfg)}
	if _, err := mNoArena.StageModelWeights(beNoArena, nil); err != nil {
		t.Fatalf("StageModelWeights per-tensor: %v", err)
	}
	if beNoArena.allocCalls != 0 {
		t.Fatalf("allocCalls = %d, want 0 when weight arena disabled", beNoArena.allocCalls)
	}
	if beNoArena.uploadCalls == 0 {
		t.Fatal("expected per-tensor Upload calls when weight arena disabled")
	}
	_ = mNoArena.CloseWeights()
}

func TestStageModelWeightsStagesOnlyF32UnlessQuantOptIn(t *testing.T) {
	prevArena := compute.IsCUDAWeightArenaEnabled()
	prevRing := compute.IsCUDAPinnedRingEnabled()
	t.Cleanup(func() {
		compute.SetCUDAWeightArenaEnabled(prevArena)
		compute.SetCUDAPinnedRingEnabled(prevRing)
	})
	compute.SetCUDAWeightArenaEnabled(true)
	compute.SetCUDAPinnedRingEnabled(true)

	const out, in = 4, 256
	rawQ4K := buildRawQ4K(t, out, in, 778)
	makeModel := func() *Model {
		f32Raw := make([]byte, 16)
		binary.LittleEndian.PutUint32(f32Raw[0:4], math.Float32bits(1.0))
		return &Model{
			raw: f32Raw,
			manifest: map[string]tensorMeta{
				"model.norm.weight": {Dtype: "f32", Shape: []int{4}, Offset: 0, Nbytes: 16},
			},
			q4kw: map[string]*q4kTensor{
				"model.layers.0.self_attn.q_proj.weight":           quantizeQ4KFromRaw(rawQ4K, out, in),
				"model.layers.0.mlp.experts.0.up_proj.weight":      quantizeQ4KFromRaw(rawQ4K, out, in),
				"model.layers.0.mlp.shared_experts.up_proj.weight": quantizeQ4KFromRaw(rawQ4K, out, in),
				"blk.0.ffn_up_exps.weight":                         quantizeQ4KFromRaw(rawQ4K, out, in),
			},
		}
	}
	ringCfg := compute.CUDAPinnedRingConfig{Slots: 2, SlotCapBytes: 4096, Streams: 2, MaxTotal: 8 << 20}

	t.Run("default_off_stages_only_f32", func(t *testing.T) {
		t.Setenv(StageQuantWeightsEnv, "")
		m := makeModel()
		be := &uploadCapArenaMockBackend{computeArenaMockBackend: newComputeArenaMockBackend(ringCfg)}
		staged, err := m.StageModelWeights(be, nil)
		if err != nil {
			t.Fatalf("StageModelWeights: %v", err)
		}
		if len(staged) != 1 {
			t.Fatalf("staged = %d, want 1 f32 tensor without %s", len(staged), StageQuantWeightsEnv)
		}
		if got := m.ResidentDeviceWeightBytes(be); got != 16 {
			t.Fatalf("ResidentDeviceWeightBytes = %d, want 16", got)
		}
		_ = m.CloseWeights()
	})

	t.Run("opt_in_skips_expert_weights", func(t *testing.T) {
		t.Setenv(StageQuantWeightsEnv, "1")
		m := makeModel()
		be := &uploadCapArenaMockBackend{computeArenaMockBackend: newComputeArenaMockBackend(ringCfg)}
		staged, err := m.StageModelWeights(be, nil)
		if err != nil {
			t.Fatalf("StageModelWeights: %v", err)
		}
		if len(staged) != 2 {
			t.Fatalf("staged = %d, want f32 norm + dense q_proj only", len(staged))
		}
		if got, want := m.ResidentDeviceWeightBytes(be), int64(16+len(rawQ4K)); got != want {
			t.Fatalf("ResidentDeviceWeightBytes = %d, want %d", got, want)
		}
		_ = m.CloseWeights()
	})
}

type noTransferBulkSlab struct {
	owner *noTransferBulkBackend
	bytes int64
}

func (s *noTransferBulkSlab) Bytes() int64 { return s.bytes }

func (s *noTransferBulkSlab) SliceTensor(offset int64, spec BulkWeightSpec) compute.Tensor {
	return compute.NewF32(s.owner, spec.Shape, make([]float32, spec.ByteLen/4))
}

func (s *noTransferBulkSlab) Free() { s.owner.freeCalls++ }

type noTransferBulkBackend struct {
	compute.Backend
	allocCalls int
	allocBytes int64
	freeCalls  int
}

func (b *noTransferBulkBackend) Name() string { return "cuda" }

func (b *noTransferBulkBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	return c
}

func (b *noTransferBulkBackend) AllocWeightSlab(bytes int64, site string) (BulkWeightSlab, error) {
	b.allocCalls++
	b.allocBytes += bytes
	return &noTransferBulkSlab{owner: b, bytes: bytes}, nil
}

func TestStageBulkWeightsNoTransferSlabDefersStageableHostSpecs(t *testing.T) {
	prevArena := compute.IsCUDAWeightArenaEnabled()
	t.Cleanup(func() { compute.SetCUDAWeightArenaEnabled(prevArena) })
	compute.SetCUDAWeightArenaEnabled(true)

	hostBytes := make([]byte, 16)
	stageVals := []float32{7, 6, 5, 4}
	makeSpecs := func(be compute.Backend, stageCalls *int, withSliced bool) []BulkWeightSpec {
		specs := []BulkWeightSpec{{
			Key:      "deferred.weight",
			ByteLen:  16,
			Shape:    []int{4},
			Dtype:    compute.F32,
			Layout:   compute.RowMajor,
			HostData: hostBytes,
			Stage: func() compute.Tensor {
				*stageCalls++
				return compute.NewF32(be, []int{4}, append([]float32(nil), stageVals...))
			},
		}}
		if withSliced {
			specs = append(specs, BulkWeightSpec{
				Key:     "sliced.weight",
				ByteLen: 16,
				Shape:   []int{4},
				Dtype:   compute.F32,
				Layout:  compute.RowMajor,
			})
		}
		return specs
	}

	t.Run("all_deferred_releases_slab", func(t *testing.T) {
		be := &noTransferBulkBackend{Backend: compute.Default()}
		m := &Model{}
		stageCalls := 0
		got, err := m.StageBulkWeights(be, makeSpecs(be, &stageCalls, false))
		if err != nil {
			t.Fatalf("StageBulkWeights: %v", err)
		}
		if stageCalls != 1 || be.allocCalls != 1 || be.freeCalls != 1 {
			t.Fatalf("stageCalls=%d allocCalls=%d freeCalls=%d, want 1/1/1", stageCalls, be.allocCalls, be.freeCalls)
		}
		assertSameF32(t, "deferred", stageVals, be.Read(got[0]))
		_ = m.CloseWeights()
	})

	t.Run("mixed_keeps_slab_sized_for_deferred_entry", func(t *testing.T) {
		be := &noTransferBulkBackend{Backend: compute.Default()}
		m := &Model{}
		stageCalls := 0
		got, err := m.StageBulkWeights(be, makeSpecs(be, &stageCalls, true))
		if err != nil {
			t.Fatalf("StageBulkWeights: %v", err)
		}
		if stageCalls != 1 || be.allocCalls != 1 || be.freeCalls != 0 {
			t.Fatalf("stageCalls=%d allocCalls=%d freeCalls=%d, want 1/1/0", stageCalls, be.allocCalls, be.freeCalls)
		}
		if be.allocBytes < 2*DefaultWeightArenaAlign {
			t.Fatalf("allocBytes = %d, want the slab planned for both entries", be.allocBytes)
		}
		assertSameF32(t, "deferred", stageVals, be.Read(got[0]))
		if got := m.ResidentDeviceWeightBytes(be); got != 32 {
			t.Fatalf("ResidentDeviceWeightBytes = %d, want 32 (sliced + staged)", got)
		}
		if err := m.CloseWeights(); err != nil {
			t.Fatalf("CloseWeights: %v", err)
		}
		if be.freeCalls != 1 {
			t.Fatalf("freeCalls after close = %d, want 1", be.freeCalls)
		}
	})
}
