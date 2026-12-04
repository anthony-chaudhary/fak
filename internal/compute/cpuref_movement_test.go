package compute

import (
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/computetrace"
)

// fak-test:runtime fast est=20ms
// fak-test:justify why=contract when=changed:internal/compute/cpuref.go,changed:internal/compute/converter.go
func TestCPURefCloneStorageTrace(t *testing.T) {
	var events []computetrace.Event
	computetrace.SetObserver(func(e computetrace.Event) { events = append(events, e) })
	t.Cleanup(func() { computetrace.SetObserver(nil) })
	be := &cpuBackend{}
	host := NewF32(be, []int{4}, []float32{1, 2, 4, 8})
	view := be.Upload(host, F32)
	if view.Buf() != host.Buf() || len(events) != 0 {
		t.Fatalf("CPU view claimed a storage copy or changed owner: %+v", events)
	}
	cloned, err := be.CloneTensor(host)
	if err != nil || cloned.Buf() == host.Buf() || !reflect.DeepEqual(be.Read(view), be.Read(cloned)) {
		t.Fatalf("native clone does not own equivalent contents: %v", err)
	}
	if len(events) != 1 {
		t.Fatalf("copy trace count = %d", len(events))
	}
	copySpan := events[0]
	if copySpan.Operation != "copy" || copySpan.Kernel != "host_tensor_clone" || copySpan.Device != "host" ||
		copySpan.Route != "synchronous-host" || copySpan.BytesRead != 16 || copySpan.BytesWritten != 16 ||
		copySpan.TimerDomain != "host_monotonic" || copySpan.DeviceDurationNS != 0 {
		t.Fatalf("host copy storage trace = %+v", copySpan)
	}
	be.Read(cloned)[0] = 42
	if be.Read(view)[0] != 1 {
		t.Fatal("physical clone aliases the original")
	}
	out, err := ConvertTensor(be, view, BF16)
	if err != nil || out.Dtype != BF16 || len(events) != 2 {
		t.Fatalf("host conversion trace count/dtype = %d/%s (%v)", len(events), out.Dtype, err)
	}
	conv := events[1]
	if conv.Operation != "convert" || conv.Device != "host" || conv.Route != "synchronous-host" ||
		conv.InputDType != "f32" || conv.OutputDType != "bf16" || conv.BytesRead != 16 || conv.BytesWritten != 8 ||
		conv.TimerDomain != "host_monotonic" || conv.DeviceDurationNS != 0 {
		t.Fatalf("host conversion storage trace = %+v", conv)
	}
}

type storageCensusTestDevice struct{ Backend }

func (storageCensusTestDevice) Caps() Caps { return Caps{DeviceMemory: true} }

type storageCensusTestBuffer struct{}

func (storageCensusTestBuffer) Ready() bool { return true }

// fak-test:runtime fast est=10ms
// fak-test:justify why=contract when=changed:internal/compute/h2d_census.go,changed:internal/model/hal.go
func TestH2DCensusSeparatesHostIdentityAndDeviceStaging(t *testing.T) {
	enabled := h2dCensusOn
	copies, bytes := H2DCensusSnapshot()
	h2dCensusMu.Lock()
	sites := h2dCensusSites
	h2dCensusSites = map[string]*h2dCensusSite{}
	h2dCensusMu.Unlock()
	h2dCensusOn = true
	h2dCensusCopies.Store(0)
	h2dCensusBytes.Store(0)
	t.Cleanup(func() {
		h2dCensusMu.Lock()
		h2dCensusSites = sites
		h2dCensusMu.Unlock()
		h2dCensusOn = enabled
		h2dCensusCopies.Store(copies)
		h2dCensusBytes.Store(bytes)
	})
	be := &cpuBackend{}
	src := NewF32(be, []int{4}, []float32{1, 2, 4, 8})
	view := be.Upload(src, F32)
	device := storageCensusTestDevice{be}
	deviceHost := view
	deviceHost.be = device
	dst := makeTensor(device, F32, RowMajor, []int{4}, nil, storageCensusTestBuffer{})
	for _, tc := range []struct {
		result Tensor
		class  MemoryClass
		size   int64
		site   string
	}{
		{view, MemoryActivation, 16, "host-identity"},
		{deviceHost, MemoryActivation, 16, "host-returned"},
		{Tensor{}, MemoryActivation, 16, "unobserved"},
		{dst, MemoryWeights, 16, "may-be-cached"},
		{dst, MemoryActivation, 0, "empty"},
		{dst, MemoryActivation, 16, "device-staging"},
	} {
		H2DCensusRecordDeviceStaging(tc.result, tc.class, tc.site, tc.size)
	}
	gotCopies, gotBytes, gotSites := H2DCensusTotals()
	if gotCopies != 1 || gotBytes != 16 || len(gotSites) != 1 || gotSites["device-staging"].Bytes != 16 {
		t.Fatalf("census: %d copies %d bytes %v", gotCopies, gotBytes, gotSites)
	}
}
