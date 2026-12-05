package gateway

import (
	"io"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/computetrace"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/metrics"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/stepobs"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// fak-test:runtime fast est=2s — server construction + one in-process /metrics scrape;

func newStepobsTestServer(t *testing.T) *httptest.Server {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	srv, err := New(Config{
		EngineID:      "test",
		Model:         "api-default",
		BaseURL:       "http://127.0.0.1:1/v1",
		Provider:      "openai",
		InKernelModel: &model.Model{},
		Tokenizer:     &tokenizer.Tokenizer{},
		LocalModelID:  "qwen2.5-coder:3b",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	if !srv.nativeEngineServing() {
		t.Fatalf("plannerKind = %q; this test needs a native engine to exercise the fak_engine_* render gate", plannerKind(srv.planner))
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts
}

func scrapeMetrics(t *testing.T, ts *httptest.Server) string {
	t.Helper()
	resp, err := ts.Client().Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("GET /metrics = %d, want 200", resp.StatusCode)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return string(body)
}

func hasLine(body, line string) bool {
	for _, got := range strings.Split(body, "\n") {
		if got == line {
			return true
		}
	}
	return false
}

func TestServerConstructionAttachesTheStepObservers(t *testing.T) {
	computetrace.SetObserver(nil)
	enginestep.SetPhaseObserver(nil)
	enginestep.SetStepObserver(nil)
	metrics.SetSpanObserver(nil)

	newStepobsTestServer(t)

	if !computetrace.Observed() {
		t.Fatal("gateway.New left the compute-trace seam unobserved: the kernel family would render ABSENT forever")
	}
	if !stepobs.Default.Attached() {
		t.Fatal("gateway.New did not attach the stepobs recorder")
	}
	observation := stepobs.CaptureHostInputObservation()
	if observation == nil || !observation.Unchanged() || !computetrace.Emitting() || computetrace.Enabled() {
		t.Fatal("normal serving metrics blocked the host-input observation scope")
	}

	before := stepobs.Default.Snapshot().KernelEvents
	computetrace.Record(computetrace.Event{
		Operation:   "matmul",
		Kernel:      "f32_matmul",
		Backend:     "cpu",
		TimerDomain: "host_monotonic",
		DurationNS:  int64(1500 * time.Microsecond),
	})
	if got := stepobs.Default.Snapshot().KernelEvents; got != before+1 {
		t.Fatalf("kernel events after one compute-trace record = %d, want %d", got, before+1)
	}

	seatBefore := stepobs.Default.Snapshot().PlannerEvents[string(stepobs.StepKindSeat)]
	enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Second)
	if got := stepobs.Default.Snapshot().PlannerEvents[string(stepobs.StepKindSeat)]; got != seatBefore+1 {
		t.Fatalf("seat legs after one device_wait on the process recorder = %d, want %d; gateway.New left the sub-planner seam unwired", got, seatBefore+1)
	}
	if !observation.Unchanged() {
		t.Fatal("recording metrics changed the installed sink identity")
	}
	computetrace.SetObserver(stepobs.Default.ObserveKernel)
	if observation.Unchanged() || stepobs.CaptureHostInputObservation() != nil {
		t.Fatal("replacement callback inherited trusted metrics identity")
	}
	newStepobsTestServer(t)
	fresh := stepobs.CaptureHostInputObservation()
	if fresh == nil || !fresh.Unchanged() || observation.Unchanged() {
		t.Fatal("server reconstruction did not repair the sink with a fresh identity")
	}
	_, disable := computetrace.Enable(4, "input-scope", "serving")
	if fresh.Unchanged() || stepobs.CaptureHostInputObservation() != nil {
		disable()
		t.Fatal("artifact recorder admitted a host-input observation scope")
	}
	disable()
	if fresh.Unchanged() || stepobs.CaptureHostInputObservation() == nil {
		t.Fatal("recorder removal revived an old scope or prevented fresh capture")
	}
	t.Cleanup(attachStepObservation)
}

func TestComputeTraceObserverDoesNotChangeTraceSemantics(t *testing.T) {
	computetrace.SetObserver(nil)
	if computetrace.Observed() {
		t.Fatal("SetObserver(nil) left the seam observed")
	}
	computetrace.SetObserver(func(computetrace.Event) {})
	if computetrace.Enabled() {
		t.Fatal("attaching an observer flipped computetrace.Enabled(); the device backends would start measuring per GEMM")
	}
	rec, disable := computetrace.Enable(4, "run", "req")
	defer disable()
	if !computetrace.Enabled() {
		t.Fatal("the explicit recorder stopped enabling tracing")
	}
	if !rec.Enabled() {
		t.Fatal("the explicit recorder stopped being enabled")
	}
	t.Cleanup(attachStepObservation)
}

func TestNativeServeRendersKernelAndPlannerStepFamilies(t *testing.T) {
	body := scrapeMetrics(t, newStepobsTestServer(t))
	for _, name := range stepobs.MetricFamilies {
		if !strings.Contains(body, "# TYPE "+name+" ") {
			t.Fatalf("family %q is missing from /metrics on a native serve", name)
		}
	}
	for _, name := range enginestep.MetricFamilies {
		if !strings.Contains(body, "# TYPE "+name+" ") {
			t.Fatalf("neighbour family %q disappeared from /metrics", name)
		}
	}
	for _, name := range []string{stepobs.MetricKernelObserved, stepobs.MetricPlannerStepObserved} {
		bit := ""
		for _, line := range strings.Split(body, "\n") {
			if strings.HasPrefix(line, name+" ") {
				bit = strings.TrimSpace(strings.TrimPrefix(line, name))
			}
		}
		if bit != "0" && bit != "1" {
			t.Fatalf("%s rendered as %q, want a well-formed 0 or 1 presence bit", name, bit)
		}
	}
}

func TestMicroSpanLegsReachThePlannerStepFamily(t *testing.T) {
	newStepobsTestServer(t)
	tracer := metrics.NewMicroTracer()
	scope := tracer.Scope("micro-stepobs-1", metrics.MicroSpan{Kind: metrics.SpanSeat, Label: "device seat"})
	time.Sleep(2 * time.Millisecond)
	scope.End()

	before := stepobs.Default.Snapshot().PlannerEvents[string(stepobs.StepKindSeat)]
	tracer.Scope("micro-stepobs-2", metrics.MicroSpan{Kind: metrics.SpanSeat}).End()
	after := stepobs.Default.Snapshot().PlannerEvents[string(stepobs.StepKindSeat)]
	if after != before+1 {
		t.Fatalf("seat legs after one completed span = %d, want %d", after, before+1)
	}
	if !stepobs.Default.Snapshot().PlannerObserved {
		t.Fatal("planner_step_observed = false after a real span leg was fed")
	}
}

func TestDecodeStepsAndPhasesReachThePlannerStepFamily(t *testing.T) {
	newStepobsTestServer(t)
	stepBefore := stepobs.Default.Snapshot().PlannerEvents[string(stepobs.StepKindStep)]
	seatBefore := stepobs.Default.Snapshot().PlannerEvents[string(stepobs.StepKindSeat)]
	admissionBefore := stepobs.Default.Snapshot().PlannerEvents[string(stepobs.StepKindAdmission)]

	rec := enginestep.New(8)
	rec.ObserveDecodeStep(enginestep.PathBatched, 4, 9*time.Millisecond)
	rec.ObservePhase(enginestep.PhaseDeviceWait, 3*time.Millisecond)
	rec.ObservePhase(enginestep.PhaseAdmissionWait, 2*time.Millisecond)
	rec.ObservePhase(enginestep.PhasePrefixLookup, 1*time.Millisecond)

	snap := stepobs.Default.Snapshot()
	if got := snap.PlannerEvents[string(stepobs.StepKindStep)]; got != stepBefore+1 {
		t.Fatalf("step legs = %d, want %d (one decode forward)", got, stepBefore+1)
	}
	if got := snap.PlannerEvents[string(stepobs.StepKindSeat)]; got != seatBefore+1 {
		t.Fatalf("seat legs = %d, want %d (one device wait)", got, seatBefore+1)
	}
	if got := snap.PlannerEvents[string(stepobs.StepKindAdmission)]; got != admissionBefore+1 {
		t.Fatalf("admission legs = %d, want %d (one admission wait)", got, admissionBefore+1)
	}
	if got := snap.PlannerEvents[string(stepobs.StepKindTool)]; got != 0 {
		t.Fatalf("tool legs = %d, want 0 (a prefix lookup is not a tool call)", got)
	}
}

func TestStepKindVocabularyTracksMicroSpanKind(t *testing.T) {
	mirror := map[metrics.MicroSpanKind]stepobs.StepKind{
		metrics.SpanStep:      stepobs.StepKindStep,
		metrics.SpanTool:      stepobs.StepKindTool,
		metrics.SpanAdmission: stepobs.StepKindAdmission,
		metrics.SpanSeat:      stepobs.StepKindSeat,
		metrics.SpanVerdict:   stepobs.StepKindVerdict,
	}
	if len(mirror) != len(stepobs.StepKinds) {
		t.Fatalf("mirror covers %d kinds, stepobs.StepKinds has %d", len(mirror), len(stepobs.StepKinds))
	}
	for kind, want := range mirror {
		if string(kind) != string(want) {
			t.Fatalf("MicroSpanKind %q must mirror as stepobs kind %q, got %q", kind, want, want)
		}
		found := false
		for _, k := range stepobs.StepKinds {
			if k == want {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("mirrored kind %q is absent from stepobs.StepKinds", want)
		}
	}
	for _, k := range stepobs.StepKinds {
		covered := false
		for kind := range mirror {
			if string(kind) == string(k) {
				covered = true
				break
			}
		}
		if !covered {
			t.Fatalf("stepobs kind %q has no MicroSpanKind counterpart", k)
		}
	}
}

func TestNonNativeServeRendersNoEngineStepFamilies(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})
	srv, err := New(Config{EngineID: "test", Model: "api-default"})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	if srv.nativeEngineServing() {
		t.Fatalf("plannerKind = %q; this test needs a non-native gateway", plannerKind(srv.planner))
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	body := scrapeMetrics(t, ts)
	for _, name := range append(append([]string{}, stepobs.MetricFamilies...), enginestep.MetricFamilies...) {
		if strings.Contains(body, "# TYPE "+name+" ") {
			t.Fatalf("non-native gateway rendered native family %q", name)
		}
	}
	if hasLine(body, "fak_engine_kernel_observed 0") {
		t.Fatal("non-native gateway emitted a kernel observed bit")
	}
}
