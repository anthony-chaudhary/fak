package agent

import (
	"context"
	"math/rand"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestInKernelDecodeIterationStepSerialRecordsForwardTiming(t *testing.T) {
	cfg := tinyCfg()
	cfg.EOSTokenID = -1
	m := model.NewSynthetic(cfg)
	s := m.NewSession()
	defer s.Close()

	logits := s.Prefill([]int{1, 2, 3})
	calls := 0
	measurement := &nativeInferenceMeasurement{
		inferenceDisabled: true,
		traceNow: func() time.Time {
			calls++
			return time.Unix(100, int64(calls*10))
		},
	}
	measurement.startDecodeTrace()

	ln := &decodeLane{
		s:           s,
		logits:      logits,
		rng:         rand.New(rand.NewSource(17)),
		temp:        0.7,
		topP:        0.9,
		maxNew:      3,
		stops:       map[int]bool{},
		ctx:         context.Background(),
		forwarded:   make([]int, 0),
		measurement: measurement,
		emit:        func(int) bool { return false },
	}
	iter := newInKernelDecodeIteration([]*decodeLane{ln}, m, false)
	if !iter.stepSerial(context.Background()) {
		t.Fatal("expected stepSerial to advance lane")
	}
	if ln.err != nil {
		t.Fatalf("unexpected lane error: %v", ln.err)
	}
	if len(measurement.traceEvents) == 0 {
		t.Fatal("expected decode trace event")
	}
	ev := measurement.traceEvents[0]
	if ev.Forward == nil {
		t.Fatal("expected forward timing on trace event")
	}
	if ev.Forward.Kind != NativeForwardSessionStep {
		t.Fatalf("got forward kind %q, want %q", ev.Forward.Kind, NativeForwardSessionStep)
	}
	if ev.Forward.ActiveLanes != 1 {
		t.Fatalf("got active lanes %d, want 1", ev.Forward.ActiveLanes)
	}
	if ev.Forward.DurationNS <= 0 {
		t.Fatalf("got duration_ns %d, want > 0", ev.Forward.DurationNS)
	}
}
