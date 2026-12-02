package model

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
	"reflect"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/computetrace"
)

var errV41ColdCohortStopped = errors.New("model: V4.1 cold cohort stopped")

// Bound every suspended forward's simultaneously retained host state: the
// existing exact v41ProjScratch high-water plus eight conservative full-width
// f32 panels (x, four streams, mHC pre, final hidden, and one spare panel).
// Published DS4.1 geometry is about 1.36 GiB scratch per lane; this ceiling
// admits at most the intended four-lane cohort while refusing wider/overbound
// geometry before selection.
const v41ColdCohortRetainedHostLimit = int64(6 << 30)

// V41ColdPrefillLane is one independent ordinary cold prompt. IDs are stable
// caller identities. The Session remains caller-owned and must not be used until
// PrefillV41ColdCohort returns.
type V41ColdPrefillLane struct {
	ID      uint64
	Context context.Context
	Session *Session
	IDs     []int
}

type v41ColdPull struct {
	lane V41ColdPrefillLane
	next func() (int, error, bool)
	stop func()
	act  *Activations
}

// PrefillV41ColdCohort runs one to four compatible fresh-session cold panels.
// It preserves each panel's ordinary arithmetic and visits the sessions once per
// complete layer, improving shared expert-ring locality without concurrent
// backend calls or token-step substitution. Selected forbids replay.
func (m *Model) PrefillV41ColdCohort(input []V41ColdPrefillLane) (out V41BatchResult, err error) {
	out.Lanes = make([]V41BatchLaneResult, len(input))
	for i := range input {
		out.Lanes[i].ID = input[i].ID
	}
	if err = m.admitV41ColdCohort(input); err != nil {
		return out, err
	}
	owner := backendExecutionOwner(input[0].Session.Backend)
	if owner == nil {
		return out, fmt.Errorf("%w: backend has no execution owner", ErrV41BatchUnavailable)
	}
	if !owner.TryLock() {
		return out, ErrV41BatchBusy
	}
	scope := &backendExecutionScope{owner: owner, live: true}
	complete := false
	defer func() {
		successful := complete && err == nil
		scope.finishCompleted(&successful)
	}()
	for _, lane := range input {
		scope.bind(lane.Session)
	}
	out.Selected = true

	ends := make([]func(), 0, len(input))
	defer func() { v41BatchEndKeepAlive(&ends, &err, complete) }()
	for i, lane := range input {
		s := lane.Session
		if lane.Context != nil && lane.Context.Err() != nil {
			out.Lanes[i].Err = lane.Context.Err()
			continue
		}
		ends = append(ends, s.BeginGPUKeepAlive())
		s.validateDeviceOnlyExecution("prefill")
		s.ensureOpenBackendSession()
		if cause := m.v41PrefillFirstTokenAdmitted(len(lane.IDs)); cause != nil {
			err = cause
			break
		}
	}
	if err != nil {
		for i := range out.Lanes {
			if out.Lanes[i].Err == nil {
				out.Lanes[i].Err = ErrV41BatchAborted
			}
		}
		complete = true
		return out, err
	}

	m.v41SetExpertFaultPhase(V41PhasePrefill)
	defer m.v41SetExpertFaultPhase(V41PhaseUnknown)
	pulls := make([]*v41ColdPull, len(input))
	for i, lane := range input {
		if out.Lanes[i].Err != nil {
			continue
		}
		pull := &v41ColdPull{lane: lane}
		state := lane.Session.v41State()
		seq := func(yield func(int, error) bool) {
			act, runErr := m.forwardV41WithHeadModeCoreYield(lane.IDs, state, true, true, func(layer int) bool {
				return yield(layer, nil)
			})
			pull.act = act
			if runErr != nil && !errors.Is(runErr, errV41ColdCohortStopped) {
				yield(-1, runErr)
			}
		}
		pull.next, pull.stop = iter.Pull2(seq)
		pulls[i] = pull
	}
	defer func() {
		for _, pull := range pulls {
			if pull != nil && pull.stop != nil {
				pull.stop()
			}
		}
	}()

	var primary error
	for layer := 0; layer < m.Cfg.NumLayers && primary == nil; layer++ {
		for i, pull := range pulls {
			if pull == nil || out.Lanes[i].Err != nil {
				continue
			}
			if ctx := pull.lane.Context; ctx != nil && ctx.Err() != nil {
				out.Lanes[i].Err = ctx.Err()
				pull.stop()
				pull.stop = nil
				continue
			}
			gotLayer, runErr, ok := pull.next()
			if !ok || runErr != nil || gotLayer != layer {
				if runErr == nil {
					runErr = fmt.Errorf("%w: lane ended before layer %d", ErrV41ForwardStage, layer)
				}
				out.Lanes[i].Err = runErr
				primary = runErr
				break
			}
		}
	}
	if primary == nil {
		for i, pull := range pulls {
			if pull == nil || out.Lanes[i].Err != nil {
				continue
			}
			if ctx := pull.lane.Context; ctx != nil && ctx.Err() != nil {
				out.Lanes[i].Err = ctx.Err()
				pull.stop()
				pull.stop = nil
				continue
			}
			_, runErr, ok := pull.next() // resume head, publication and commit
			if ok || runErr != nil {
				if runErr == nil {
					runErr = fmt.Errorf("%w: lane did not finish after final layer", ErrV41ForwardStage)
				}
				out.Lanes[i].Err = runErr
				primary = runErr
				break
			}
			out.Lanes[i].Logits = lastLogits(pull.act)
			pull.act = nil // release the final hidden panel before another lane's head
			out.Lanes[i].Committed = true
			m.v41NoteWorkload(v41WorkloadCold, len(pull.lane.IDs), len(pull.lane.IDs))
			m.v41NoteExpertFaultToken(len(pull.lane.IDs))
		}
	}
	if primary != nil {
		for i, pull := range pulls {
			if pull != nil && !out.Lanes[i].Committed && out.Lanes[i].Err == nil {
				out.Lanes[i].Err = ErrV41BatchAborted
			}
		}
	}
	complete = true
	return out, primary
}

func (m *Model) admitV41ColdCohort(input []V41ColdPrefillLane) error {
	decline := func(reason string) error { return fmt.Errorf("%w: %s", ErrV41BatchUnavailable, reason) }
	if m == nil || !m.Cfg.IsDeepSeekV41() || len(input) < 1 || len(input) > v41SharedHeadMaxLanes {
		return decline("need one to four V4.1 sessions")
	}
	if m.v41EPRequested() || m.EPDecodeCoordinated() {
		return decline("expert-parallel sessions require coordinated scalar entrypoints")
	}
	if v41ActivationTraceEnvPath() != "" || computetrace.Enabled() {
		return decline("activation tracing cannot span suspended cold forwards")
	}
	if err := m.v41ForwardAdmitted(); err != nil {
		return fmt.Errorf("%w: %w", ErrV41BatchUnavailable, err)
	}
	first := input[0].Session
	if first == nil || first.Backend == nil {
		return decline("nil session or backend")
	}
	v := reflect.ValueOf(first.Backend)
	if v.Kind() != reflect.Pointer || v.IsNil() {
		return decline("backend lacks a stable pointer identity")
	}
	owner := backendExecutionOwner(first.Backend)
	if _, ok := first.Backend.(compute.V41StepBatchBackend); ok && os.Getenv(v41StepBatchEnv) != "0" {
		return decline("backend cold prefill recording window cannot span interleaved panels")
	}
	if recording, ok := first.Backend.(compute.V41StepBatchRecordingBackend); ok && recording.V41StepBatchRecording() {
		return decline("backend already has an active recording window")
	}
	seenIDs := make(map[uint64]bool, len(input))
	seenSessions := make(map[*Session]bool, len(input))
	total := 0
	var retainedBytes int64
	scratchBytes := m.V41TransientResidentBytes()
	if scratchBytes <= 0 || scratchBytes == int64(^uint64(0)>>1) {
		return decline("cold scratch residency is unknown or overbound")
	}
	for _, lane := range input {
		s := lane.Session
		if s == nil || s.M != m || s.Backend != first.Backend || seenIDs[lane.ID] || seenSessions[s] {
			return decline("invalid or aliased lane")
		}
		if backendExecutionOwner(s.Backend) != owner || s.BackendSessionClosed() {
			return decline("backend recording domains differ or session is closed")
		}
		if s.Quant != first.Quant || s.Q4K != first.Q4K || s.KVPrecision != first.KVPrecision || s.executionPolicy != first.executionPolicy || s.DenseGPULayers != first.DenseGPULayers || s.GPULayers != first.GPULayers {
			return decline("session execution layout differs")
		}
		if s.v41ColdStages != nil {
			return decline("cold-stage attribution cannot span suspended forwards")
		}
		if mhc := s.v41MHCDeviceSeam(); mhc != nil && mhc.resident() {
			return decline("device-resident MHC panels cannot span suspended forwards")
		}
		if len(lane.IDs) == 0 || total > int(^uint(0)>>1)-len(lane.IDs) {
			return decline("empty or overbound prompt panel")
		}
		total += len(lane.IDs)
		laneBytes, ok := checkedMulInt64(int64(len(lane.IDs)), int64(m.Cfg.HiddenSize))
		if ok {
			laneBytes, ok = checkedMulInt64(laneBytes, 8*4)
		}
		if ok && laneBytes <= int64(^uint64(0)>>1)-scratchBytes {
			laneBytes += scratchBytes
		} else {
			ok = false
		}
		if !ok || laneBytes > v41ColdCohortRetainedHostLimit || retainedBytes > v41ColdCohortRetainedHostLimit-laneBytes {
			return decline("cohort retained host bound exceeded")
		}
		retainedBytes += laneBytes
		for _, id := range lane.IDs {
			if id < 0 || id >= m.Cfg.VocabSize {
				return decline("invalid token")
			}
		}
		if s.v41Forward != nil && (len(s.v41Forward.history) != 0 || len(s.v41Forward.layers) != 0 || s.v41Forward.activeStepRound != nil || s.v41Forward.dsparkCapture != nil) {
			return decline("session is not fresh")
		}
		seenIDs[lane.ID], seenSessions[s] = true, true
	}
	return nil
}
