package runtime

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

// DeviceTurn is the witness for the most recent device-resident greedy decode.
type DeviceTurn struct {
	Backend         string  `json:"backend"`
	PromptTokens    int     `json:"prompt_tokens"`
	Tokens          []int   `json:"tokens"`
	TTFTMs          float64 `json:"ttft_ms"`
	DecodeMs        float64 `json:"decode_ms"`
	DecodeTokPerSec float64 `json:"decode_tok_per_sec"`
}

// WeightLedger is the device allocation ledger restricted to the weights class.
type WeightLedger struct {
	Allocs    int64 `json:"allocs"`
	LiveBytes int64 `json:"live_bytes"`
	H2DBytes  int64 `json:"h2d_bytes"`
}

type deviceState struct {
	mu   sync.Mutex
	last DeviceTurn
}

func (r *Runtime) deviceDecodeEnabled() bool {
	return r != nil && !r.synthetic && r.mdl != nil && r.tok != nil &&
		r.computeBackend != nil && r.computeBackend.Caps().DeviceMemory
}

func (r *Runtime) decodeDevice(ctx context.Context, req enginekit.TurnRequest) (res enginekit.DecodeResult, err error) {
	ids, err := r.tok.Encode(req.Prompt)
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("enginekit/runtime: tokenize: %w", err)
	}
	if len(ids) == 0 {
		return enginekit.DecodeResult{}, errors.New("enginekit/runtime: empty prompt")
	}
	n := req.MaxTokens
	if n <= 0 {
		n = 16
	}
	r.dev.mu.Lock()
	defer r.dev.mu.Unlock()
	sess, err := r.mdl.NewBackendSessionChecked(r.computeBackend)
	if err != nil {
		return enginekit.DecodeResult{}, err
	}
	defer sess.Close()
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("enginekit/runtime: device decode: %v", p)
		}
	}()
	start := time.Now()
	next := compute.ArgmaxRef(sess.Prefill(ids))
	ttft := time.Since(start)
	out := []int{next}
	decodeStart := time.Now()
	for len(out) < n && !r.mdl.Cfg.IsEOS(next) {
		if err := ctx.Err(); err != nil {
			return enginekit.DecodeResult{}, err
		}
		id, host := sess.StepGreedy(next)
		if host != nil {
			id = compute.ArgmaxRef(host)
		}
		next = id
		out = append(out, next)
	}
	decode := time.Since(decodeStart)
	turn := DeviceTurn{
		Backend:      r.computeBackend.Name(),
		PromptTokens: len(ids),
		Tokens:       out,
		TTFTMs:       float64(ttft.Microseconds()) / 1000,
		DecodeMs:     float64(decode.Microseconds()) / 1000,
	}
	if steps := len(out) - 1; steps > 0 && decode > 0 {
		turn.DecodeTokPerSec = float64(steps) / decode.Seconds()
	}
	r.dev.last = turn
	text, derr := r.tok.Decode(out)
	if derr != nil || text == "" {
		text = formatTokenIDs(out)
	}
	tau := turn.DecodeMs
	if steps := len(out) - 1; steps > 0 {
		tau = turn.DecodeMs / float64(steps)
	}
	return enginekit.DecodeResult{
		Tokens:       len(out),
		PromptTokens: len(ids),
		Text:         text,
		TauMsPerTok:  tau,
		TTFTMs:       turn.TTFTMs,
	}, nil
}

// LastDeviceTurn returns the witness of the most recent device greedy decode.
func (r *Runtime) LastDeviceTurn() (DeviceTurn, bool) {
	if r == nil {
		return DeviceTurn{}, false
	}
	r.dev.mu.Lock()
	defer r.dev.mu.Unlock()
	return r.dev.last, r.dev.last.Backend != ""
}

// DeviceWeights reads the weights class of the backend's device allocation ledger.
func (r *Runtime) DeviceWeights() (WeightLedger, bool) {
	if r == nil || r.computeBackend == nil {
		return WeightLedger{}, false
	}
	led, ok := r.computeBackend.(interface {
		DeviceAllocLedger() compute.DeviceAllocSnapshot
	})
	if !ok {
		return WeightLedger{}, false
	}
	var w WeightLedger
	for _, c := range led.DeviceAllocLedger().Cells {
		if c.Class == compute.AllocWeights {
			w.Allocs += c.Allocs
			w.LiveBytes += c.LiveBytes
		}
	}
	if h, ok := r.computeBackend.(interface{ H2DXferBytes() uint64 }); ok {
		w.H2DBytes = int64(h.H2DXferBytes())
	}
	return w, true
}

// KernelSlot reports the status of a live compute kernel slot by name.
func (r *Runtime) KernelSlot(name string) (compute.HotKernelSlotStatus, bool) {
	st, ok := compute.LookupHotKernelStager(name)
	if !ok {
		return compute.HotKernelSlotStatus{}, false
	}
	return st.Slot().Status(), true
}

type computeSlotStager struct {
	st    compute.HotKernelStager
	entry string
}

func (c computeSlotStager) DefaultEntry() string { return c.entry }
func (c computeSlotStager) Disarm() error        { c.st.Slot().Disarm(); return nil }

func (c computeSlotStager) StageKernel(ctx context.Context, image []byte, entry string) (enginekit.StagedKernel, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cand, err := c.st.Stage(image, entry)
	if err != nil {
		return nil, err
	}
	return stagedComputeKernel{cand}, nil
}

type stagedComputeKernel struct{ c *compute.HotKernelCandidate }

func (s stagedComputeKernel) Parity() enginekit.KernelSlotParity {
	p := s.c.Parity()
	return enginekit.KernelSlotParity{Probes: p.Probes, Matched: p.Matched, Passed: p.Passed, Mode: p.Mode, Mismatches: p.Mismatches}
}
func (s stagedComputeKernel) Digest() string            { return s.c.Digest() }
func (s stagedComputeKernel) Activate() (uint64, error) { return s.c.Activate() }
func (s stagedComputeKernel) Discard() error            { return s.c.Discard() }

var kernelSlotEntries = map[string]string{
	"argmax_f32": "fak_argmax_f32",
}

func registerComputeKernelSlots() {
	for _, name := range compute.HotKernelStagers() {
		st, _ := compute.LookupHotKernelStager(name)
		entry := kernelSlotEntries[name]
		if entry == "" {
			entry = name
		}
		enginekit.RegisterKernelSlot(name, computeSlotStager{st: st, entry: entry})
	}
}
