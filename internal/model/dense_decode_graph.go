package model

import (
	"os"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

const (
	denseDeclineDisabled     = "disabled"
	denseDeclineSession      = "session"
	denseDeclinePosition     = "position"
	denseDeclineToken        = "token"
	denseDeclineObserver     = "observer"
	denseDeclineArchitecture = "architecture"
	denseDeclineGeometry     = "geometry"
	denseDeclineKVPrecision  = "kv_precision"
	denseDeclineTensors      = "tensors"
	denseDeclineProjection   = "projection"
	denseDeclineHead         = "head"
	denseDeclineKVBudget     = "kv_budget"
	denseDeclineDeviceKV     = "device_kv"
	denseDeclineGraph        = "graph_error"
)

func denseQ4KDecodeGraphEnabled() bool {
	return os.Getenv("FAK_DENSE_Q4K_DECODE_GRAPH") != "0"
}

var denseDecodeKVBudgetBytes atomic.Int64

func init() { denseDecodeKVBudgetBytes.Store(4 << 30) }

func SetDenseQ4KDecodeKVBudgetBytes(bytes int64) {
	if bytes <= 0 {
		bytes = 4 << 30
	}
	denseDecodeKVBudgetBytes.Store(bytes)
}

// denseDecodeKVSides is the number of f32 device sides a dense mirror holds (KPost, V).
const denseDecodeKVSides = 2

func denseDecodeKVLimit(sessionBudget, deviceTotal, modelResident, otherKV int64) int64 {
	if deviceTotal <= 0 || sessionBudget <= 0 {
		return 0
	}
	room := int64(metalQ8UploadFraction*float64(deviceTotal)) - modelResident - otherKV
	if room < 0 {
		room = 0
	}
	return min(sessionBudget, room)
}

func denseDecodeKVCapacity(cfg Config, need int, limitBytes int64) int {
	capTokens := 2 * need
	if capTokens < need+256 {
		capTokens = need + 256
	}
	if mp := cfg.MaxPositionEmbeddings; mp >= need && capTokens > mp {
		capTokens = mp
	}
	perToken := int64(denseDecodeKVSides) * int64(cfg.NumLayers) * int64(cfg.NumKVHeads*cfg.HeadDim) * 4
	if perToken <= 0 {
		return 0
	}
	if maxTokens := limitBytes / perToken; int64(capTokens) > maxTokens {
		capTokens = int(maxTokens)
	}
	return capTokens
}

type DenseQ4KDecodeGraphReceipt struct {
	// Accepted is true when the last token ran through the graph and returned its logits.
	Accepted bool
	// DeclineReason names why the last token fell back to blockStep ("" when accepted).
	DeclineReason                      string
	CommandBuffers                     int
	Encoders                           int
	GPUMilliseconds, WaitMilliseconds  float64
	HostUploadBytes, HostReadbackBytes uint64
	DeviceKVSeedBytes                  uint64
	DeviceKVCapacity                   int

	AcceptedTokens, DeclinedTokens uint64
	GraphFallbacks                 uint64
	// DeviceKVReseeds counts full mirror reseeds (allocation, growth or invalidation).
	DeviceKVReseeds uint64
	DeclineCounts   map[string]uint64
}

type denseDecodeGraphState struct {
	kv       *metalgemm.DeviceKV
	cache    *KVCache
	gen      uint64
	rows     int
	capacity int

	readyModel              *Model // model whose tensors + projections were verified device-resident
	notReadyModel           *Model
	notReadyReason          string
	ones                    []float32
	graphFailures           int
	injectPostSubmitFailure bool

	receipt DenseQ4KDecodeGraphReceipt
}

func (s *Session) denseDecodeState() *denseDecodeGraphState {
	if s.denseDecode == nil {
		s.denseDecode = &denseDecodeGraphState{}
	}
	return s.denseDecode
}

// invalidate frees the device KV mirror; the next accepted token reseeds it.
func (st *denseDecodeGraphState) invalidate() {
	if st == nil {
		return
	}
	if st.kv != nil {
		st.kv.Close()
	}
	st.kv, st.cache, st.gen, st.rows, st.capacity = nil, nil, 0, 0, 0
}

func (st *denseDecodeGraphState) decline(reason string) {
	r := &st.receipt
	r.Accepted, r.DeclineReason = false, reason
	r.CommandBuffers, r.Encoders = 0, 0
	r.GPUMilliseconds, r.WaitMilliseconds = 0, 0
	r.HostUploadBytes, r.HostReadbackBytes, r.DeviceKVSeedBytes = 0, 0, 0
	r.DeclinedTokens++
	if r.DeclineCounts == nil {
		r.DeclineCounts = make(map[string]uint64)
	}
	r.DeclineCounts[reason]++
}

func (s *Session) DenseQ4KDecodeGraphReceipt() DenseQ4KDecodeGraphReceipt {
	if s == nil || s.denseDecode == nil {
		return DenseQ4KDecodeGraphReceipt{}
	}
	out := s.denseDecode.receipt
	if src := s.denseDecode.receipt.DeclineCounts; src != nil {
		out.DeclineCounts = make(map[string]uint64, len(src))
		for k, v := range src {
			out.DeclineCounts[k] = v
		}
	}
	return out
}

func (s *Session) closeDenseDecodeGraph() {
	if s == nil || s.denseDecode == nil {
		return
	}
	s.denseDecode.invalidate()
}
