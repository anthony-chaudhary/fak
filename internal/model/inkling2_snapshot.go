package model

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	inkling2SnapshotMagic   = "FAKI2V"
	inkling2SnapshotVersion = uint16(1)
	inkling2SnapshotHeader  = len(inkling2SnapshotMagic) + 2 + sha256.Size

	// Inkling2DefaultSnapshotBoundary is the default prefill-chunk token alignment
	// at which full-state snapshots are taken for host-RAM parking.
	Inkling2DefaultSnapshotBoundary = 512

	// Inkling2DefaultParkIdleTTL is the proposed idle duration before a resident
	// slot is snapshotted to host RAM and evicted from device memory.
	Inkling2DefaultParkIdleTTL = 10 * time.Minute

	// Inkling2DefaultParkedHostTTL is the proposed retention duration for a parked
	// host-RAM snapshot before it is discarded.
	Inkling2DefaultParkedHostTTL = 2 * time.Hour
)

var (
	// ErrInkling2SnapshotIntegrity reports a corrupted, truncated, or unauthentic
	// serialized Inkling-2 state snapshot.
	ErrInkling2SnapshotIntegrity = errors.New("model: inkling2 state snapshot integrity check failed")
	// ErrInkling2SnapshotVersion reports an unsupported wire format version.
	ErrInkling2SnapshotVersion = errors.New("model: unsupported inkling2 state snapshot version")
	// ErrInkling2SnapshotScope reports a model identity, hyperparameter, backend,
	// or KV dtype mismatch between a snapshot and the target session.
	ErrInkling2SnapshotScope = errors.New("model: inkling2 state snapshot scope mismatch")
	// ErrInkling2SnapshotInvalid reports structurally inconsistent snapshot fields.
	ErrInkling2SnapshotInvalid = errors.New("model: invalid inkling2 state snapshot")
	// ErrInkling2SnapshotUnavailable reports a session mode (such as Metal or
	// speculative decode) that does not allow full-state host snapshots.
	ErrInkling2SnapshotUnavailable = errors.New("model: inkling2 state snapshot unavailable for session")
)

// Inkling2VisitSnapshot holds one layer-visit's host-RAM state at a snapshot
// position: global KV rows [0, Pos) or local sliding-window ring rows [Lo, Pos)
// in position order, optional quantized KV scales (for FP8/NVFP4 global visits),
// and the full short-conv history.
type Inkling2VisitSnapshot struct {
	Local  bool
	Lo     int
	Rows   int
	K      []float32
	V      []float32
	KScale []float32
	VScale []float32
	Conv   []float32
}

// Inkling2VisitStateSnapshot is a complete, independently owned host-RAM snapshot of an
// Inkling-2 scalar session at position Pos. It carries global and local-ring KV
// rows up to Pos, short-conv histories, horizon/boundary metadata, and model
// identity so an idle slot can park off-device and reload through a verified
// restore.
type Inkling2VisitStateSnapshot struct {
	HP                Inkling2LoopHParams
	ModelID           string
	Backend           string
	KVDType           string
	Pos               int
	SharedPassKV      bool
	Horizon           int
	BoundaryAlignment int
	VisitCaps         []int
	Slots             []Inkling2VisitSnapshot
}

func inkling2SnapshotVisitCount(hp Inkling2LoopHParams) int {
	return hp.Layers + (hp.Passes-1)*(hp.CoreEnd-hp.CoreStart)
}

func inkling2SnapshotVisitLayer(hp Inkling2LoopHParams, slot int) int {
	if slot < hp.Layers {
		return slot
	}
	core := hp.CoreEnd - hp.CoreStart
	return hp.CoreStart + (slot-hp.Layers)%core
}

func inkling2SnapshotConvFloats(hp Inkling2LoopHParams) int {
	kvDim := hp.KVHeads * hp.HeadDim
	return (2*kvDim + 2*hp.Hidden) * (hp.ConvKernel - 1)
}

func inkling2SnapshotValidKVDType(dt string) bool {
	switch dt {
	case "f32", "f16", "fp8", "nvfp4":
		return true
	default:
		return false
	}
}

func inkling2SnapshotGlobalWords(hp Inkling2LoopHParams, rows int, kvDType string) (kvWords, scaleWords int, err error) {
	if rows < 0 {
		return 0, 0, fmt.Errorf("%w: negative row count %d", ErrInkling2SnapshotInvalid, rows)
	}
	if rows == 0 {
		return 0, 0, nil
	}
	kvDim := hp.KVHeads * hp.HeadDim
	switch kvDType {
	case "f32":
		return rows * kvDim, 0, nil
	case "f16":
		return (rows*kvDim + 1) / 2, 0, nil
	case "fp8":
		return compute.Ink2FP8KVCodeFloats(rows, hp.KVHeads, hp.HeadDim),
			compute.Ink2FP8KVScaleFloats(rows, hp.KVHeads), nil
	case "nvfp4":
		if hp.HeadDim%16 != 0 {
			return 0, 0, fmt.Errorf("%w: nvfp4 requires head_dim divisible by 16, got %d", ErrInkling2SnapshotInvalid, hp.HeadDim)
		}
		return compute.Ink2NVFP4KVCodeFloats(rows, hp.KVHeads, hp.HeadDim),
			compute.Ink2NVFP4KVScaleFloats(rows, hp.KVHeads, hp.HeadDim), nil
	default:
		return 0, 0, fmt.Errorf("%w: unknown kv dtype %q", ErrInkling2SnapshotInvalid, kvDType)
	}
}

func validateInkling2SnapshotHParams(hp Inkling2LoopHParams) error {
	if hp.Layers <= 0 || hp.Hidden <= 0 || hp.KVHeads <= 0 || hp.HeadDim <= 0 || hp.ConvKernel < 1 {
		return fmt.Errorf("%w: invalid model geometry", ErrInkling2SnapshotInvalid)
	}
	if len(hp.LocalLayer) != hp.Layers {
		return fmt.Errorf("%w: local layer pattern len=%d, want %d", ErrInkling2SnapshotInvalid, len(hp.LocalLayer), hp.Layers)
	}
	if hp.CoreStart == hp.CoreEnd {
		if hp.CoreStart < 0 || hp.CoreStart > hp.Layers || hp.Passes != 1 {
			return fmt.Errorf("%w: invalid empty loop core [%d,%d) x%d", ErrInkling2SnapshotInvalid, hp.CoreStart, hp.CoreEnd, hp.Passes)
		}
	} else if hp.CoreStart <= 0 || hp.CoreEnd < hp.CoreStart || hp.CoreEnd > hp.Layers || hp.Passes < 1 {
		return fmt.Errorf("%w: invalid loop core [%d,%d) x%d", ErrInkling2SnapshotInvalid, hp.CoreStart, hp.CoreEnd, hp.Passes)
	}
	return nil
}

// Validate checks structural consistency of the snapshot against its own
// hyperparameters, KV dtype, and position. It fails closed on any discrepancy.
func (s *Inkling2VisitStateSnapshot) Validate() error {
	if s == nil {
		return fmt.Errorf("%w: nil snapshot", ErrInkling2SnapshotInvalid)
	}
	if err := validateInkling2SnapshotHParams(s.HP); err != nil {
		return err
	}
	if s.Pos < 0 {
		return fmt.Errorf("%w: negative position %d", ErrInkling2SnapshotInvalid, s.Pos)
	}
	if s.Horizon < 0 {
		return fmt.Errorf("%w: negative horizon %d", ErrInkling2SnapshotInvalid, s.Horizon)
	}
	if s.BoundaryAlignment < 0 {
		return fmt.Errorf("%w: negative boundary alignment %d", ErrInkling2SnapshotInvalid, s.BoundaryAlignment)
	}
	if !inkling2SnapshotValidKVDType(s.KVDType) {
		return fmt.Errorf("%w: invalid kv dtype %q", ErrInkling2SnapshotInvalid, s.KVDType)
	}
	slots := inkling2SnapshotVisitCount(s.HP)
	if len(s.Slots) != slots {
		return fmt.Errorf("%w: slots=%d, want %d", ErrInkling2SnapshotInvalid, len(s.Slots), slots)
	}
	if len(s.VisitCaps) != 0 && len(s.VisitCaps) != slots {
		return fmt.Errorf("%w: visit caps=%d, want 0 or %d", ErrInkling2SnapshotInvalid, len(s.VisitCaps), slots)
	}
	kvDim := s.HP.KVHeads * s.HP.HeadDim
	convLen := inkling2SnapshotConvFloats(s.HP)
	for i, sl := range s.Slots {
		wantLocal := s.HP.LocalLayer[inkling2SnapshotVisitLayer(s.HP, i)]
		if sl.Local != wantLocal {
			return fmt.Errorf("%w: slot %d local=%v, want %v", ErrInkling2SnapshotInvalid, i, sl.Local, wantLocal)
		}
		if len(sl.Conv) != convLen {
			return fmt.Errorf("%w: slot %d conv floats=%d, want %d", ErrInkling2SnapshotInvalid, i, len(sl.Conv), convLen)
		}
		if sl.Lo < 0 || sl.Rows < 0 || sl.Lo+sl.Rows > s.Pos {
			return fmt.Errorf("%w: slot %d span [%d, %d) exceeds pos %d", ErrInkling2SnapshotInvalid, i, sl.Lo, sl.Lo+sl.Rows, s.Pos)
		}
		if s.SharedPassKV && i >= s.HP.Layers {
			if sl.Rows != 0 || len(sl.K) != 0 || len(sl.V) != 0 || len(sl.KScale) != 0 || len(sl.VScale) != 0 {
				return fmt.Errorf("%w: slot %d has KV rows under shared-pass KV mode", ErrInkling2SnapshotInvalid, i)
			}
			continue
		}
		if sl.Local {
			wantLo := max(0, s.Pos-s.HP.SlidingWindow)
			wantRows := s.Pos - wantLo
			if sl.Lo != wantLo || sl.Rows != wantRows {
				return fmt.Errorf("%w: local slot %d span [%d, %d), want [%d, %d)", ErrInkling2SnapshotInvalid, i, sl.Lo, sl.Lo+sl.Rows, wantLo, s.Pos)
			}
			wantWords := wantRows * kvDim
			if len(sl.K) != wantWords || len(sl.V) != wantWords {
				return fmt.Errorf("%w: local slot %d K/V floats=%d/%d, want %d", ErrInkling2SnapshotInvalid, i, len(sl.K), len(sl.V), wantWords)
			}
			if len(sl.KScale) != 0 || len(sl.VScale) != 0 {
				return fmt.Errorf("%w: local slot %d must not carry quantized KV scales", ErrInkling2SnapshotInvalid, i)
			}
			continue
		}
		if sl.Lo != 0 || sl.Rows != s.Pos {
			return fmt.Errorf("%w: global slot %d span [%d, %d), want [0, %d)", ErrInkling2SnapshotInvalid, i, sl.Lo, sl.Lo+sl.Rows, s.Pos)
		}
		wantKV, wantScale, err := inkling2SnapshotGlobalWords(s.HP, sl.Rows, s.KVDType)
		if err != nil {
			return err
		}
		if len(sl.K) != wantKV || len(sl.V) != wantKV {
			return fmt.Errorf("%w: global slot %d K/V words=%d/%d, want %d (%s)", ErrInkling2SnapshotInvalid, i, len(sl.K), len(sl.V), wantKV, s.KVDType)
		}
		if len(sl.KScale) != wantScale || len(sl.VScale) != wantScale {
			return fmt.Errorf("%w: global slot %d K/V scale words=%d/%d, want %d (%s)", ErrInkling2SnapshotInvalid, i, len(sl.KScale), len(sl.VScale), wantScale, s.KVDType)
		}
	}
	return nil
}

// VerifyScope checks that the snapshot matches the target model's hyperparameters,
// identity, backend, and global KV dtype. Empty expectedBackend or expectedKVDType
// skips that individual check; expectedHP and expectedModelID are always verified.
func (s *Inkling2VisitStateSnapshot) VerifyScope(expectedHP Inkling2LoopHParams, expectedModelID, expectedBackend, expectedKVDType string) error {
	if s == nil {
		return fmt.Errorf("%w: nil snapshot", ErrInkling2SnapshotInvalid)
	}
	gotHP, err := json.Marshal(s.HP)
	if err != nil {
		return fmt.Errorf("%w: encode snapshot hparams: %v", ErrInkling2SnapshotScope, err)
	}
	wantHP, err := json.Marshal(expectedHP)
	if err != nil {
		return fmt.Errorf("%w: encode expected hparams: %v", ErrInkling2SnapshotScope, err)
	}
	if !bytes.Equal(gotHP, wantHP) {
		return fmt.Errorf("%w: model hyperparameters differ", ErrInkling2SnapshotScope)
	}
	if s.ModelID != expectedModelID {
		return fmt.Errorf("%w: model identity %q != expected %q", ErrInkling2SnapshotScope, s.ModelID, expectedModelID)
	}
	if expectedBackend != "" && s.Backend != expectedBackend {
		return fmt.Errorf("%w: backend %q != expected %q", ErrInkling2SnapshotScope, s.Backend, expectedBackend)
	}
	if expectedKVDType != "" && s.KVDType != expectedKVDType {
		return fmt.Errorf("%w: kv dtype %q != expected %q", ErrInkling2SnapshotScope, s.KVDType, expectedKVDType)
	}
	return nil
}

// AtBoundary reports whether Pos sits on the snapshot's declared boundary alignment.
func (s *Inkling2VisitStateSnapshot) AtBoundary() bool {
	if s == nil {
		return false
	}
	if s.BoundaryAlignment <= 0 {
		return true
	}
	return s.Pos%s.BoundaryAlignment == 0
}

// ResidentBytes returns the host-RAM payload bytes retained by this snapshot,
// excluding Go slice headers.
func (s *Inkling2VisitStateSnapshot) ResidentBytes() int64 {
	if s == nil {
		return 0
	}
	var floats int64
	for _, sl := range s.Slots {
		floats += int64(len(sl.K) + len(sl.V) + len(sl.KScale) + len(sl.VScale) + len(sl.Conv))
	}
	return floats*4 + int64(len(s.VisitCaps))*8
}

// Clone returns an independent deep copy of s.
func (s *Inkling2VisitStateSnapshot) Clone() *Inkling2VisitStateSnapshot {
	if s == nil {
		return nil
	}
	out := *s
	if s.HP.LocalLayer != nil {
		out.HP.LocalLayer = append([]bool(nil), s.HP.LocalLayer...)
	}
	if s.VisitCaps != nil {
		out.VisitCaps = append([]int(nil), s.VisitCaps...)
	}
	if s.Slots != nil {
		out.Slots = make([]Inkling2VisitSnapshot, len(s.Slots))
		for i, sl := range s.Slots {
			out.Slots[i] = Inkling2VisitSnapshot{
				Local:  sl.Local,
				Lo:     sl.Lo,
				Rows:   sl.Rows,
				K:      append([]float32(nil), sl.K...),
				V:      append([]float32(nil), sl.V...),
				KScale: append([]float32(nil), sl.KScale...),
				VScale: append([]float32(nil), sl.VScale...),
				Conv:   append([]float32(nil), sl.Conv...),
			}
		}
	}
	return &out
}

// MarshalBinary returns a deterministic, versioned, SHA-256-authenticated binary
// representation of the complete Inkling-2 session state.
func (s *Inkling2VisitStateSnapshot) MarshalBinary() ([]byte, error) {
	if err := s.Validate(); err != nil {
		return nil, err
	}
	hpBytes, err := json.Marshal(s.HP)
	if err != nil {
		return nil, fmt.Errorf("model: encode inkling2 snapshot hparams: %w", err)
	}
	var payload snapshotEncoder
	payload.bytes(hpBytes)
	payload.bytes([]byte(s.ModelID))
	payload.bytes([]byte(s.Backend))
	payload.bytes([]byte(s.KVDType))
	payload.integer(s.Pos)
	payload.boolean(s.SharedPassKV)
	payload.integer(s.Horizon)
	payload.integer(s.BoundaryAlignment)
	payload.ints(s.VisitCaps)
	payload.count(len(s.Slots))
	for _, sl := range s.Slots {
		payload.boolean(sl.Local)
		payload.integer(sl.Lo)
		payload.integer(sl.Rows)
		payload.f32(sl.K)
		payload.f32(sl.V)
		payload.f32(sl.KScale)
		payload.f32(sl.VScale)
		payload.f32(sl.Conv)
	}
	if payload.err != nil {
		return nil, payload.err
	}
	body := payload.Bytes()
	sum := sha256.Sum256(body)
	out := make([]byte, 0, inkling2SnapshotHeader+len(body))
	out = append(out, inkling2SnapshotMagic...)
	var version [2]byte
	binary.BigEndian.PutUint16(version[:], inkling2SnapshotVersion)
	out = append(out, version[:]...)
	out = append(out, sum[:]...)
	out = append(out, body...)
	return out, nil
}

// DecodeInkling2VisitStateSnapshot verifies the magic, version, SHA-256 checksum,
// model hyperparameters, model identity, and structural invariants of a
// serialized Inkling-2 state snapshot. Any mismatch or corruption fails closed
// with a typed error.
func DecodeInkling2VisitStateSnapshot(data []byte, expectedHP Inkling2LoopHParams, expectedModelID string) (*Inkling2VisitStateSnapshot, error) {
	if len(data) < inkling2SnapshotHeader {
		return nil, fmt.Errorf("%w: truncated header", ErrInkling2SnapshotIntegrity)
	}
	if string(data[:len(inkling2SnapshotMagic)]) != inkling2SnapshotMagic {
		return nil, fmt.Errorf("%w: unknown magic", ErrInkling2SnapshotIntegrity)
	}
	versionAt := len(inkling2SnapshotMagic)
	if version := binary.BigEndian.Uint16(data[versionAt : versionAt+2]); version != inkling2SnapshotVersion {
		return nil, fmt.Errorf("%w: version %d (this build reads v%d)", ErrInkling2SnapshotVersion, version, inkling2SnapshotVersion)
	}
	wantSum := data[versionAt+2 : inkling2SnapshotHeader]
	body := data[inkling2SnapshotHeader:]
	gotSum := sha256.Sum256(body)
	if !bytes.Equal(wantSum, gotSum[:]) {
		return nil, ErrInkling2SnapshotIntegrity
	}

	d := snapshotDecoder{data: body}
	hpBytes := d.bytes()
	wantHPBytes, err := json.Marshal(expectedHP)
	if err != nil {
		return nil, fmt.Errorf("model: encode expected inkling2 hparams: %w", err)
	}
	if d.err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInkling2SnapshotIntegrity, d.err)
	}
	if !bytes.Equal(hpBytes, wantHPBytes) {
		return nil, fmt.Errorf("%w: model hyperparameters differ", ErrInkling2SnapshotScope)
	}
	modelID := string(d.bytes())
	if d.err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInkling2SnapshotIntegrity, d.err)
	}
	if modelID != expectedModelID {
		return nil, fmt.Errorf("%w: model identity %q != expected %q", ErrInkling2SnapshotScope, modelID, expectedModelID)
	}
	backend := string(d.bytes())
	kvDType := string(d.bytes())
	pos := d.integer()
	sharedPassKV := d.boolean()
	horizon := d.integer()
	boundaryAlignment := d.integer()
	visitCaps := d.ints()
	slotCount := d.count()
	wantSlots := inkling2SnapshotVisitCount(expectedHP)
	if d.err == nil && slotCount != wantSlots {
		return nil, fmt.Errorf("%w: slots=%d, want %d", ErrInkling2SnapshotInvalid, slotCount, wantSlots)
	}
	slots := make([]Inkling2VisitSnapshot, slotCount)
	for i := range slots {
		slots[i] = Inkling2VisitSnapshot{
			Local:  d.boolean(),
			Lo:     d.integer(),
			Rows:   d.integer(),
			K:      d.f32(),
			V:      d.f32(),
			KScale: d.f32(),
			VScale: d.f32(),
			Conv:   d.f32(),
		}
	}
	if d.err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInkling2SnapshotIntegrity, d.err)
	}
	if d.off != len(d.data) {
		return nil, fmt.Errorf("%w: %d trailing bytes", ErrInkling2SnapshotIntegrity, len(d.data)-d.off)
	}

	hpCopy := expectedHP
	if expectedHP.LocalLayer != nil {
		hpCopy.LocalLayer = append([]bool(nil), expectedHP.LocalLayer...)
	}
	out := &Inkling2VisitStateSnapshot{
		HP:                hpCopy,
		ModelID:           modelID,
		Backend:           backend,
		KVDType:           kvDType,
		Pos:               pos,
		SharedPassKV:      sharedPassKV,
		Horizon:           horizon,
		BoundaryAlignment: boundaryAlignment,
		VisitCaps:         visitCaps,
		Slots:             slots,
	}
	if err := out.Validate(); err != nil {
		return nil, err
	}
	return out, nil
}

// CaptureVisitStateSnapshot copies the full host forward state (global KV rows,
// local sliding-window rows, short-conv histories, and metadata) into an
// independently owned Inkling2VisitStateSnapshot.
func (h *Inkling2LoopHost) CaptureVisitStateSnapshot(modelID string, horizon, boundaryAlignment int) (*Inkling2VisitStateSnapshot, error) {
	if h == nil {
		return nil, fmt.Errorf("%w: nil host forward", ErrInkling2SnapshotInvalid)
	}
	if horizon < 0 {
		horizon = 0
	}
	if boundaryAlignment < 0 {
		boundaryAlignment = 0
	}
	hp := h.HP
	if hp.LocalLayer != nil {
		hp.LocalLayer = append([]bool(nil), hp.LocalLayer...)
	}
	kvDim := hp.KVHeads * hp.HeadDim
	sharedPassKV := h.pos > 0 && len(h.conv) > hp.Layers && len(h.keys[hp.Layers]) == 0
	slots := make([]Inkling2VisitSnapshot, len(h.conv))
	for i := range slots {
		local := hp.LocalLayer[inkling2SnapshotVisitLayer(hp, i)]
		conv := append([]float32(nil), h.conv[i]...)
		if sharedPassKV && i >= hp.Layers {
			slots[i] = Inkling2VisitSnapshot{Local: local, Conv: conv}
			continue
		}
		lo := 0
		if local {
			lo = max(0, h.pos-hp.SlidingWindow)
		}
		rows := h.pos - lo
		kFlat := make([]float32, 0, rows*kvDim)
		vFlat := make([]float32, 0, rows*kvDim)
		if rows > 0 {
			positions := h.positions[i]
			keys := h.keys[i]
			values := h.values[i]
			// Locate the contiguous suffix [lo, h.pos) by position so a host that
			// was previously restored from a local-window snapshot snapshots cleanly.
			start := len(positions) - rows
			if start < 0 || positions[start] != lo {
				start = -1
				for j, p := range positions {
					if p == lo {
						start = j
						break
					}
				}
			}
			if start < 0 || start+rows > len(positions) {
				return nil, fmt.Errorf("%w: slot %d missing positions [%d, %d)", ErrInkling2SnapshotInvalid, i, lo, h.pos)
			}
			for r := 0; r < rows; r++ {
				if positions[start+r] != lo+r {
					return nil, fmt.Errorf("%w: slot %d non-contiguous position %d at offset %d", ErrInkling2SnapshotInvalid, i, positions[start+r], r)
				}
				if len(keys[start+r]) != kvDim || len(values[start+r]) != kvDim {
					return nil, fmt.Errorf("%w: slot %d row %d K/V dim %d/%d, want %d", ErrInkling2SnapshotInvalid, i, lo+r, len(keys[start+r]), len(values[start+r]), kvDim)
				}
				kFlat = append(kFlat, keys[start+r]...)
				vFlat = append(vFlat, values[start+r]...)
			}
		}
		slots[i] = Inkling2VisitSnapshot{
			Local: local,
			Lo:    lo,
			Rows:  rows,
			K:     kFlat,
			V:     vFlat,
			Conv:  conv,
		}
	}
	snap := &Inkling2VisitStateSnapshot{
		HP:                hp,
		ModelID:           modelID,
		Backend:           "host",
		KVDType:           "f32",
		Pos:               h.pos,
		SharedPassKV:      sharedPassKV,
		Horizon:           horizon,
		BoundaryAlignment: boundaryAlignment,
		Slots:             slots,
	}
	if err := snap.Validate(); err != nil {
		return nil, err
	}
	return snap, nil
}

// RestoreVisitStateSnapshot verifies snap against h's model identity and geometry,
// then installs a deep copy of its KV rows, conv histories, and position.
// On any error, h is left completely untouched.
func (h *Inkling2LoopHost) RestoreVisitStateSnapshot(snap *Inkling2VisitStateSnapshot, expectedModelID string) error {
	if h == nil {
		return fmt.Errorf("%w: nil host forward", ErrInkling2SnapshotInvalid)
	}
	if err := snap.Validate(); err != nil {
		return err
	}
	if err := snap.VerifyScope(h.HP, expectedModelID, "host", "f32"); err != nil {
		return err
	}
	kvDim := h.HP.KVHeads * h.HP.HeadDim
	newKeys := make([][][]float32, len(snap.Slots))
	newValues := make([][][]float32, len(snap.Slots))
	newPositions := make([][]int, len(snap.Slots))
	newConv := make([][]float32, len(snap.Slots))
	for i, sl := range snap.Slots {
		newConv[i] = append([]float32(nil), sl.Conv...)
		if sl.Rows == 0 {
			continue
		}
		ks := make([][]float32, sl.Rows)
		vs := make([][]float32, sl.Rows)
		ps := make([]int, sl.Rows)
		for r := 0; r < sl.Rows; r++ {
			off := r * kvDim
			kRow := make([]float32, kvDim)
			vRow := make([]float32, kvDim)
			copy(kRow, sl.K[off:off+kvDim])
			copy(vRow, sl.V[off:off+kvDim])
			ks[r] = kRow
			vs[r] = vRow
			ps[r] = sl.Lo + r
		}
		newKeys[i] = ks
		newValues[i] = vs
		newPositions[i] = ps
	}
	h.keys = newKeys
	h.values = newValues
	h.positions = newPositions
	h.conv = newConv
	h.pos = 0
	_ = h.SetLastLoopKV(snap.SharedPassKV)
	h.pos = snap.Pos
	h.Features = nil
	return nil
}
