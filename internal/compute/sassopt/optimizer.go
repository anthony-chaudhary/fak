package sassopt

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute/cubinelf"
	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
	"github.com/anthony-chaudhary/fak/internal/compute/sassmodel"
	"github.com/anthony-chaudhary/fak/internal/compute/sassprobe"
)

const (
	ClimbReceiptSchema   = "fak.sass.opt.climb/v1"
	defaultSigningSecret = "fak.sassopt.climb.v1"
	insnWidthBytes       = sassprobe.SASSInsnWidthBytes
	ctrlLower41Mask      = (uint64(1) << 41) - 1
	maxStallCycles       = 15
	numBarrierSlots      = 6
)

var (
	ErrEmptyCubin           = errors.New("sassopt: empty cubin")
	ErrInvalidTextLength    = errors.New("sassopt: .text section length must be a positive multiple of 16 bytes")
	ErrControlCountMismatch = errors.New("sassopt: control word count does not match instruction count")
	ErrOpcodeCorrupted      = errors.New("sassopt: non-control bits or ELF bytes modified")
	ErrIllegalSchedule      = errors.New("sassopt: illegal control-word schedule")
	ErrNilOracle            = errors.New("sassopt: bit-exact oracle is required")
	ErrNilHarness           = errors.New("sassopt: timing harness is required")
	ErrNoKernelSection      = errors.New("sassopt: matching .text kernel section not found")
	ErrNoCUDAGPU            = errors.New("sassopt: live CUDA GPU harness unavailable on this host")
)

type InsnWord struct {
	Lo   uint64
	Hi   uint64
	Ctrl sassaudit.ControlWord
}

type KernelText struct {
	KernelName  string
	SectionName string
	Arch        string
	SMArch      uint32
	Offset      uint64
	Size        uint64
	TextSHA256  string
	Words       []InsnWord
}

func (k KernelText) Controls() []sassaudit.ControlWord {
	out := make([]sassaudit.ControlWord, len(k.Words))
	for i, w := range k.Words {
		out[i] = w.Ctrl
	}
	return out
}

type InsnMeta struct {
	Index     int
	BaseOp    string
	RawOpcode string
	Pipe      sassmodel.PipeClass
	IsAsync   bool
	DependsOn []int
	MinDelay  uint8
}

type ScheduleConstraints struct {
	MinDelayFloors []uint8
	Insns          []InsnMeta
}

type Candidate struct {
	ID              string
	Description     string
	Controls        []sassaudit.ControlWord
	PredictedCycles float64
	PredictedDep    float64
}

type SearchConfig struct {
	MaxRounds         int
	MaxEvaluations    int
	MaxCandidatesStep int
	ABBARounds        int
	MinSpeedupRatio   float64
	AllowYieldToggle  bool
	AllowBarrierRemap bool
	AllowWaitHoist    bool
	SigningSecret     []byte
	ExecutionWitness  string
	Simulated         bool
}

func DefaultSearchConfig() SearchConfig {
	return SearchConfig{
		MaxRounds:         8,
		MaxEvaluations:    64,
		MaxCandidatesStep: 16,
		ABBARounds:        3,
		MinSpeedupRatio:   1.005,
		AllowYieldToggle:  true,
		AllowBarrierRemap: true,
		AllowWaitHoist:    true,
		Simulated:         true,
	}
}

type OracleResult struct {
	BitExact           bool   `json:"bit_exact"`
	VectorsChecked     int    `json:"vectors_checked"`
	FirstMismatchIndex int    `json:"first_mismatch_index,omitempty"`
	ExpectedBits       uint64 `json:"expected_bits,omitempty"`
	ActualBits         uint64 `json:"actual_bits,omitempty"`
	Reason             string `json:"reason,omitempty"`
}

type Oracle interface {
	Verify(ctx context.Context, baselineCubin, candidateCubin []byte, kernelName string) (OracleResult, error)
}

type TimingSample struct {
	DurationNS float64 `json:"duration_ns"`
	Witness    string  `json:"witness,omitempty"`
}

type TimingHarness interface {
	Measure(ctx context.Context, cubin []byte, kernelName string) (TimingSample, error)
}

type ABBARound struct {
	Round int     `json:"round"`
	A1NS  float64 `json:"a1_ns"`
	B1NS  float64 `json:"b1_ns"`
	B2NS  float64 `json:"b2_ns"`
	A2NS  float64 `json:"a2_ns"`
}

type ABBAResult struct {
	Rounds      []ABBARound `json:"rounds"`
	BaselineNS  float64     `json:"baseline_ns"`
	CandidateNS float64     `json:"candidate_ns"`
	Speedup     float64     `json:"speedup"`
	DeltaPct    float64     `json:"delta_pct"`
	Consistent  bool        `json:"consistent"`
}

type CandidateOutcome string

const (
	OutcomeKept            CandidateOutcome = "kept"
	OutcomeRejectedOracle  CandidateOutcome = "rejected_oracle_mismatch"
	OutcomeRejectedIllegal CandidateOutcome = "rejected_illegal_schedule"
	OutcomeRejectedNoGain  CandidateOutcome = "rejected_no_speedup"
	OutcomeRejectedNoisy   CandidateOutcome = "rejected_abba_inconsistent"
	OutcomeRejectedError   CandidateOutcome = "rejected_error"
)

type EvaluationRecord struct {
	Round           int              `json:"round"`
	CandidateID     string           `json:"candidate_id"`
	Description     string           `json:"description"`
	PredictedCycles float64          `json:"predicted_cycles"`
	Oracle          OracleResult     `json:"oracle"`
	ABBA            *ABBAResult      `json:"abba,omitempty"`
	Outcome         CandidateOutcome `json:"outcome"`
	RolledBack      bool             `json:"rolled_back"`
	Reason          string           `json:"reason,omitempty"`
}

type ClimbReceipt struct {
	Schema             string             `json:"schema"`
	KernelName         string             `json:"kernel_name"`
	Arch               string             `json:"arch"`
	OriginalTextSHA256 string             `json:"original_text_sha256"`
	PatchedTextSHA256  string             `json:"patched_text_sha256"`
	BaselineNS         float64            `json:"baseline_ns"`
	FinalNS            float64            `json:"final_ns"`
	Speedup            float64            `json:"speedup"`
	DeltaPct           float64            `json:"delta_pct"`
	Improved           bool               `json:"improved"`
	Evaluations        []EvaluationRecord `json:"evaluations"`
	Simulated          bool               `json:"simulated"`
	ExecutionWitness   string             `json:"execution_witness,omitempty"`
	Timestamp          string             `json:"timestamp"`
	Digest             string             `json:"digest,omitempty"`
	Signature          string             `json:"signature,omitempty"`
	Verified           bool               `json:"verified"`
}

func (r *ClimbReceipt) ComputeDigest() (string, error) {
	clone := *r
	clone.Digest = ""
	clone.Signature = ""
	clone.Verified = false
	raw, err := json.Marshal(clone)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

func (r *ClimbReceipt) Sign(secret []byte) error {
	digest, err := r.ComputeDigest()
	if err != nil {
		return err
	}
	r.Digest = digest
	if len(secret) == 0 {
		secret = []byte(defaultSigningSecret)
	}
	mac := hmac.New(sha256.New, secret)
	mac.Write([]byte(digest))
	r.Signature = "fak-sig:sha256:" + hex.EncodeToString(mac.Sum(nil))
	r.Verified = true
	return nil
}

func (r *ClimbReceipt) Verify(secret []byte) error {
	if r.Schema != ClimbReceiptSchema {
		return fmt.Errorf("sassopt: invalid receipt schema %q, want %q", r.Schema, ClimbReceiptSchema)
	}
	if !r.Simulated && strings.TrimSpace(r.ExecutionWitness) == "" {
		return errors.New("sassopt: non-simulated receipt requires execution witness")
	}
	if r.Digest == "" {
		return errors.New("sassopt: missing receipt digest")
	}
	expected, err := r.ComputeDigest()
	if err != nil {
		return err
	}
	if r.Digest != expected {
		return fmt.Errorf("sassopt: receipt digest mismatch: got %s, want %s", r.Digest, expected)
	}
	if len(secret) == 0 {
		secret = []byte(defaultSigningSecret)
	}
	mac := hmac.New(sha256.New, secret)
	mac.Write([]byte(r.Digest))
	wantSig := "fak-sig:sha256:" + hex.EncodeToString(mac.Sum(nil))
	if !hmac.Equal([]byte(r.Signature), []byte(wantSig)) {
		return errors.New("sassopt: receipt signature mismatch")
	}
	if !r.Verified {
		return errors.New("sassopt: receipt not marked verified")
	}
	return nil
}

type OptimizeRequest struct {
	Cubin            []byte
	KernelName       string
	MicroarchProfile *sassprobe.MicroarchProfile
	ArchProfile      *sassmodel.ArchProfile
	BaseMix          *sassmodel.InstructionMix
	Insns            []InsnMeta
	Config           SearchConfig
	Oracle           Oracle
	Harness          TimingHarness
}

type OptimizeResult struct {
	PatchedCubin []byte
	Improved     bool
	Controls     []sassaudit.ControlWord
	Receipt      ClimbReceipt
}

func ExtractKernelText(cubin []byte, kernelName string) (KernelText, error) {
	if len(cubin) == 0 {
		return KernelText{}, ErrEmptyCubin
	}
	c, err := cubinelf.OpenCubin(bytes.NewReader(cubin), int64(len(cubin)))
	if err != nil {
		return KernelText{}, fmt.Errorf("sassopt: open cubin: %w", err)
	}
	defer c.Close()

	sec, resolvedKernel, err := findKernelTextSection(c.File, kernelName)
	if err != nil {
		return KernelText{}, err
	}
	if sec.Size == 0 || sec.Size%insnWidthBytes != 0 {
		return KernelText{}, fmt.Errorf("%w: section %q size=%d", ErrInvalidTextLength, sec.Name, sec.Size)
	}
	raw, err := c.SectionBytes(sec)
	if err != nil {
		return KernelText{}, fmt.Errorf("sassopt: read %q: %w", sec.Name, err)
	}
	n := len(raw) / insnWidthBytes
	words := make([]InsnWord, n)
	for i := 0; i < n; i++ {
		off := i * insnWidthBytes
		lo := binary.LittleEndian.Uint64(raw[off : off+8])
		hi := binary.LittleEndian.Uint64(raw[off+8 : off+16])
		words[i] = InsnWord{
			Lo:   lo,
			Hi:   hi,
			Ctrl: sassaudit.ParseCtrl(hi),
		}
	}
	sum := sha256.Sum256(raw)
	arch := ""
	if c.SMArch > 0 {
		arch = fmt.Sprintf("sm_%d", c.SMArch)
	}
	return KernelText{
		KernelName:  resolvedKernel,
		SectionName: sec.Name,
		Arch:        arch,
		SMArch:      c.SMArch,
		Offset:      sec.Offset,
		Size:        sec.Size,
		TextSHA256:  hex.EncodeToString(sum[:]),
		Words:       words,
	}, nil
}

func PatchKernelControls(cubin []byte, kernelName string, controls []sassaudit.ControlWord) ([]byte, error) {
	kt, err := ExtractKernelText(cubin, kernelName)
	if err != nil {
		return nil, err
	}
	if len(controls) != len(kt.Words) {
		return nil, fmt.Errorf("%w: got %d, want %d", ErrControlCountMismatch, len(controls), len(kt.Words))
	}
	out := make([]byte, len(cubin))
	copy(out, cubin)
	for i, ctrl := range controls {
		orig := kt.Words[i]
		patchedHi := ctrl.ApplyToUpper(orig.Hi)
		off := int(kt.Offset) + i*insnWidthBytes + 8
		binary.LittleEndian.PutUint64(out[off:off+8], patchedHi)
	}
	return out, nil
}

func VerifyControlOnlyPatch(origCubin, patchedCubin []byte, kernelName string) error {
	if len(origCubin) != len(patchedCubin) {
		return fmt.Errorf("%w: size %d != %d", ErrOpcodeCorrupted, len(patchedCubin), len(origCubin))
	}
	kt, err := ExtractKernelText(origCubin, kernelName)
	if err != nil {
		return err
	}
	start := int(kt.Offset)
	end := start + int(kt.Size)
	if !bytes.Equal(origCubin[:start], patchedCubin[:start]) {
		return fmt.Errorf("%w: bytes before %s modified", ErrOpcodeCorrupted, kt.SectionName)
	}
	if !bytes.Equal(origCubin[end:], patchedCubin[end:]) {
		return fmt.Errorf("%w: bytes after %s modified", ErrOpcodeCorrupted, kt.SectionName)
	}
	for i := 0; i < len(kt.Words); i++ {
		off := start + i*insnWidthBytes
		loOrig := binary.LittleEndian.Uint64(origCubin[off : off+8])
		loNew := binary.LittleEndian.Uint64(patchedCubin[off : off+8])
		if loOrig != loNew {
			return fmt.Errorf("%w: insn %d lower 64 bits changed", ErrOpcodeCorrupted, i)
		}
		hiOrig := binary.LittleEndian.Uint64(origCubin[off+8 : off+16])
		hiNew := binary.LittleEndian.Uint64(patchedCubin[off+8 : off+16])
		if (hiOrig & ctrlLower41Mask) != (hiNew & ctrlLower41Mask) {
			return fmt.Errorf("%w: insn %d opcode bits 64..104 changed", ErrOpcodeCorrupted, i)
		}
	}
	if _, err := cubinelf.ValidateCubinBytes(patchedCubin, kt.KernelName, kt.SMArch); err != nil {
		return fmt.Errorf("%w: ELF validation failed: %v", ErrOpcodeCorrupted, err)
	}
	return nil
}

func BuildInsnMetaFromDisasm(disasm string) ([]InsnMeta, sassmodel.InstructionMix, error) {
	kernels, err := sassaudit.ParseDisasm(disasm)
	if err != nil {
		return nil, sassmodel.InstructionMix{}, fmt.Errorf("sassopt: parse disasm: %w", err)
	}
	if len(kernels) == 0 {
		return nil, sassmodel.InstructionMix{}, errors.New("sassopt: no kernels in disasm")
	}
	mix, err := sassmodel.ParseSASS(disasm)
	if err != nil {
		return nil, sassmodel.InstructionMix{}, err
	}
	k := kernels[0]
	meta := make([]InsnMeta, len(k.Instructions))
	for i, ins := range k.Instructions {
		pipe, async := classifyOpPipe(ins.BaseOp, ins.Modifiers)
		meta[i] = InsnMeta{
			Index:     i,
			BaseOp:    ins.BaseOp,
			RawOpcode: ins.RawOpcode,
			Pipe:      pipe,
			IsAsync:   async,
		}
	}
	return meta, mix, nil
}

func ComputeMinDelayFloors(profile *sassprobe.MicroarchProfile, insns []InsnMeta) []uint8 {
	n := len(insns)
	floors := make([]uint8, n)
	if n == 0 {
		return floors
	}

	pairMin := make(map[string]int)
	opMin := make(map[string]int)
	if profile != nil {
		for _, p := range profile.ALUPairLatencies {
			if p.MinDelayCycles <= 0 {
				continue
			}
			key := strings.ToUpper(strings.TrimSpace(p.Producer)) + "->" + strings.ToUpper(strings.TrimSpace(p.Consumer))
			if cur, ok := pairMin[key]; !ok || p.MinDelayCycles > cur {
				pairMin[key] = p.MinDelayCycles
			}
		}
		for _, pt := range profile.PipeThroughputs {
			if pt.LatencyCycles > 0 {
				op := strings.ToUpper(strings.TrimSpace(pt.Opcode))
				if cur, ok := opMin[op]; !ok || pt.LatencyCycles > cur {
					opMin[op] = pt.LatencyCycles
				}
			}
		}
	}

	consumersOf := make([][]int, n)
	for i, m := range insns {
		for _, dep := range m.DependsOn {
			if dep >= 0 && dep < i {
				consumersOf[dep] = append(consumersOf[dep], i)
			}
		}
	}

	for i, m := range insns {
		floor := int(m.MinDelay)
		if floor < 1 {
			floor = 1
		}
		prod := strings.ToUpper(strings.TrimSpace(m.BaseOp))
		if len(consumersOf[i]) > 0 {
			for _, cIdx := range consumersOf[i] {
				dist := cIdx - i
				cons := strings.ToUpper(strings.TrimSpace(insns[cIdx].BaseOp))
				lat := lookupPairLatency(prod, cons, pairMin, opMin)
				if lat > 0 {
					req := lat - (dist - 1)
					if req > floor {
						floor = req
					}
				}
			}
		} else if i+1 < n {
			cons := strings.ToUpper(strings.TrimSpace(insns[i+1].BaseOp))
			if lat, ok := pairMin[prod+"->"+cons]; ok && lat > floor {
				floor = lat
			}
		}
		if floor > maxStallCycles {
			floor = maxStallCycles
		}
		floors[i] = uint8(floor)
	}
	return floors
}

func ValidateSchedule(baseline, candidate []sassaudit.ControlWord, constraints ScheduleConstraints) error {
	n := len(baseline)
	if len(candidate) != n {
		return fmt.Errorf("%w: length %d != %d", ErrIllegalSchedule, len(candidate), n)
	}
	if n == 0 {
		return fmt.Errorf("%w: empty schedule", ErrIllegalSchedule)
	}

	var active [numBarrierSlots]int
	for i := range active {
		active[i] = -1
	}

	type barrierSpan struct {
		producer int
		slot     uint8
		firstUse int
	}
	origSpans := extractBaselineBarrierSpans(baseline)

	for i, c := range candidate {
		b := baseline[i]
		if c.Stall > maxStallCycles {
			return fmt.Errorf("%w: insn %d stall %d exceeds %d", ErrIllegalSchedule, i, c.Stall, maxStallCycles)
		}
		if i < len(constraints.MinDelayFloors) && c.Stall < constraints.MinDelayFloors[i] {
			return fmt.Errorf("%w: insn %d stall %d below min floor %d", ErrIllegalSchedule, i, c.Stall, constraints.MinDelayFloors[i])
		}
		if c.Reuse != b.Reuse || c.Reserved != b.Reserved {
			return fmt.Errorf("%w: insn %d modified reuse/reserved bits", ErrIllegalSchedule, i)
		}
		if !validBarrierSlot(c.WriteBarrier) {
			return fmt.Errorf("%w: insn %d invalid write barrier %d", ErrIllegalSchedule, i, c.WriteBarrier)
		}
		if !validBarrierSlot(c.ReadBarrier) {
			return fmt.Errorf("%w: insn %d invalid read barrier %d", ErrIllegalSchedule, i, c.ReadBarrier)
		}
		if c.WaitMask > 0x3F {
			return fmt.Errorf("%w: insn %d wait mask 0x%x out of 6-bit range", ErrIllegalSchedule, i, c.WaitMask)
		}

		for slot := uint8(0); slot < numBarrierSlots; slot++ {
			if (c.WaitMask & (1 << slot)) != 0 {
				if active[slot] < 0 {
					return fmt.Errorf("%w: insn %d waits on unproduced barrier slot %d", ErrIllegalSchedule, i, slot)
				}
				active[slot] = -1
			}
		}

		if c.HasWriteBarrier() {
			if active[c.WriteBarrier] >= 0 {
				return fmt.Errorf("%w: insn %d clobbers active write barrier slot %d (produced at %d)", ErrIllegalSchedule, i, c.WriteBarrier, active[c.WriteBarrier])
			}
			active[c.WriteBarrier] = i
		}
		if c.HasReadBarrier() {
			if active[c.ReadBarrier] >= 0 && active[c.ReadBarrier] != i {
				return fmt.Errorf("%w: insn %d clobbers active read barrier slot %d (produced at %d)", ErrIllegalSchedule, i, c.ReadBarrier, active[c.ReadBarrier])
			}
			active[c.ReadBarrier] = i
		}
	}

	for _, sp := range origSpans {
		prod := candidate[sp.producer]
		var slot uint8 = sassaudit.BarrierNone
		if sp.isWrite {
			if !prod.HasWriteBarrier() {
				return fmt.Errorf("%w: insn %d dropped required write barrier (was slot %d)", ErrIllegalSchedule, sp.producer, sp.slot)
			}
			slot = prod.WriteBarrier
		} else {
			if !prod.HasReadBarrier() {
				return fmt.Errorf("%w: insn %d dropped required read barrier (was slot %d)", ErrIllegalSchedule, sp.producer, sp.slot)
			}
			slot = prod.ReadBarrier
		}

		deadline := sp.firstWait
		if deadline >= n {
			deadline = n - 1
		}
		waited := false
		for k := sp.producer + 1; k <= deadline; k++ {
			if (candidate[k].WaitMask & (1 << slot)) != 0 {
				waited = true
				break
			}
		}
		if !waited {
			return fmt.Errorf("%w: barrier produced at insn %d (slot %d) not awaited by insn %d", ErrIllegalSchedule, sp.producer, slot, deadline)
		}
	}

	return nil
}

func EstimateSchedule(arch sassmodel.ArchProfile, baseMix sassmodel.InstructionMix, controls []sassaudit.ControlWord) sassmodel.Prediction {
	mix := baseMix
	if mix.TotalInsns <= 0 {
		mix.TotalInsns = len(controls)
	}
	mix.TotalStallCycles = 0
	mix.WaitBarrierCount = 0
	mix.WriteBarrierCount = 0
	mix.ReadBarrierCount = 0
	mix.YieldCount = 0
	mix.CtrlDecodedCount = len(controls)
	for _, c := range controls {
		mix.TotalStallCycles += int(c.Stall)
		if c.Yield {
			mix.YieldCount++
		}
		if c.HasWriteBarrier() {
			mix.WriteBarrierCount++
		}
		if c.HasReadBarrier() {
			mix.ReadBarrierCount++
		}
		if c.WaitMask != 0 {
			mix.WaitBarrierCount++
		}
	}
	return sassmodel.PredictKernel(arch, mix)
}

func GenerateCandidates(
	baseline []sassaudit.ControlWord,
	current []sassaudit.ControlWord,
	constraints ScheduleConstraints,
	arch sassmodel.ArchProfile,
	baseMix sassmodel.InstructionMix,
	cfg SearchConfig,
) []Candidate {
	n := len(current)
	if n == 0 {
		return nil
	}
	seen := make(map[string]struct{})
	seen[scheduleKey(current)] = struct{}{}
	var out []Candidate

	tryAdd := func(id, desc string, cand []sassaudit.ControlWord) {
		key := scheduleKey(cand)
		if _, dup := seen[key]; dup {
			return
		}
		if err := ValidateSchedule(baseline, cand, constraints); err != nil {
			return
		}
		seen[key] = struct{}{}
		pred := EstimateSchedule(arch, baseMix, cand)
		out = append(out, Candidate{
			ID:              id,
			Description:     desc,
			Controls:        cand,
			PredictedCycles: pred.TotalCycles,
			PredictedDep:    pred.TDep,
		})
	}

	for i := 0; i < n; i++ {
		floor := uint8(1)
		if i < len(constraints.MinDelayFloors) && constraints.MinDelayFloors[i] > floor {
			floor = constraints.MinDelayFloors[i]
		}
		if current[i].Stall > floor {
			c1 := cloneControls(current)
			c1[i].Stall = current[i].Stall - 1
			tryAdd(fmt.Sprintf("stall-dec-i%d-%d", i, c1[i].Stall),
				fmt.Sprintf("insn %d stall %d->%d", i, current[i].Stall, c1[i].Stall), c1)

			if current[i].Stall > floor+1 {
				cFloor := cloneControls(current)
				cFloor[i].Stall = floor
				tryAdd(fmt.Sprintf("stall-floor-i%d-%d", i, floor),
					fmt.Sprintf("insn %d stall %d->%d (floor)", i, current[i].Stall, floor), cFloor)
			}
		}

		if cfg.AllowYieldToggle {
			cy := cloneControls(current)
			cy[i].Yield = !cy[i].Yield
			tryAdd(fmt.Sprintf("yield-i%d-%d", i, cy[i].B109()),
				fmt.Sprintf("insn %d yield %v->%v", i, current[i].Yield, cy[i].Yield), cy)
		}
	}

	allFloor := cloneControls(current)
	changedFloor := false
	for i := 0; i < n; i++ {
		floor := uint8(1)
		if i < len(constraints.MinDelayFloors) && constraints.MinDelayFloors[i] > floor {
			floor = constraints.MinDelayFloors[i]
		}
		if allFloor[i].Stall > floor {
			allFloor[i].Stall = floor
			changedFloor = true
		}
	}
	if changedFloor {
		tryAdd("stall-all-floor", "tighten all stalls to probed min-delay floor", allFloor)
	}

	if cfg.AllowWaitHoist {
		spans := extractBaselineBarrierSpans(current)
		for _, sp := range spans {
			if sp.firstWait > sp.producer+1 {
				prev := sp.firstWait - 1
				if (current[prev].WaitMask & (1 << sp.slot)) == 0 {
					ch := cloneControls(current)
					ch[sp.firstWait].WaitMask &^= (1 << sp.slot)
					ch[prev].WaitMask |= (1 << sp.slot)
					tryAdd(fmt.Sprintf("wait-hoist-s%d-i%d-to-i%d", sp.slot, sp.firstWait, prev),
						fmt.Sprintf("hoist wait slot %d from insn %d to %d", sp.slot, sp.firstWait, prev), ch)
				}
			}
		}
	}

	if cfg.AllowBarrierRemap {
		spans := extractBaselineBarrierSpans(current)
		usedSlots := make(map[uint8]bool)
		for _, sp := range spans {
			usedSlots[sp.slot] = true
		}
		var freeSlot uint8 = sassaudit.BarrierNone
		for s := uint8(0); s < numBarrierSlots; s++ {
			if !usedSlots[s] {
				freeSlot = s
				break
			}
		}
		if freeSlot < numBarrierSlots && len(spans) > 0 {
			sp := spans[0]
			cr := cloneControls(current)
			if sp.isWrite {
				cr[sp.producer].WriteBarrier = freeSlot
			} else {
				cr[sp.producer].ReadBarrier = freeSlot
			}
			for k := sp.producer + 1; k < n; k++ {
				if (cr[k].WaitMask & (1 << sp.slot)) != 0 {
					cr[k].WaitMask &^= (1 << sp.slot)
					cr[k].WaitMask |= (1 << freeSlot)
				}
			}
			tryAdd(fmt.Sprintf("barrier-remap-p%d-s%d-to-s%d", sp.producer, sp.slot, freeSlot),
				fmt.Sprintf("remap producer %d barrier slot %d->%d", sp.producer, sp.slot, freeSlot), cr)
		}
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].PredictedCycles != out[j].PredictedCycles {
			return out[i].PredictedCycles < out[j].PredictedCycles
		}
		if out[i].PredictedDep != out[j].PredictedDep {
			return out[i].PredictedDep < out[j].PredictedDep
		}
		return out[i].ID < out[j].ID
	})

	if cfg.MaxCandidatesStep > 0 && len(out) > cfg.MaxCandidatesStep {
		out = out[:cfg.MaxCandidatesStep]
	}
	return out
}

func RunABBA(ctx context.Context, harness TimingHarness, baselineCubin, candidateCubin []byte, kernelName string, rounds int) (ABBAResult, error) {
	if harness == nil {
		return ABBAResult{}, ErrNilHarness
	}
	if rounds <= 0 {
		rounds = 3
	}
	res := ABBAResult{
		Rounds: make([]ABBARound, 0, rounds),
	}
	aSamples := make([]float64, 0, rounds*2)
	bSamples := make([]float64, 0, rounds*2)
	betterRounds := 0

	for r := 0; r < rounds; r++ {
		if err := ctx.Err(); err != nil {
			return ABBAResult{}, err
		}
		a1, err := harness.Measure(ctx, baselineCubin, kernelName)
		if err != nil {
			return ABBAResult{}, fmt.Errorf("sassopt: abba round %d A1: %w", r+1, err)
		}
		b1, err := harness.Measure(ctx, candidateCubin, kernelName)
		if err != nil {
			return ABBAResult{}, fmt.Errorf("sassopt: abba round %d B1: %w", r+1, err)
		}
		b2, err := harness.Measure(ctx, candidateCubin, kernelName)
		if err != nil {
			return ABBAResult{}, fmt.Errorf("sassopt: abba round %d B2: %w", r+1, err)
		}
		a2, err := harness.Measure(ctx, baselineCubin, kernelName)
		if err != nil {
			return ABBAResult{}, fmt.Errorf("sassopt: abba round %d A2: %w", r+1, err)
		}
		if a1.DurationNS <= 0 || b1.DurationNS <= 0 || b2.DurationNS <= 0 || a2.DurationNS <= 0 {
			return ABBAResult{}, fmt.Errorf("sassopt: non-positive timing sample in ABBA round %d", r+1)
		}
		res.Rounds = append(res.Rounds, ABBARound{
			Round: r + 1,
			A1NS:  a1.DurationNS,
			B1NS:  b1.DurationNS,
			B2NS:  b2.DurationNS,
			A2NS:  a2.DurationNS,
		})
		aSamples = append(aSamples, a1.DurationNS, a2.DurationNS)
		bSamples = append(bSamples, b1.DurationNS, b2.DurationNS)
		if (b1.DurationNS + b2.DurationNS) < (a1.DurationNS + a2.DurationNS) {
			betterRounds++
		}
	}

	res.BaselineNS = medianFloat64(aSamples)
	res.CandidateNS = medianFloat64(bSamples)
	if res.CandidateNS > 0 {
		res.Speedup = res.BaselineNS / res.CandidateNS
	}
	if res.BaselineNS > 0 {
		res.DeltaPct = ((res.BaselineNS - res.CandidateNS) / res.BaselineNS) * 100.0
	}
	res.Consistent = betterRounds*2 > rounds
	return res, nil
}

func Optimize(ctx context.Context, req OptimizeRequest) (OptimizeResult, error) {
	if req.Oracle == nil {
		return OptimizeResult{}, ErrNilOracle
	}
	if req.Harness == nil {
		return OptimizeResult{}, ErrNilHarness
	}
	kt, err := ExtractKernelText(req.Cubin, req.KernelName)
	if err != nil {
		return OptimizeResult{}, err
	}

	cfg := normalizeSearchConfig(req.Config)
	archProfile, err := resolveArchProfile(req, kt)
	if err != nil {
		return OptimizeResult{}, err
	}

	insns := req.Insns
	if len(insns) == 0 {
		insns = make([]InsnMeta, len(kt.Words))
		for i := range insns {
			insns[i] = InsnMeta{Index: i, MinDelay: 1}
		}
	}
	if len(insns) != len(kt.Words) {
		return OptimizeResult{}, fmt.Errorf("%w: insn meta %d != kernel insns %d", ErrControlCountMismatch, len(insns), len(kt.Words))
	}

	constraints := ScheduleConstraints{
		MinDelayFloors: ComputeMinDelayFloors(req.MicroarchProfile, insns),
		Insns:          insns,
	}

	baseMix := sassmodel.InstructionMix{
		KernelName: kt.KernelName,
		Arch:       archProfile.Arch,
		TotalInsns: len(kt.Words),
	}
	if req.BaseMix != nil {
		baseMix = *req.BaseMix
		if baseMix.TotalInsns <= 0 {
			baseMix.TotalInsns = len(kt.Words)
		}
	}

	origControls := kt.Controls()
	bestControls := cloneControls(origControls)
	bestCubin := make([]byte, len(req.Cubin))
	copy(bestCubin, req.Cubin)

	baseSample, err := req.Harness.Measure(ctx, bestCubin, kt.KernelName)
	if err != nil {
		return OptimizeResult{}, fmt.Errorf("sassopt: baseline measure: %w", err)
	}
	if baseSample.DurationNS <= 0 {
		return OptimizeResult{}, errors.New("sassopt: baseline timing must be positive")
	}

	baselineNS := baseSample.DurationNS
	currentNS := baselineNS
	improved := false
	evalCount := 0
	var evals []EvaluationRecord

	for round := 1; round <= cfg.MaxRounds && evalCount < cfg.MaxEvaluations; round++ {
		if err := ctx.Err(); err != nil {
			return OptimizeResult{}, err
		}
		cands := GenerateCandidates(origControls, bestControls, constraints, archProfile, baseMix, cfg)
		if len(cands) == 0 {
			break
		}

		roundImproved := false
		for _, cand := range cands {
			if evalCount >= cfg.MaxEvaluations {
				break
			}
			evalCount++
			rec := EvaluationRecord{
				Round:           round,
				CandidateID:     cand.ID,
				Description:     cand.Description,
				PredictedCycles: cand.PredictedCycles,
			}

			if err := ValidateSchedule(origControls, cand.Controls, constraints); err != nil {
				rec.Outcome = OutcomeRejectedIllegal
				rec.RolledBack = true
				rec.Reason = err.Error()
				evals = append(evals, rec)
				continue
			}

			candCubin, err := PatchKernelControls(req.Cubin, kt.KernelName, cand.Controls)
			if err != nil {
				rec.Outcome = OutcomeRejectedError
				rec.RolledBack = true
				rec.Reason = err.Error()
				evals = append(evals, rec)
				continue
			}
			if err := VerifyControlOnlyPatch(req.Cubin, candCubin, kt.KernelName); err != nil {
				rec.Outcome = OutcomeRejectedError
				rec.RolledBack = true
				rec.Reason = err.Error()
				evals = append(evals, rec)
				continue
			}

			oracleRes, err := req.Oracle.Verify(ctx, req.Cubin, candCubin, kt.KernelName)
			rec.Oracle = oracleRes
			if err != nil {
				rec.Outcome = OutcomeRejectedOracle
				rec.RolledBack = true
				rec.Reason = err.Error()
				evals = append(evals, rec)
				continue
			}
			if !oracleRes.BitExact || oracleRes.VectorsChecked <= 0 {
				rec.Outcome = OutcomeRejectedOracle
				rec.RolledBack = true
				if oracleRes.Reason != "" {
					rec.Reason = oracleRes.Reason
				} else {
					rec.Reason = fmt.Sprintf("bit mismatch at vector %d (expected=0x%x actual=0x%x)",
						oracleRes.FirstMismatchIndex, oracleRes.ExpectedBits, oracleRes.ActualBits)
				}
				evals = append(evals, rec)
				continue
			}

			abba, err := RunABBA(ctx, req.Harness, bestCubin, candCubin, kt.KernelName, cfg.ABBARounds)
			if err != nil {
				rec.Outcome = OutcomeRejectedError
				rec.RolledBack = true
				rec.Reason = err.Error()
				evals = append(evals, rec)
				continue
			}
			rec.ABBA = &abba
			if !abba.Consistent {
				rec.Outcome = OutcomeRejectedNoisy
				rec.RolledBack = true
				rec.Reason = "ABBA rounds inconsistent"
				evals = append(evals, rec)
				continue
			}
			if abba.Speedup < cfg.MinSpeedupRatio {
				rec.Outcome = OutcomeRejectedNoGain
				rec.RolledBack = true
				rec.Reason = fmt.Sprintf("speedup %.4fx below threshold %.4fx", abba.Speedup, cfg.MinSpeedupRatio)
				evals = append(evals, rec)
				continue
			}

			rec.Outcome = OutcomeKept
			rec.RolledBack = false
			evals = append(evals, rec)
			bestControls = cloneControls(cand.Controls)
			bestCubin = candCubin
			currentNS = abba.CandidateNS
			improved = true
			roundImproved = true
			break
		}
		if !roundImproved {
			break
		}
	}

	patchedKT, err := ExtractKernelText(bestCubin, kt.KernelName)
	if err != nil {
		return OptimizeResult{}, err
	}
	totalSpeedup := 1.0
	totalDeltaPct := 0.0
	if currentNS > 0 && baselineNS > 0 {
		totalSpeedup = baselineNS / currentNS
		totalDeltaPct = ((baselineNS - currentNS) / baselineNS) * 100.0
	}
	witness := cfg.ExecutionWitness
	if witness == "" && !cfg.Simulated {
		witness = baseSample.Witness
	}

	receipt := ClimbReceipt{
		Schema:             ClimbReceiptSchema,
		KernelName:         kt.KernelName,
		Arch:               archProfile.Arch,
		OriginalTextSHA256: kt.TextSHA256,
		PatchedTextSHA256:  patchedKT.TextSHA256,
		BaselineNS:         baselineNS,
		FinalNS:            currentNS,
		Speedup:            totalSpeedup,
		DeltaPct:           totalDeltaPct,
		Improved:           improved,
		Evaluations:        evals,
		Simulated:          cfg.Simulated,
		ExecutionWitness:   witness,
		Timestamp:          time.Now().UTC().Format(time.RFC3339),
	}
	if err := receipt.Sign(cfg.SigningSecret); err != nil {
		return OptimizeResult{}, fmt.Errorf("sassopt: sign climb receipt: %w", err)
	}

	return OptimizeResult{
		PatchedCubin: bestCubin,
		Improved:     improved,
		Controls:     bestControls,
		Receipt:      receipt,
	}, nil
}

type ModelTimingHarness struct {
	Arch       sassmodel.ArchProfile
	BaseMix    sassmodel.InstructionMix
	KernelName string
}

func (h *ModelTimingHarness) Measure(ctx context.Context, cubin []byte, kernelName string) (TimingSample, error) {
	if err := ctx.Err(); err != nil {
		return TimingSample{}, err
	}
	name := kernelName
	if name == "" {
		name = h.KernelName
	}
	kt, err := ExtractKernelText(cubin, name)
	if err != nil {
		return TimingSample{}, err
	}
	pred := EstimateSchedule(h.Arch, h.BaseMix, kt.Controls())
	ns := pred.TotalNS
	if ns <= 0 {
		ns = 1.0
	}
	return TimingSample{
		DurationNS: ns,
		Witness:    "sassmodel-analytical",
	}, nil
}

func findKernelTextSection(ef *elf.File, kernelName string) (*elf.Section, string, error) {
	const prefix = ".text."
	var matched *elf.Section
	if kernelName != "" {
		want := prefix + kernelName
		for _, s := range ef.Sections {
			if s.Name == want && s.Type != elf.SHT_NULL {
				matched = s
				break
			}
		}
	} else {
		for _, s := range ef.Sections {
			if strings.HasPrefix(s.Name, prefix) && s.Type != elf.SHT_NULL {
				if matched != nil {
					return nil, "", fmt.Errorf("%w: multiple .text.* sections require explicit kernelName", ErrNoKernelSection)
				}
				matched = s
			}
		}
	}
	if matched == nil {
		return nil, "", fmt.Errorf("%w: kernel=%q", ErrNoKernelSection, kernelName)
	}
	return matched, strings.TrimPrefix(matched.Name, prefix), nil
}

func resolveArchProfile(req OptimizeRequest, kt KernelText) (sassmodel.ArchProfile, error) {
	if req.ArchProfile != nil {
		return *req.ArchProfile, nil
	}
	if req.MicroarchProfile != nil {
		return sassmodel.FromMicroarchProfile(req.MicroarchProfile)
	}
	arch := kt.Arch
	if arch == "" {
		arch = "sm_120"
	}
	return sassmodel.LookupArchProfile(arch)
}

func normalizeSearchConfig(cfg SearchConfig) SearchConfig {
	def := DefaultSearchConfig()
	if cfg.MaxRounds <= 0 {
		cfg.MaxRounds = def.MaxRounds
	}
	if cfg.MaxEvaluations <= 0 {
		cfg.MaxEvaluations = def.MaxEvaluations
	}
	if cfg.MaxCandidatesStep <= 0 {
		cfg.MaxCandidatesStep = def.MaxCandidatesStep
	}
	if cfg.ABBARounds <= 0 {
		cfg.ABBARounds = def.ABBARounds
	}
	if cfg.MinSpeedupRatio <= 1.0 || math.IsNaN(cfg.MinSpeedupRatio) {
		cfg.MinSpeedupRatio = def.MinSpeedupRatio
	}
	return cfg
}

type barrierSpanInfo struct {
	producer  int
	slot      uint8
	isWrite   bool
	firstWait int
}

func extractBaselineBarrierSpans(controls []sassaudit.ControlWord) []barrierSpanInfo {
	var spans []barrierSpanInfo
	n := len(controls)
	for i, c := range controls {
		if c.HasWriteBarrier() {
			if w := findFirstWait(controls, i+1, c.WriteBarrier); w >= 0 {
				spans = append(spans, barrierSpanInfo{
					producer:  i,
					slot:      c.WriteBarrier,
					isWrite:   true,
					firstWait: w,
				})
			}
		}
		if c.HasReadBarrier() {
			if w := findFirstWait(controls, i+1, c.ReadBarrier); w >= 0 {
				spans = append(spans, barrierSpanInfo{
					producer:  i,
					slot:      c.ReadBarrier,
					isWrite:   false,
					firstWait: w,
				})
			}
		}
	}
	_ = n
	return spans
}

func findFirstWait(controls []sassaudit.ControlWord, start int, slot uint8) int {
	bit := uint8(1) << slot
	for k := start; k < len(controls); k++ {
		if (controls[k].WaitMask & bit) != 0 {
			return k
		}
	}
	return -1
}

func validBarrierSlot(slot uint8) bool {
	return slot < numBarrierSlots || slot == sassaudit.BarrierNone
}

func lookupPairLatency(prod, cons string, pairMin, opMin map[string]int) int {
	if lat, ok := pairMin[prod+"->"+cons]; ok {
		return lat
	}
	if lat, ok := opMin[prod]; ok {
		return lat
	}
	return 0
}

func classifyOpPipe(baseOp string, mods []string) (sassmodel.PipeClass, bool) {
	op := strings.ToUpper(strings.TrimSpace(baseOp))
	switch op {
	case "LDG":
		return sassmodel.PipeLDG, true
	case "STG":
		return sassmodel.PipeSTG, true
	case "LDS":
		return sassmodel.PipeLDS, true
	case "STS":
		return sassmodel.PipeSTS, true
	case "LDL":
		return sassmodel.PipeLDL, true
	case "STL":
		return sassmodel.PipeSTL, true
	case "MUFU":
		return sassmodel.PipeSFU, true
	case "HMMA":
		return sassmodel.PipeHMMA, true
	case "GMMA", "WGMMA":
		return sassmodel.PipeGMMA, true
	case "UTCOMMA", "TCGEN05", "UMMA":
		return sassmodel.PipeTCGen05, true
	case "HFMA2":
		return sassmodel.PipeHFMA2, false
	case "FFMA", "FADD", "FMUL", "FSETP":
		return sassmodel.PipeFP32, false
	case "I2F", "I2FP":
		for _, m := range mods {
			if strings.EqualFold(m, "U64") || strings.EqualFold(m, "S64") || strings.EqualFold(m, "F64") {
				return sassmodel.PipeI2FU64, false
			}
		}
		return sassmodel.PipeINT32, false
	case "DFMA", "DADD", "DMUL":
		return sassmodel.PipeFP64, false
	default:
		return sassmodel.PipeINT32, false
	}
}

func cloneControls(in []sassaudit.ControlWord) []sassaudit.ControlWord {
	out := make([]sassaudit.ControlWord, len(in))
	copy(out, in)
	return out
}

func scheduleKey(controls []sassaudit.ControlWord) string {
	var b strings.Builder
	b.Grow(len(controls) * 8)
	for _, c := range controls {
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], c.EncodeUpper())
		b.Write(buf[:])
	}
	return b.String()
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]float64, len(vals))
	copy(cp, vals)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}
