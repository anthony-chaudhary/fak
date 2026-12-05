package model

import (
	"math"
	"os"

	"github.com/anthony-chaudhary/fak/internal/guideddecode"
)

type LogitBias map[int]float64

const LogitBiasClamp = 100.0

type LogitMask interface {
	MaskLogits(history []int, logits []float32)
}

type DecodeConstraint struct {
	Bias LogitBias
	Mask LogitMask
}

func GuidedDecodeEnabled() bool {
	return os.Getenv("FAK_NATIVE_GUIDED_DECODE") == "1"
}

func (c *DecodeConstraint) maskActive() bool {
	return c != nil && c.Mask != nil && GuidedDecodeEnabled()
}

func (c *DecodeConstraint) Active() bool {
	if c == nil {
		return false
	}
	return len(c.Bias) > 0 || c.maskActive()
}

func sampleConstrained(history []int, logits []float32, c *DecodeConstraint) int {
	if !c.Active() {
		return argmaxF32(logits) // bit-exact-off: identical to Session.Generate
	}
	eff := append([]float32(nil), logits...)
	if c.maskActive() {
		c.Mask.MaskLogits(history, eff)
	}
	for tok, bias := range c.Bias {
		if tok < 0 || tok >= len(eff) {
			continue // out-of-vocab bias entries are ignored, not an error
		}
		if bias > LogitBiasClamp {
			bias = LogitBiasClamp
		} else if bias < -LogitBiasClamp {
			bias = -LogitBiasClamp
		}
		eff[tok] += float32(bias)
	}
	return argmaxF32(eff)
}

func (s *Session) GenerateConstrained(prompt []int, n int, c *DecodeConstraint) []int {
	logits := s.Prefill(prompt)
	out := make([]int, 0, n)
	for i := 0; i < n; i++ {
		next := sampleConstrained(out, logits, c)
		out = append(out, next)
		if s.M.Cfg.IsEOS(next) {
			break
		}
		logits = s.Step(next)
	}
	return out
}

func (bs *BatchSession) GenerateBatchConstrained(prompts [][]int, n int, constraints []*DecodeConstraint) [][]int {
	logits := bs.PrefillEach(prompts)
	return bs.generateBatchDecode(logits, n, func(b int, prior []int, laneLogits []float32) int {
		return sampleConstrained(prior, laneLogits, constraintForLane(constraints, b))
	})
}

func constraintForLane(constraints []*DecodeConstraint, lane int) *DecodeConstraint {
	if lane < len(constraints) {
		return constraints[lane]
	}
	return nil
}

type AllowedSetMask map[int]bool

func (m AllowedSetMask) MaskLogits(_ []int, logits []float32) {
	neg := float32(math.Inf(-1))
	for i := range logits {
		if !m[i] {
			logits[i] = neg
		}
	}
}

type StepMask struct {
	PerStep []map[int]bool
}

func (m *StepMask) MaskLogits(history []int, logits []float32) {
	step := len(history)
	if step >= len(m.PerStep) {
		return // constraint terminated: no mask
	}
	allowed := m.PerStep[step]
	if allowed == nil {
		return // this step is unconstrained
	}
	neg := float32(math.Inf(-1))
	for i := range logits {
		if !allowed[i] {
			logits[i] = neg
		}
	}
}

type GuidedByteMask struct {
	// Schema is the declared tool-name set the envelope FSM constrains to.
	Schema     guideddecode.ToolSchema
	TokenBytes func(id int) []byte
}

func (m *GuidedByteMask) MaskLogits(history []int, logits []float32) {
	if m == nil || m.TokenBytes == nil {
		return
	}
	if marker := os.Getenv("FAK_MODEL_REASONING_MARKER"); marker != "" {
		if len(history) == 0 {
			return
		}
		tokStrs := make([]string, len(history))
		for i, id := range history {
			tokStrs[i] = string(m.TokenBytes(id))
		}
		active := guideddecode.MaskActiveByToken(tokStrs, marker, guideddecode.InactiveUntilMarker)
		if len(active) == 0 || !active[len(active)-1] {
			return
		}
	}
	prefix := m.decodePrefix(history)
	allowed := guideddecode.AllowedNextBytes(prefix, m.Schema)
	if allowed == nil {
		return // UNCONSTRAINED: skeleton consumed, no token constraint this step
	}
	if len(allowed) == 0 {
		return // DEAD END: decline rather than emit an all -inf vector (unreachable under correct masking)
	}
	neg := float32(math.Inf(-1))
	for id := range logits {
		if !m.tokenAdmissible(prefix, allowed, m.TokenBytes(id)) {
			logits[id] = neg
		}
	}
}

func (m *GuidedByteMask) decodePrefix(history []int) []byte {
	var prefix []byte
	for _, id := range history {
		prefix = append(prefix, m.TokenBytes(id)...)
	}
	return prefix
}

func (m *GuidedByteMask) tokenAdmissible(prefix []byte, first map[byte]bool, tb []byte) bool {
	if len(tb) == 0 {
		return false
	}
	buf := make([]byte, 0, len(prefix)+len(tb))
	buf = append(buf, prefix...)
	allowed := first
	for i, b := range tb {
		if allowed == nil {
			return true // unconstrained from here: remaining bytes are free
		}
		if !allowed[b] {
			return false // diverges (also covers a dead-end empty set: no byte matches)
		}
		buf = append(buf, b)
		if i < len(tb)-1 {
			allowed = guideddecode.AllowedNextBytes(buf, m.Schema)
		}
	}
	return true
}
