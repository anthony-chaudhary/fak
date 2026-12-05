package model

import (
	"errors"
	"fmt"
)

var ErrV41SpecDecodeUnqualified = errors.New("model: DeepSeek V4.1 Flash speculative decode is not admitted; static layout/length gate failed")

var ErrV41SpecDecodeAnchorCorruption = errors.New("model: DeepSeek V4.1 Flash spec-decode layout places a non-anchor token first")

var ErrV41SpecDecodeHostMirrorMismatch = errors.New("model: DeepSeek V4.1 Flash spec-decode host mirror disagrees with the device scatter width")

type V41SpecDecodeLayout int

const (
	// Invalid is the zero value: no admitted layout, so an unset Layout must not engage spec-decode.
	V41SpecDecodeLayoutInvalid V41SpecDecodeLayout = iota
	V41SpecDecodeLayoutBonus1N
	V41SpecDecodeLayoutAnchorFirst
)

type V41SpecDecodeConfig struct {
	// Enabled requests speculative decode; false keeps the base text path byte-for-byte unchanged.
	Enabled bool
	// DraftLen is the number N of drafted tokens in the bonus 1+N layout, admitted only in 1..32.
	DraftLen int
	// Layout is the draft/verify token layout; an Enabled config must declare V41SpecDecodeLayoutBonus1N.
	Layout     V41SpecDecodeLayout
	RequestKey V41SpecDecodeRequestKey
}

const (
	V41SpecDecodeMinDraftLen = 1
	V41SpecDecodeMaxDraftLen = 32
)

func (c V41SpecDecodeConfig) Validate() error {
	if !c.Enabled {
		return nil
	}
	if c.Layout != V41SpecDecodeLayoutBonus1N {
		return fmt.Errorf("%w: layout=%d is not the anchored bonus 1+N layout", ErrV41SpecDecodeAnchorCorruption, c.Layout)
	}
	if c.DraftLen < V41SpecDecodeMinDraftLen || c.DraftLen > V41SpecDecodeMaxDraftLen {
		return fmt.Errorf("%w: DraftLen=%d is outside [%d,%d]", ErrV41SpecDecodeUnqualified, c.DraftLen, V41SpecDecodeMinDraftLen, V41SpecDecodeMaxDraftLen)
	}
	return nil
}

func (c Config) RefuseDeepSeekV41SpecDecodeUnqualified(sc V41SpecDecodeConfig) error {
	if !c.IsDeepSeekV41() || !sc.Enabled {
		return nil
	}
	return sc.Validate()
}

func v41SpecDecodeOracleFromLogits(rows [][]float64) []int {
	out := make([]int, 0, len(rows))
	for _, row := range rows {
		if len(row) == 0 {
			continue
		}
		best := 0
		bestVal := row[0]
		for i := 1; i < len(row); i++ {
			if row[i] > bestVal {
				bestVal = row[i]
				best = i
			}
		}
		out = append(out, best)
	}
	return out
}

func v41SpecDecodeAcceptedUnderBonus1N(anchor int, draft []int, accept []bool, base []int) []int {
	out := []int{anchor}
	for i, tok := range draft {
		if i >= len(accept) || !accept[i] {
			return out
		}
		out = append(out, tok)
	}
	if len(draft)+1 < len(base) {
		out = append(out, base[len(draft)+1])
	}
	return out
}

func v41SpecDecodeLayoutIsBonus1N(layout V41SpecDecodeLayout) bool {
	return layout == V41SpecDecodeLayoutBonus1N
}

type V41SpecDecodeStepInput struct {
	// DraftLen is the declared per-step draft depth: the requested width before the batch narrows it.
	DraftLen     int
	Shape        SpeculativeShape
	MixedPrefill bool
	// MaxWidth caps the width for this step; non-positive means "no additional cap".
	MaxWidth int
}

func v41SpecDecodeVerifyWidth(in V41SpecDecodeStepInput) int {
	width := in.DraftLen
	if width <= 0 {
		return 0
	}
	if in.MixedPrefill {
		if mixed := v41SpecDecodeMixedDecodeWidth(in.Shape); mixed < width {
			width = mixed
		}
	} else if perSeq := v41SpecDecodePerSequenceWidth(in.Shape); perSeq > 0 && perSeq < width {
		width = perSeq
	}
	if in.MaxWidth > 0 && in.MaxWidth < width {
		width = in.MaxWidth
	}
	if width < 0 {
		return 0
	}
	return width
}

func v41SpecDecodePerSequenceWidth(shape SpeculativeShape) int {
	if len(shape.TokensPerSeq) > 0 {
		width := 0
		for _, n := range shape.TokensPerSeq {
			if n > width {
				width = n
			}
		}
		return width
	}
	return shape.MaxTokensPerSeq
}

func v41SpecDecodeMixedDecodeWidth(shape SpeculativeShape) int {
	decode := shape.DecodeTokens()
	if decode <= 0 {
		return v41SpecDecodePerSequenceWidth(shape)
	}
	mixed := decode
	if shape.NumSequences > 1 {
		mixed = decode / shape.NumSequences
	}
	if perSeq := v41SpecDecodePerSequenceWidth(shape); perSeq > 0 && mixed > perSeq {
		mixed = perSeq
	}
	return mixed
}

func V41SpecDecodeWidthLadder(maxWidth int) []int {
	if maxWidth <= 0 {
		return nil
	}
	var ladder []int
	for p := 2; p-1 <= maxWidth; p <<= 1 {
		ladder = append(ladder, p-1)
	}
	if len(ladder) == 0 || ladder[len(ladder)-1] != maxWidth {
		ladder = append(ladder, maxWidth)
	}
	return ladder
}

func V41SpecDecodeSelectLadderRung(ladder []int, remainingBudget int) int {
	if remainingBudget <= 0 {
		return 0
	}
	best := 0
	for _, rung := range ladder {
		if rung > 0 && rung <= remainingBudget && rung > best {
			best = rung
		}
	}
	return best
}

func V41SpecDecodeVerifyWidthWithLadder(in V41SpecDecodeStepInput, maxLadderWidth, remainingBudget int) int {
	width := v41SpecDecodeVerifyWidth(in)
	if width <= 0 {
		return 0
	}
	if remainingBudget > 0 && remainingBudget < width {
		width = remainingBudget
	}
	if maxLadderWidth <= 0 {
		maxLadderWidth = in.DraftLen
	}
	return V41SpecDecodeSelectLadderRung(V41SpecDecodeWidthLadder(maxLadderWidth), width)
}

type V41SpecDecodeHostMirror struct {
	proposals []int
	committed int
}

func NewV41SpecDecodeHostMirror(proposals []int) *V41SpecDecodeHostMirror {
	return &V41SpecDecodeHostMirror{proposals: append([]int(nil), proposals...)}
}

// Proposals returns a copy of the mirrored proposals.
func (m *V41SpecDecodeHostMirror) Proposals() []int {
	if m == nil {
		return nil
	}
	return append([]int(nil), m.proposals...)
}

// Committed is the width the mirror currently agrees the device holds.
func (m *V41SpecDecodeHostMirror) Committed() int {
	if m == nil {
		return 0
	}
	return m.committed
}

func (m *V41SpecDecodeHostMirror) TrimTo(width int) ([]int, error) {
	if m == nil {
		return nil, fmt.Errorf("%w: host mirror is nil", ErrV41SpecDecodeHostMirrorMismatch)
	}
	if width < m.committed || width > len(m.proposals) {
		return nil, fmt.Errorf("%w: trim to %d outside [%d,%d]", ErrV41SpecDecodeHostMirrorMismatch, width, m.committed, len(m.proposals))
	}
	dropStart := m.committed
	m.committed = width
	if dropStart >= width {
		return nil, nil
	}
	dropped := append([]int(nil), m.proposals[dropStart:width]...)
	return dropped, nil
}

func V41SpecDecodeMirrorTrimForStep(proposals []int, verifyWidth, accepted int) (mirror *V41SpecDecodeHostMirror, dropped []int, err error) {
	if verifyWidth < 0 || accepted < 0 || accepted > verifyWidth {
		return nil, nil, fmt.Errorf("%w: accepted %d of verify width %d", ErrV41SpecDecodeHostMirrorMismatch, accepted, verifyWidth)
	}
	if verifyWidth > len(proposals) {
		return nil, nil, fmt.Errorf("%w: verify width %d exceeds %d mirrored proposals", ErrV41SpecDecodeHostMirrorMismatch, verifyWidth, len(proposals))
	}
	mirror = NewV41SpecDecodeHostMirror(proposals)
	if _, err = mirror.TrimTo(accepted); err != nil {
		return nil, nil, err
	}
	dropped = append([]int(nil), proposals[accepted:verifyWidth]...)
	return mirror, dropped, nil
}

type V41SpecDecodeDoneReason int

const (
	// NotDone is the zero value: the context is live and carries forward.
	V41SpecDecodeNotDone V41SpecDecodeDoneReason = iota
	// DoneCap: the length cap was reached.
	V41SpecDecodeDoneCap
	// DoneEOS: the stop token was committed. It outranks the cap.
	V41SpecDecodeDoneEOS
)

// String renders the reason for receipts.
func (r V41SpecDecodeDoneReason) String() string {
	switch r {
	case V41SpecDecodeDoneCap:
		return "length-cap"
	case V41SpecDecodeDoneEOS:
		return "eos"
	default:
		return "not-done"
	}
}

type V41SpecDecodeCarry struct {
	pending    []int
	doneReason V41SpecDecodeDoneReason
}

// V41SpecDecodeCarryInput is the pure per-step input to the carry decision.
type V41SpecDecodeCarryInput struct {
	// Drafted is the full draft this step drafted.
	Drafted []int
	// VerifyWidth is how many of Drafted this step verified; the unverified tail is what carries.
	VerifyWidth int
	// Emitted is how many tokens this step committed to the sequence.
	Emitted int
	// LengthCap is the maximum sequence length; reaching it marks the context done (DoneCap).
	LengthCap int
	// EmittedTotal is the sequence's committed length AFTER this step, compared against LengthCap.
	EmittedTotal int
	// StopEnabled / StopToken configure the stop token.
	StopEnabled bool
	StopToken   int
	// CommittedStop is true when this step committed the stop token; EOS outranks the cap.
	CommittedStop bool
}

func (c *V41SpecDecodeCarry) Step(in V41SpecDecodeCarryInput) V41SpecDecodeCarry {
	incoming := c.pending
	done := V41SpecDecodeNotDone
	switch {
	case in.CommittedStop && in.StopEnabled:
		done = V41SpecDecodeDoneEOS
	case in.LengthCap > 0 && in.EmittedTotal >= in.LengthCap:
		done = V41SpecDecodeDoneCap
	}
	if done != V41SpecDecodeNotDone {
		// A done context clears the carry: no stale proposals outlive the sequence.
		return V41SpecDecodeCarry{doneReason: done}
	}

	width := in.VerifyWidth
	if width < 0 {
		width = 0
	}
	if width > len(in.Drafted) {
		width = len(in.Drafted)
	}
	tail := in.Drafted[width:]
	carryStart := 0
	if len(incoming) > width {
		// incoming[width:] is still at the head of the tail and must not be re-carried.
		carryStart = len(incoming) - width
	}
	if carryStart > len(tail) {
		carryStart = len(tail)
	}
	next := append([]int(nil), tail[carryStart:]...)
	return V41SpecDecodeCarry{pending: next}
}

// Pending returns a copy of the drafts carrying forward.
func (c *V41SpecDecodeCarry) Pending() []int {
	if c == nil {
		return nil
	}
	return append([]int(nil), c.pending...)
}

func (c *V41SpecDecodeCarry) Done() (bool, V41SpecDecodeDoneReason) {
	if c == nil {
		return false, V41SpecDecodeNotDone
	}
	return c.doneReason != V41SpecDecodeNotDone, c.doneReason
}

type V41SpecDecodeRequestKey uint64

func V41SpecDecodeKeyFromRequest(requestID string) V41SpecDecodeRequestKey {
	return V41SpecDecodeRequestKey(HashRequestID(requestID))
}

func (k V41SpecDecodeRequestKey) Keyed() bool {
	return k != 0
}

func V41SpecDecodeAcceptCoin(key V41SpecDecodeRequestKey, step int) (float32, bool) {
	if !key.Keyed() {
		return 0, false
	}
	return KeyedUniform(uint64(key), DomainAcceptCoin, step), true
}

func V41SpecDecodeBonusCoin(key V41SpecDecodeRequestKey, step int) (float32, bool) {
	if !key.Keyed() {
		return 0, false
	}
	return KeyedUniform(uint64(key), DomainBonusToken, step), true
}

func V41SpecDecodeKeyedAccept(key V41SpecDecodeRequestKey, draft []int, alpha []float32) ([]bool, bool) {
	if !key.Keyed() {
		return nil, false
	}
	accept := make([]bool, len(draft))
	for i := range draft {
		coin, ok := V41SpecDecodeAcceptCoin(key, i)
		if !ok {
			return nil, false
		}
		if i >= len(alpha) {
			// No acceptance probability for this position: fail closed as a rejection.
			accept[i] = false
			continue
		}
		accept[i] = coin <= alpha[i]
	}
	return accept, true
}

func V41SpecDecodeKeyedAcceptedPrefix(key V41SpecDecodeRequestKey, anchor int, draft []int, alpha []float32, base []int) ([]int, bool) {
	accept, ok := V41SpecDecodeKeyedAccept(key, draft, alpha)
	if !ok {
		return nil, false
	}
	return v41SpecDecodeAcceptedUnderBonus1N(anchor, draft, accept, base), true
}

type V41SpecDecodeKeyedCapability interface {
	KeyFromRequest(requestID string) V41SpecDecodeRequestKey
	AcceptCoin(step int) (float32, bool)
	BonusCoin(step int) (float32, bool)
	KeyedAccept(draft []int, alpha []float32) ([]bool, bool)
	KeyedAcceptedPrefix(anchor int, draft []int, alpha []float32, base []int) ([]int, bool)
}

func (c V41SpecDecodeConfig) KeyFromRequest(requestID string) V41SpecDecodeRequestKey {
	return V41SpecDecodeKeyFromRequest(requestID)
}

func (c V41SpecDecodeConfig) KeyFold(requestID string) uint64 {
	return uint64(V41SpecDecodeKeyFromRequest(requestID))
}

func (c V41SpecDecodeConfig) AcceptCoin(step int) (float32, bool) {
	return V41SpecDecodeAcceptCoin(c.RequestKey, step)
}

func (c V41SpecDecodeConfig) BonusCoin(step int) (float32, bool) {
	return V41SpecDecodeBonusCoin(c.RequestKey, step)
}

func (c V41SpecDecodeConfig) KeyedAccept(draft []int, alpha []float32) ([]bool, bool) {
	return V41SpecDecodeKeyedAccept(c.RequestKey, draft, alpha)
}

func (c V41SpecDecodeConfig) KeyedAcceptedPrefix(anchor int, draft []int, alpha []float32, base []int) ([]int, bool) {
	return V41SpecDecodeKeyedAcceptedPrefix(c.RequestKey, anchor, draft, alpha, base)
}

func (c V41SpecDecodeConfig) WithRequestKey(requestID string) V41SpecDecodeConfig {
	c.RequestKey = V41SpecDecodeKeyFromRequest(requestID)
	return c
}
