package model

import "math"

type PrecisionTier uint8

const (
	PrecisionF32 PrecisionTier = iota
	PrecisionQ8
)

// String renders the precision tier as "f32" or "q8_0" ("unknown" otherwise).
func (p PrecisionTier) String() string {
	switch p {
	case PrecisionF32:
		return "f32"
	case PrecisionQ8:
		return "q8_0"
	default:
		return "unknown"
	}
}

type DynamicPrecisionPolicy struct {
	MinTop1Margin float32
	MinTop1Prob   float32
}

// PrecisionStats records the decisions made by a Session's DynamicPrecisionPolicy.
type PrecisionStats struct {
	Q8Attempts   int
	Q8Calls      int
	Q8Tokens     int
	F32Calls     int
	F32Tokens    int
	Fallbacks    int
	LastTier     PrecisionTier
	LastAccepted bool
	LastMargin   float32
	LastTop1Prob float32
}

func (m *Model) q8Ready() bool {
	return m.q8w != nil && m.q8layers != nil && m.q8head != nil
}

func (s *Session) prefillDynamic(ids []int) []float32 {
	return s.runDynamic(len(ids),
		func() []float32 { return s.prefillF32(ids) },
		func() []float32 { return s.headQ(s.prefillBatchedQ(ids)) })
}

func (s *Session) stepDynamic(id int) []float32 {
	return s.runDynamic(1,
		func() []float32 { return s.stepF32(id) },
		func() []float32 { return s.headQ(s.tokenHiddenQ(id, s.Cache.Len())) })
}

func (s *Session) runDynamic(tokens int, f32, q8 func() []float32) []float32 {
	if !s.M.q8Ready() {
		logits := f32()
		s.recordPrecision(PrecisionF32, tokens, true, 0, 0)
		return logits
	}
	before := s.Cache.Clone()
	logits := q8()
	s.PrecisionStats.Q8Attempts++
	margin, prob := logitConfidence(logits)
	if s.PrecisionPolicy.accepts(margin, prob) {
		s.recordPrecision(PrecisionQ8, tokens, true, margin, prob)
		return logits
	}

	s.Cache = before
	logits = f32()
	s.recordPrecision(PrecisionF32, tokens, false, margin, prob)
	return logits
}

func (s *Session) ScheduledLevelFor(p Point) (Level, bool) {
	if s.PrecisionSchedule == nil {
		return LevelF32, false
	}
	level, ok := s.PrecisionSchedule.LevelFor(p)
	if s.PrecisionReceipt == nil {
		return level, ok
	}
	res := Resolved{Point: p, Level: level, Source: SourceExplicit}
	if !ok {
		res.Reason = scheduleReason(s.PrecisionSchedule, p)
		if res.Reason == "" {
			res.Reason = "model: schedule refused point"
		}
		s.PrecisionReceipt.Refuse(res)
		return level, false
	}
	s.PrecisionReceipt.Record(res)
	return level, true
}

func (s *Session) RunScheduledPass(points []Point, run func(p Point, level Level) []float32) (*LevelReceipt, int) {
	receipt := s.PrecisionReceipt
	ownReceipt := receipt == nil
	if ownReceipt {
		receipt = &LevelReceipt{}
	}
	for _, p := range points {
		level, ok := s.ScheduledLevelFor(p)
		if !ok {
			if ownReceipt {
				res := Resolved{Point: p, Level: level, Source: SourceExplicit}
				res.Reason = scheduleReason(s.PrecisionSchedule, p)
				if res.Reason == "" {
					res.Reason = "model: schedule refused point"
				}
				receipt.Refuse(res)
			}
			continue
		}
		if ownReceipt {
			receipt.Record(Resolved{Point: p, Level: level, Source: SourceExplicit})
		}
		if run != nil {
			_ = run(p, level)
		}
	}
	return receipt, receipt.DistinctLevels()
}

func (p *DynamicPrecisionPolicy) accepts(margin, prob float32) bool {
	if p == nil {
		return false
	}
	if p.MinTop1Margin > 0 && margin < p.MinTop1Margin {
		return false
	}
	if p.MinTop1Prob > 0 && prob < p.MinTop1Prob {
		return false
	}
	return true
}

func (s *Session) prefillF32(ids []int) []float32 {
	wasQuant := s.Quant
	s.Quant = false
	defer func() { s.Quant = wasQuant }()
	if s.prefillNeedsTokenLoop() {
		return s.prefillTokenLoop(ids)
	}
	return s.head(s.prefillBatched(ids))
}

func (s *Session) stepF32(id int) []float32 {
	wasQuant := s.Quant
	s.Quant = false
	defer func() { s.Quant = wasQuant }()
	return s.head(s.tokenHidden(id, s.Cache.Len()))
}

func (s *Session) recordPrecision(tier PrecisionTier, tokens int, accepted bool, margin, prob float32) {
	switch tier {
	case PrecisionQ8:
		s.PrecisionStats.Q8Calls++
		s.PrecisionStats.Q8Tokens += tokens
	case PrecisionF32:
		s.PrecisionStats.F32Calls++
		s.PrecisionStats.F32Tokens += tokens
		if !accepted {
			s.PrecisionStats.Fallbacks++
		}
	}
	s.PrecisionStats.LastTier = tier
	s.PrecisionStats.LastAccepted = accepted
	s.PrecisionStats.LastMargin = margin
	s.PrecisionStats.LastTop1Prob = prob
}

func logitConfidence(logits []float32) (margin, topProb float32) {
	if len(logits) == 0 {
		return 0, 0
	}
	top1, top2 := logits[0], float32(math.Inf(-1))
	for _, v := range logits[1:] {
		if v > top1 {
			top2 = top1
			top1 = v
		} else if v > top2 {
			top2 = v
		}
	}
	if math.IsInf(float64(top2), -1) {
		margin = float32(math.Inf(1))
		topProb = 1
		return margin, topProb
	}
	margin = top1 - top2
	var sum float64
	maxLogit := float64(top1)
	for _, v := range logits {
		sum += math.Exp(float64(v) - maxLogit)
	}
	if sum == 0 || math.IsInf(sum, 0) || math.IsNaN(sum) {
		return margin, 0
	}
	return margin, float32(1.0 / sum)
}
