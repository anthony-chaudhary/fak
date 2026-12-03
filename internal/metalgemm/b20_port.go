package metalgemm

import (
	"errors"
	"fmt"
	"sync"
	"time"
)

// NegativeResultStatus describes the evaluation outcome of a recorded negative
// result against a live regime and kernel digest.
type NegativeResultStatus string

const (
	NegativeResultActive               NegativeResultStatus = "active"
	NegativeResultExpiredKernelChanged NegativeResultStatus = "expired_kernel_changed"
	NegativeResultOutOfRegime          NegativeResultStatus = "out_of_regime"
	NegativeResultNotFound             NegativeResultStatus = "not_found"
)

// RegimePrecondition bounds the execution regime under which a negative result
// was observed (for example, M <= 12 inside a qmv_wide kernel).
type RegimePrecondition struct {
	Backend string
	Dtype   string
	MinM    int
	MaxM    int
	Tag     string
}

// Matches reports whether actual falls within the recorded regime bounds.
func (p RegimePrecondition) Matches(actual RegimePrecondition) bool {
	if p.Backend != "" && p.Backend != actual.Backend {
		return false
	}
	if p.Dtype != "" && p.Dtype != actual.Dtype {
		return false
	}
	if p.Tag != "" && p.Tag != actual.Tag {
		return false
	}
	if p.MinM > 0 && actual.MinM < p.MinM {
		return false
	}
	if p.MaxM > 0 && actual.MaxM > p.MaxM {
		return false
	}
	if p.MinM > 0 && p.MaxM > 0 && actual.MinM > actual.MaxM {
		return false
	}
	return true
}

// NegativeResultRecord captures a failed optimization/depth experiment keyed on
// its regime precondition and the kernel digest under which it was measured.
type NegativeResultRecord struct {
	ID           string
	Subject      string
	Precondition RegimePrecondition
	KernelDigest string
	Reason       string
	RecordedAt   time.Time
	Expired      bool
	ExpiredAt    time.Time
	ExpireReason string
}

// NegativeResultEvaluation is the outcome of checking whether a negative result
// still blocks a candidate in the current regime and kernel state.
type NegativeResultEvaluation struct {
	Status NegativeResultStatus
	Record *NegativeResultRecord
	Reason string
}

// NegativeResultRegistry stores regime-keyed negative results and auto-expires
// records when the active kernel digest changes.
type NegativeResultRegistry struct {
	mu      sync.RWMutex
	records map[string]NegativeResultRecord
}

// NewNegativeResultRegistry creates an empty NegativeResultRegistry.
func NewNegativeResultRegistry() *NegativeResultRegistry {
	return &NegativeResultRegistry{
		records: make(map[string]NegativeResultRecord),
	}
}

// Record registers or updates a negative result keyed on its ID, regime
// precondition, and kernel digest.
func (r *NegativeResultRegistry) Record(rec NegativeResultRecord) error {
	if r == nil {
		return errors.New("metalgemm: nil NegativeResultRegistry")
	}
	if rec.ID == "" {
		return errors.New("metalgemm: negative result ID must not be empty")
	}
	if rec.Subject == "" {
		return errors.New("metalgemm: negative result Subject must not be empty")
	}
	if rec.KernelDigest == "" {
		return errors.New("metalgemm: negative result KernelDigest must not be empty")
	}
	if rec.Precondition.MinM < 0 || rec.Precondition.MaxM < 0 {
		return fmt.Errorf("metalgemm: regime M bounds must be non-negative: min=%d max=%d",
			rec.Precondition.MinM, rec.Precondition.MaxM)
	}
	if rec.Precondition.MinM > 0 && rec.Precondition.MaxM > 0 && rec.Precondition.MinM > rec.Precondition.MaxM {
		return fmt.Errorf("metalgemm: regime MinM %d exceeds MaxM %d",
			rec.Precondition.MinM, rec.Precondition.MaxM)
	}
	if rec.RecordedAt.IsZero() {
		rec.RecordedAt = time.Now().UTC()
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	r.records[rec.ID] = rec
	return nil
}

// Evaluate checks all non-expired records for subject against the current
// regime and kernelDigest. Any matching record whose KernelDigest differs from
// kernelDigest is automatically marked expired.
func (r *NegativeResultRegistry) Evaluate(subject string, current RegimePrecondition, kernelDigest string) (NegativeResultEvaluation, error) {
	if r == nil {
		return NegativeResultEvaluation{}, errors.New("metalgemm: nil NegativeResultRegistry")
	}
	if subject == "" {
		return NegativeResultEvaluation{}, errors.New("metalgemm: subject must not be empty")
	}
	if kernelDigest == "" {
		return NegativeResultEvaluation{}, errors.New("metalgemm: kernelDigest must not be empty")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	var expiredCandidate *NegativeResultRecord
	var outOfRegimeCandidate *NegativeResultRecord

	for id, rec := range r.records {
		if rec.Subject != subject {
			continue
		}
		if rec.Expired {
			copyRec := rec
			expiredCandidate = &copyRec
			continue
		}
		if rec.KernelDigest != kernelDigest {
			rec.Expired = true
			rec.ExpiredAt = time.Now().UTC()
			rec.ExpireReason = fmt.Sprintf("kernel changed from %s to %s", rec.KernelDigest, kernelDigest)
			r.records[id] = rec
			copyRec := rec
			expiredCandidate = &copyRec
			continue
		}
		if !rec.Precondition.Matches(current) {
			copyRec := rec
			outOfRegimeCandidate = &copyRec
			continue
		}
		copyRec := rec
		return NegativeResultEvaluation{
			Status: NegativeResultActive,
			Record: &copyRec,
			Reason: rec.Reason,
		}, nil
	}

	if expiredCandidate != nil {
		return NegativeResultEvaluation{
			Status: NegativeResultExpiredKernelChanged,
			Record: expiredCandidate,
			Reason: expiredCandidate.ExpireReason,
		}, nil
	}
	if outOfRegimeCandidate != nil {
		return NegativeResultEvaluation{
			Status: NegativeResultOutOfRegime,
			Record: outOfRegimeCandidate,
			Reason: "current regime outside recorded precondition",
		}, nil
	}
	return NegativeResultEvaluation{
		Status: NegativeResultNotFound,
		Reason: "no matching negative-result record",
	}, nil
}

// ExpireOnKernelChange explicitly expires all active records whose KernelDigest
// does not match activeKernelDigest and returns the count of newly expired records.
func (r *NegativeResultRegistry) ExpireOnKernelChange(activeKernelDigest string) (int, error) {
	if r == nil {
		return 0, errors.New("metalgemm: nil NegativeResultRegistry")
	}
	if activeKernelDigest == "" {
		return 0, errors.New("metalgemm: activeKernelDigest must not be empty")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	now := time.Now().UTC()
	expiredCount := 0
	for id, rec := range r.records {
		if rec.Expired || rec.KernelDigest == activeKernelDigest {
			continue
		}
		rec.Expired = true
		rec.ExpiredAt = now
		rec.ExpireReason = fmt.Sprintf("kernel changed from %s to %s", rec.KernelDigest, activeKernelDigest)
		r.records[id] = rec
		expiredCount++
	}
	return expiredCount, nil
}
