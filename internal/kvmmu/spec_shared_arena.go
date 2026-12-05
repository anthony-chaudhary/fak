package kvmmu

import (
	"errors"
	"sort"
	"strconv"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type Role int

const (
	RoleDraft Role = iota
	RoleTarget
)

func (r Role) String() string {
	switch r {
	case RoleDraft:
		return "draft"
	case RoleTarget:
		return "target"
	default:
		return "unknown"
	}
}

var (
	ErrNonPositivePages      = errors.New("kvmmu: shared arena requires at least one physical page")
	ErrNegativeRoleOffset    = errors.New("kvmmu: role page-index offset must be non-negative")
	ErrUnknownStep           = errors.New("kvmmu: unknown spec step")
	ErrStepAlreadyReconciled = errors.New("kvmmu: spec step already reconciled")
	ErrNonPositiveAllocation = errors.New("kvmmu: spec step allocation must be positive")
	ErrEmptyStepID           = errors.New("kvmmu: spec step requires a non-empty id")
	ErrDuplicateStep         = errors.New("kvmmu: spec step id already live")
)

type SpecStep struct {
	ID    string
	Role  Role
	Pages []int64
}

type SharedArena struct {
	mu           sync.Mutex
	totalPages   int
	targetOffset int
	free         map[int64]struct{}
	steps        map[string]*SpecStep
	reconciled   map[string]struct{}
	owner        map[int64]string
	kept         map[int64]struct{}
}

func NewSharedArena(totalPages, targetOffset int) (*SharedArena, error) {
	if totalPages < 1 {
		return nil, ErrNonPositivePages
	}
	if targetOffset < 0 {
		return nil, ErrNegativeRoleOffset
	}
	free := make(map[int64]struct{}, totalPages)
	for id := int64(0); id < int64(totalPages); id++ {
		free[id] = struct{}{}
	}
	return &SharedArena{
		totalPages:   totalPages,
		targetOffset: targetOffset,
		free:         free,
		steps:        map[string]*SpecStep{},
		reconciled:   map[string]struct{}{},
		owner:        map[int64]string{},
		kept:         map[int64]struct{}{},
	}, nil
}

func (a *SharedArena) RoleOffset(role Role) int {
	a.mu.Lock()
	defer a.mu.Unlock()
	if role == RoleTarget {
		return a.targetOffset
	}
	return 0
}

func (a *SharedArena) Allocate(id string, role Role, count int) (*SpecStep, error) {
	if id == "" {
		return nil, ErrEmptyStepID
	}
	if count < 1 {
		return nil, ErrNonPositiveAllocation
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if _, live := a.steps[id]; live {
		return nil, ErrDuplicateStep
	}
	if count > len(a.free) {
		return nil, &compute.FitError{
			Verdict: compute.FitTooBig,
			Want:    int64(count),
			Avail:   int64(len(a.free)),
			Scope:   compute.MemoryScopeDevice,
		}
	}
	allFree := make([]int64, 0, len(a.free))
	for id64 := range a.free {
		allFree = append(allFree, id64)
	}
	sort.Slice(allFree, func(i, j int) bool { return allFree[i] < allFree[j] })
	pages := allFree[:count]
	for _, p := range pages {
		delete(a.free, p)
		a.owner[p] = id
	}
	step := &SpecStep{ID: id, Role: role, Pages: pages}
	a.steps[id] = step
	return step, nil
}

func (a *SharedArena) Accept(id string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if _, done := a.reconciled[id]; done {
		return ErrStepAlreadyReconciled
	}
	step, ok := a.steps[id]
	if !ok {
		return ErrUnknownStep
	}
	for _, p := range step.Pages {
		a.kept[p] = struct{}{}
	}
	a.reconciled[id] = struct{}{}
	delete(a.steps, id)
	return nil
}

func (a *SharedArena) Reject(id string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if _, done := a.reconciled[id]; done {
		return ErrStepAlreadyReconciled
	}
	step, ok := a.steps[id]
	if !ok {
		return ErrUnknownStep
	}
	for _, p := range step.Pages {
		delete(a.owner, p)
		a.free[p] = struct{}{}
	}
	a.reconciled[id] = struct{}{}
	delete(a.steps, id)
	return nil
}

func (a *SharedArena) RoleView(role Role) []int64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	off := 0
	if role == RoleTarget {
		off = a.targetOffset
	}
	var out []int64
	if role == RoleTarget {
		for p := range a.kept {
			out = append(out, p+int64(off))
		}
	} else {
		for p := range a.owner {
			out = append(out, p+int64(off))
		}
		for p := range a.kept {
			if _, owned := a.owner[p]; !owned {
				out = append(out, p+int64(off))
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

func (a *SharedArena) PageCount() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.totalPages - len(a.free)
}

func (a *SharedArena) FreeCount() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.free)
}

func (a *SharedArena) TotalPages() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.totalPages
}

func (a *SharedArena) PageOwner(page int64) string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.owner[page]
}

type snapshot struct {
	totalPages   int
	targetOffset int
	free         map[int64]struct{}
	owner        map[int64]string
	kept         map[int64]struct{}
	livePages    map[int64]struct{}
}

func (a *SharedArena) takeSnapshot() snapshot {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := snapshot{
		totalPages:   a.totalPages,
		targetOffset: a.targetOffset,
		free:         make(map[int64]struct{}, len(a.free)),
		owner:        make(map[int64]string, len(a.owner)),
		kept:         make(map[int64]struct{}, len(a.kept)),
		livePages:    make(map[int64]struct{}),
	}
	for p := range a.free {
		s.free[p] = struct{}{}
	}
	for p, id := range a.owner {
		s.owner[p] = id
	}
	for p := range a.kept {
		s.kept[p] = struct{}{}
	}
	for p := range a.owner {
		s.livePages[p] = struct{}{}
	}
	for p := range a.kept {
		s.livePages[p] = struct{}{}
	}
	return s
}

func (a *SharedArena) Verify() []string {
	s := a.takeSnapshot()
	var violations []string
	alloc := make(map[int64]struct{}, len(s.owner)+len(s.kept))
	for p := range s.owner {
		alloc[p] = struct{}{}
	}
	for p := range s.kept {
		alloc[p] = struct{}{}
	}
	for p := range s.free {
		if p < 0 || p >= int64(s.totalPages) {
			violations = append(violations, "free page out of range: "+strconv.FormatInt(p, 10))
		}
	}
	for p := range alloc {
		if p < 0 || p >= int64(s.totalPages) {
			violations = append(violations, "allocated page out of range: "+strconv.FormatInt(p, 10))
		}
	}
	for p := range s.free {
		if _, inAlloc := alloc[p]; inAlloc {
			violations = append(violations, "page both free and allocated: "+strconv.FormatInt(p, 10))
		}
	}
	if len(s.free)+len(alloc) != s.totalPages {
		violations = append(violations, "page accounting mismatch: free "+strconv.FormatInt(int64(len(s.free)), 10)+
			" + allocated "+strconv.FormatInt(int64(len(alloc)), 10)+" != total "+strconv.FormatInt(int64(s.totalPages), 10))
	}
	for p := int64(0); p < int64(s.totalPages); p++ {
		_, isFree := s.free[p]
		_, isAlloc := alloc[p]
		if !isFree && !isAlloc {
			violations = append(violations, "page unaccounted: "+strconv.FormatInt(p, 10))
		}
	}
	return violations
}
