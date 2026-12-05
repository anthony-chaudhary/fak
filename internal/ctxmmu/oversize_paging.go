package ctxmmu

import (
	"context"
	"sort"
	"sync"
)

const (
	PagingSuppressedHarnessCannotRestore = "harness_cannot_restore"
	PagingSuppressedTrailingResult       = "trailing_result"
	// PagingSuppressedOperatorOff: the operator disabled paging (env or request header).
	PagingSuppressedOperatorOff = "operator_off"
)

type oversizePagingKey struct{}

func WithOversizePagingSuppressed(ctx context.Context, reason string) context.Context {
	if reason == "" {
		return ctx
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, oversizePagingKey{}, reason)
}

func OversizePagingSuppressedReason(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	reason, _ := ctx.Value(oversizePagingKey{}).(string)
	return reason
}

var suppressedPaging struct {
	mu       sync.Mutex
	byReason map[string]int64
}

func recordSuppressedPaging(reason string) {
	suppressedPaging.mu.Lock()
	if suppressedPaging.byReason == nil {
		suppressedPaging.byReason = map[string]int64{}
	}
	suppressedPaging.byReason[reason]++
	suppressedPaging.mu.Unlock()
}

// SuppressedPagingCount is one row of the process-wide suppressed-paging counter.
type SuppressedPagingCount struct {
	Reason string
	Count  int64
}

func SuppressedPagingCounts() []SuppressedPagingCount {
	suppressedPaging.mu.Lock()
	defer suppressedPaging.mu.Unlock()
	rows := map[string]int64{
		PagingSuppressedHarnessCannotRestore: 0,
		PagingSuppressedTrailingResult:       0,
		PagingSuppressedOperatorOff:          0,
	}
	for k, v := range suppressedPaging.byReason {
		rows[k] = v
	}
	out := make([]SuppressedPagingCount, 0, len(rows))
	for k, v := range rows {
		out = append(out, SuppressedPagingCount{Reason: k, Count: v})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Reason < out[j].Reason })
	return out
}

func (m *MMU) oversizePagingSuppressed(ctx context.Context) bool {
	reason := OversizePagingSuppressedReason(ctx)
	if reason == "" {
		return false
	}
	recordSuppressedPaging(reason)
	return true
}
