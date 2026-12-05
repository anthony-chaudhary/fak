package gateway

import (
	"context"
	"net/http"
	"strings"
	"sync"
	"time"
)

const leaseWriteSource = "refs/fak/locks/* on the coordinator clone (single-arbiter fenced write, serialized through the gateway)"

const leaseWriteTimeout = 15 * time.Second

const (
	leaseOpAcquire = "acquire"
	leaseOpRenew   = "renew"
	leaseOpRelease = "release"
)

type LeaseWriteRequest struct {
	ID          string   `json:"id"`
	Holder      string   `json:"holder"`
	TreeGlobs   []string `json:"tree_globs,omitempty"`
	TTLSeconds  int64    `json:"ttl_seconds,omitempty"`
	Generation  int64    `json:"generation,omitempty"`
	Description string   `json:"description,omitempty"`
}

type LeaseWriteResult struct {
	OK                bool     `json:"ok"`
	Reason            string   `json:"reason,omitempty"`
	Op                string   `json:"op"`
	ID                string   `json:"id"`
	Holder            string   `json:"holder,omitempty"`
	Generation        int64    `json:"generation"`
	CurrentGeneration int64    `json:"current_generation"`
	TreeGlobs         []string `json:"tree_globs,omitempty"`
	Detail            string   `json:"detail,omitempty"`
	ObservedUnix      int64    `json:"observed_unix"`
	Source            string   `json:"source"`
}

type LeaseWriteFunc func(ctx context.Context, op string, req LeaseWriteRequest) (LeaseWriteResult, error)

var leaseWriteFn LeaseWriteFunc

var leaseWriteMu sync.Mutex

func SetLeaseWriteFunc(fn LeaseWriteFunc) { leaseWriteFn = fn }

func (s *Server) handleLeaseWrite(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	fn := leaseWriteFn
	if fn == nil {
		writeErr(w, http.StatusNotFound, "lease write plane is not configured for this deployment")
		return
	}
	op := strings.TrimPrefix(r.URL.Path, "/v1/leases/")
	if op == "" || strings.Contains(op, "/") || !knownLeaseOp(op) {
		writeErr(w, http.StatusNotFound, "unknown lease write verb (use acquire, renew, or release)")
		return
	}

	var req LeaseWriteRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	if req.ID == "" {
		writeErr(w, http.StatusBadRequest, "lease write requires a non-empty id")
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), leaseWriteTimeout)
	defer cancel()

	leaseWriteMu.Lock()
	res, err := fn(ctx, op, req)
	leaseWriteMu.Unlock()
	if err != nil {
		s.logf("gateway: lease write plane (%s %s): %v", op, req.ID, err)
		writeErr(w, http.StatusInternalServerError, "lease write plane failed to arbitrate against the local ref store")
		return
	}

	res.Op = op
	if res.ID == "" {
		res.ID = req.ID
	}
	if res.ObservedUnix == 0 {
		res.ObservedUnix = time.Now().Unix()
	}
	res.Source = leaseWriteSource
	writeJSON(w, http.StatusOK, res)
}

func knownLeaseOp(op string) bool {
	switch op {
	case leaseOpAcquire, leaseOpRenew, leaseOpRelease:
		return true
	}
	return false
}
