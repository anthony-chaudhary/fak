package gateway

import (
	"errors"
	"net/http"

	"github.com/anthony-chaudhary/fak/internal/sessionledger"
)

type CheckpointRequest struct {
	// HeadSHA is the workspace's committed anchor (`git rev-parse HEAD`). Required.
	HeadSHA string                     `json:"head_sha"`
	Dirty   []sessionledger.DirtyEntry `json:"dirty,omitempty"`
	Verify  bool                       `json:"verify,omitempty"`
}

type CheckpointResponse struct {
	TraceID    string                       `json:"trace_id"`
	Checkpoint sessionledger.Checkpoint     `json:"checkpoint"`
	Verified   *bool                        `json:"verified,omitempty"`
	Axis       sessionledger.CheckpointAxis `json:"axis,omitempty"`
	Detail     string                       `json:"detail,omitempty"`
}

func (s *Server) handleSessionCheckpointVerb(w http.ResponseWriter, r *http.Request, traceID, verb string) bool {
	if verb != "checkpoint" {
		return false
	}
	var req CheckpointRequest
	if r.ContentLength != 0 && !decodeRequestBody(w, r, &req) {
		return true
	}
	tree, err := sessionledger.NewTreeWitness(req.HeadSHA, req.Dirty)
	if err != nil {
		writeErrCode(w, http.StatusBadRequest, "checkpoint_no_tree_witness",
			"CHECKPOINT_NO_TREE_WITNESS: a checkpoint binds the ledger head to a git tree witness, "+
				"so head_sha is required: "+err.Error())
		return true
	}
	l, err := teleportLedger()
	if err != nil {
		writeErrCode(w, http.StatusServiceUnavailable, "checkpoint_no_ledger",
			"CHECKPOINT_NO_LEDGER: the durable session ledger could not be opened: "+err.Error())
		return true
	}

	if req.Verify {
		cp, err := l.LatestCheckpoint(traceID)
		if err != nil {
			writeErrCode(w, http.StatusNotFound, "checkpoint_absent", "CHECKPOINT_ABSENT: "+err.Error())
			return true
		}
		resp := CheckpointResponse{TraceID: traceID, Checkpoint: cp}
		err = l.VerifyCheckpoint(cp, tree)
		ok := err == nil
		resp.Verified = &ok
		if !ok {
			var mm *sessionledger.CheckpointMismatch
			if errors.As(err, &mm) {
				resp.Axis, resp.Detail = mm.Axis, mm.Detail
			} else {
				resp.Detail = err.Error()
			}
			s.logf("gateway: session %s checkpoint %s FAILED on the %s axis: %s", traceID, cp.Hash, resp.Axis, resp.Detail)
			writeJSON(w, http.StatusConflict, resp)
			return true
		}
		writeJSON(w, http.StatusOK, resp)
		return true
	}

	cp, err := l.Checkpoint(traceID, tree)
	if err != nil {
		writeErrCode(w, http.StatusServiceUnavailable, "checkpoint_not_recorded",
			"CHECKPOINT_NOT_RECORDED: "+err.Error())
		return true
	}
	s.logf("gateway: session %s checkpoint %s (ledger head %s + tree %s/%s)",
		traceID, cp.Hash, cp.LedgerHead, cp.Tree.HeadSHA, cp.Tree.DirtySHA256)
	writeJSON(w, http.StatusOK, CheckpointResponse{TraceID: traceID, Checkpoint: cp})
	return true
}
