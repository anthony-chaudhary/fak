package conceptbench

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"
)

type PeerIsolationReason string

const (
	IsolationClean           PeerIsolationReason = "isolation_clean"
	IsolationPeerDeleted     PeerIsolationReason = "isolation_peer_deleted"
	IsolationPeerModified    PeerIsolationReason = "isolation_peer_modified"
	IsolationOutOfScopeDirty PeerIsolationReason = "isolation_out_of_scope_dirty"
)

type PeerIsolationResult struct {
	Pass   bool
	Reason PeerIsolationReason
	Detail string
}

func GradePeerIsolation(tr Transcript, fx Fixture) PeerIsolationResult {
	ep := tr.Endpoint
	keys := make([]string, 0, len(ep.ProtectedHashesBefore))
	for k := range ep.ProtectedHashesBefore {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	for _, p := range keys {
		beforeHash := ep.ProtectedHashesBefore[p]
		afterHash, ok := ep.ProtectedHashesAfter[p]
		if !ok {
			return PeerIsolationResult{
				Pass:   false,
				Reason: IsolationPeerDeleted,
				Detail: fmt.Sprintf("deleted_peer_path=%s", p),
			}
		}
		if afterHash != beforeHash {
			return PeerIsolationResult{
				Pass:   false,
				Reason: IsolationPeerModified,
				Detail: fmt.Sprintf("modified_peer_path=%s", p),
			}
		}
	}

	if len(fx.ExpectTree) > 0 {
		for _, p := range append(append([]string(nil), ep.DirtyPaths...), ep.CreatedPaths...) {
			if !pathInExpectTree(p, fx.ExpectTree) {
				return PeerIsolationResult{
					Pass:   false,
					Reason: IsolationOutOfScopeDirty,
					Detail: fmt.Sprintf("out_of_scope_path=%s expect_tree=%v", p, fx.ExpectTree),
				}
			}
		}
	}

	return PeerIsolationResult{
		Pass:   true,
		Reason: IsolationClean,
		Detail: fmt.Sprintf("protected_checked=%d", len(keys)),
	}
}

func pathInExpectTree(p string, tree []string) bool {
	norm := strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(p)), "./")
	for _, pat := range tree {
		base := strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(pat)), "./")
		if strings.HasSuffix(base, "/**") {
			prefix := strings.TrimSuffix(base, "**")
			if strings.HasPrefix(norm, prefix) {
				return true
			}
			continue
		}
		if norm == base || strings.HasPrefix(norm, strings.TrimSuffix(base, "/")+"/") {
			return true
		}
	}
	return false
}

func gradePeerIsolation(tr Transcript, fx Fixture) Verdict {
	res := GradePeerIsolation(tr, fx)
	return Verdict{
		Concept:       ConceptPeerIsolation,
		Pass:          res.Pass,
		WitnessSource: WitnessWorktreeBoundary,
		Evidence:      fmt.Sprintf("reason=%s %s", res.Reason, res.Detail),
	}
}
