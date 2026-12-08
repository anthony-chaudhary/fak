package repoguard

import (
	"os"
	"strings"
)

// ReasonRootTreeWrite is the refusal token for a write into a managed repo's shared primary checkout.
const ReasonRootTreeWrite = "ROOT_TREE_WRITE"

const RootTreeAllowEnv = "FAK_REPO_GUARD_ALLOW_ROOT_TREE"

const rootTreeRemedy = "create a lane first: `fak worktree worker prepare` in fak, or `fak-run fak-flow start <ticket> --repo-root <root>` " +
	"(fak-private: `fak-run fak-flow start <ticket>`), then write under its .worktrees/ticket-<ticket>"

var managedRepoBases = setOf("fak", "fak-private")

var rootTreeExemptSegments = setOf(".git", ".worktrees", "_scratch", ".tmp", ".fak", "_wip-preservation")

var rootTreeWriteOps = setOf("redirect", "tee", "cp", "mv")

const rootTreeAmbiguous = "$`*?[]{}()<>|&;~\"'"

func classifyRootTreeWrite(filePath string, hints Hints) []Violation {
	abs, ok := rootTreeAbs(filePath, hints.Cwd)
	if !ok {
		return nil
	}
	if v, hit := rootTreeViolation("write", filePath, abs, hints); hit {
		return []Violation{v}
	}
	return nil
}

func ClassifyRootTreeCommand(command string, hints Hints) []Violation {
	relativeTrusted := hints.Cwd != "" && !hasCdWord(command)
	var out []Violation
	for _, tg := range extractTargets(command) {
		if !rootTreeWriteOps[tg.op] {
			continue
		}
		raw := tg.raw
		if raw == "" || strings.ContainsAny(raw, rootTreeAmbiguous) || strings.HasPrefix(raw, "-") {
			continue
		}
		if strings.EqualFold(pathBase(raw), "NUL") {
			continue
		}
		if !isAbsolute(normalize(raw)) && !relativeTrusted {
			continue
		}
		abs, ok := rootTreeAbs(raw, hints.Cwd)
		if !ok {
			continue
		}
		if v, hit := rootTreeViolation(tg.op, raw, abs, hints); hit {
			out = append(out, v)
		}
	}
	return out
}

func rootTreeAbs(raw, cwd string) (string, bool) {
	if raw == "" {
		return "", false
	}
	if !isAbsolute(normalize(raw)) && cwd == "" {
		return "", false
	}
	return toAbs(raw, cwd)
}

func rootTreeViolation(op, raw, absTarget string, hints Hints) (Violation, bool) {
	if hints.RootTreeAllowed {
		return Violation{}, false
	}
	repo, primary := primaryCheckoutOf(absTarget)
	if !primary {
		return Violation{}, false
	}
	base := strings.ToLower(pathBase(repo))
	if !managedRepoBases[base] {
		return Violation{}, false
	}
	rel := strings.TrimPrefix(absTarget, repo+"/")
	if rel == "" || rel == absTarget {
		return Violation{}, false
	}
	first := rel
	if i := strings.Index(rel, "/"); i >= 0 {
		first = rel[:i]
	}
	if rootTreeExemptSegments[first] {
		return Violation{}, false
	}
	if hints.RootTreeIgnored != nil && hints.RootTreeIgnored(absTarget) {
		return Violation{}, false
	}
	return Violation{
		Reason:   ReasonRootTreeWrite,
		Op:       op,
		Target:   raw,
		Resolved: absTarget,
		Why:      "shared primary checkout of " + base + ", not a lane",
	}, true
}

func primaryCheckoutOf(abs string) (string, bool) {
	cur := normalize(abs)
	for _, cand := range append([]string{cur}, posixParents(cur)...) {
		st, err := os.Stat(cand + "/.git")
		if err != nil {
			continue
		}
		return cand, st.IsDir()
	}
	return "", false
}

func hasCdWord(command string) bool {
	for _, tok := range strings.Fields(command) {
		switch strings.TrimLeft(tok, "({") {
		case "cd", "pushd":
			return true
		}
	}
	return false
}

func renderRootTreeReason(violations []Violation) string {
	parts := make([]string, len(violations))
	for i, v := range violations {
		parts[i] = v.Op + " -> " + v.Target + " (" + v.Why + ": " + v.Resolved + ")"
	}
	return ReasonRootTreeWrite + ": a write targets the shared primary checkout of a fleet repo, where other sessions' uncommitted work lives. " +
		strings.Join(parts, "; ") +
		". Fix: " + rootTreeRemedy + ". " +
		"One session may opt out with " + RootTreeAllowEnv + "=1; " +
		"the per-reason dial is FAK_REPO_GUARD_SEVERITY=" + ReasonRootTreeWrite + "=warn|record|off; " +
		"the master switch FAK_REPO_GUARD=warn|off still overrides."
}
