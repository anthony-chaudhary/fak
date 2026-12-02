package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/conceptcatalog"
	"github.com/anthony-chaudhary/fak/internal/safecommit"
	"github.com/anthony-chaudhary/fak/internal/safesync"
)

// conceptPathList collects repeatable --concept-path kind:path registrations.
type conceptPathList []safesync.ConceptPathSpec

func (p *conceptPathList) String() string {
	parts := make([]string, 0, len(*p))
	for _, spec := range *p {
		parts = append(parts, string(spec.Kind)+":"+spec.Path)
	}
	return strings.Join(parts, ",")
}

func (p *conceptPathList) Set(v string) error {
	kind, path, ok := strings.Cut(v, ":")
	if !ok || path == "" {
		return fmt.Errorf("concept path %q: want kind:path", v)
	}
	switch safesync.ConceptPathKind(kind) {
	case safesync.ConceptGenerated, safesync.ConceptAppendOnly, safesync.ConceptSource:
		*p = append(*p, safesync.ConceptPathSpec{Path: path, Kind: safesync.ConceptPathKind(kind)})
		return nil
	default:
		return fmt.Errorf("concept path %q: kind must be generated, append-only or source", v)
	}
}

// conceptUnionFlags holds the explicit execute --concept-union opt-in inputs.
type conceptUnionFlags struct {
	enabled, apply, ackDebt                    bool
	baseRef, oursRef, theirsRef                string
	observedBase, observedOurs, observedTheirs string
	observedIndex, generatorPath               string
	paths                                      conceptPathList
}

// input binds the opt-in to the planner. Git stays nil so the planner reads Git
// natively from repo. Generate is bound to the canonical concept catalog generator,
// regenerating from the merged map over the ours tree the packet was read against.
func (f conceptUnionFlags) input(repo string) *safesync.ConceptUnionInput {
	if !f.enabled {
		return nil
	}
	oursTree := f.observedOurs
	if oursTree == "" {
		oursTree = f.oursRef
	}
	return &safesync.ConceptUnionInput{
		Repo: repo,
		Generate: func(merged map[string][]byte) (map[string][]byte, error) {
			return conceptcatalog.RegenerateFromMerged(repo, oursTree, merged)
		},
		BaseRef:            f.baseRef,
		OursRef:            f.oursRef,
		TheirsRef:          f.theirsRef,
		ObservedBaseTree:   f.observedBase,
		ObservedOursTree:   f.observedOurs,
		ObservedTheirsTree: f.observedTheirs,
		ObservedIndexTree:  f.observedIndex,
		GeneratorPath:      f.generatorPath,
		Paths:              append([]safesync.ConceptPathSpec(nil), f.paths...),
	}
}

// configuredCommitWaiverHook resolves the native waiver hook from the environment, then
// git config. "" means no hook is configured.
func configuredCommitWaiverHook(root string) (string, error) {
	if hook := strings.TrimSpace(os.Getenv(commitWaiverHookEnv)); hook != "" {
		return hook, nil
	}
	return commitWaiverHookLookup(root)
}

// verificationWaiver returns the native waiver hook for a concept merge that defers
// required witnesses. It is nil unless the operator acknowledged that debt on this run,
// so the default refuses such a packet before any write. An acknowledged waiver fails
// closed: when no native hook is configured or the hook does not record the obligation,
// the merge is refused before push.
func (f conceptUnionFlags) verificationWaiver(root string, stderr io.Writer) safesync.VerificationWaiverFunc {
	if !f.ackDebt {
		return nil
	}
	return func(_ context.Context, req safesync.VerificationWaiverRequest) error {
		hook, err := configuredCommitWaiverHook(root)
		if err != nil {
			return err
		}
		if hook == "" {
			return fmt.Errorf("no native waiver hook configured (%s or git config %s)", commitWaiverHookEnv, commitWaiverHookGitConfig)
		}
		return recordCommitWaiver(stderr, "sync execute", root, safecommit.Result{Committed: true, SHA: req.MergeSHA}, req.Kind, req.Witnesses...)
	}
}

// conceptStrayFlags names every explicitly set --concept-* flag other than
// --concept-union. Those flags only mean something under the opt-in, so setting one
// alone is refused rather than silently ignored.
func conceptStrayFlags(fs *flag.FlagSet) []string {
	var stray []string
	fs.Visit(func(f *flag.Flag) {
		if strings.HasPrefix(f.Name, "concept-") && f.Name != "concept-union" {
			stray = append(stray, f.Name)
		}
	})
	return stray
}
