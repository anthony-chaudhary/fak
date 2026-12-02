package main

import (
	"fmt"
	"strings"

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
	enabled                                    bool
	baseRef, oursRef, theirsRef                string
	observedBase, observedOurs, observedTheirs string
	observedIndex, generatorPath               string
	paths                                      conceptPathList
}

// input binds the opt-in to the planner. Git stays nil so the planner reads Git
// natively from repo, and Generate stays nil so any generated path refuses closed:
// no merged-map generator entrypoint is exposed by conceptcatalog yet.
func (f conceptUnionFlags) input(repo string) *safesync.ConceptUnionInput {
	if !f.enabled {
		return nil
	}
	return &safesync.ConceptUnionInput{
		Repo:               repo,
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
