package safesync

import (
	"bytes"
	"fmt"
	"path"
	"strings"
)

// ConceptPathKind classifies one registered path in a concept-artifact union.
type ConceptPathKind string

const (
	// ConceptGenerated is a canonical generated output (INDEX/README). It is never
	// byte-unioned; when both sides changed it is regenerated from the merged tree.
	ConceptGenerated ConceptPathKind = "generated"
	// ConceptAppendOnly is authored glossary text. Each side may only append.
	ConceptAppendOnly ConceptPathKind = "append-only"
	// ConceptSource is source or corpus content. It is byte-preserved and never merged.
	ConceptSource ConceptPathKind = "source"
)

// ConceptRefusalCode is the closed vocabulary of union refusals.
type ConceptRefusalCode string

const (
	RefuseStaleRef         ConceptRefusalCode = "STALE_REF"
	RefuseStaleIndex       ConceptRefusalCode = "STALE_INDEX"
	RefuseInvalidPath      ConceptRefusalCode = "INVALID_PATH"
	RefuseSymlink          ConceptRefusalCode = "SYMLINK_REFUSED"
	RefuseFileDirCollision ConceptRefusalCode = "FILE_DIR_COLLISION"
	RefuseSourceCollision  ConceptRefusalCode = "SOURCE_CORPUS_COLLISION"
	RefuseUnknownMarkdown  ConceptRefusalCode = "UNKNOWN_MARKDOWN_OVERLAP"
	RefuseMarkdownSyntax   ConceptRefusalCode = "UNKNOWN_MARKDOWN_SEMANTICS"
	RefuseAppendPrefix     ConceptRefusalCode = "APPEND_PREFIX_MISMATCH"
	RefuseAnchorAmbiguous  ConceptRefusalCode = "AMBIGUOUS_GLOSSARY_ANCHOR"
	RefuseGeneratorDrift   ConceptRefusalCode = "GENERATOR_DRIFT"
)

// ConceptRefusal is the typed error returned for every refused union.
type ConceptRefusal struct {
	Code   ConceptRefusalCode
	Path   string
	Detail string
}

func (e *ConceptRefusal) Error() string {
	return fmt.Sprintf("concept union refused: %s %s: %s", e.Code, e.Path, e.Detail)
}

// ConceptBlob is one side of one path. Exists=false means absent on that side.
type ConceptBlob struct {
	Exists  bool
	Symlink bool
	Data    []byte
}

// ConceptPathInput is one registered path with its base, ours and theirs state.
type ConceptPathInput struct {
	Path               string
	Kind               ConceptPathKind
	Base, Ours, Theirs ConceptBlob
}

// ConceptUnionInput carries the identities the caller read. The planner compares
// the observed values against the read values and refuses on any movement.
type ConceptUnionInput struct {
	BaseSHA, OursSHA, TheirsSHA string
	ObservedOursSHA             string
	ObservedTheirsSHA           string

	IndexTree         string
	ObservedIndexTree string

	// Generator blob identities for the generated outputs.
	GeneratorOurs   string
	GeneratorTheirs string

	Paths []ConceptPathInput
}

// ConceptAction names what the planner decided for one path.
type ConceptAction string

const (
	ConceptTakeOurs    ConceptAction = "take-ours"
	ConceptTakeTheirs  ConceptAction = "take-theirs"
	ConceptUnchanged   ConceptAction = "unchanged"
	ConceptAppendUnion ConceptAction = "append-union"
	ConceptRegenerate  ConceptAction = "regenerate"
	ConceptDelete      ConceptAction = "delete"
)

// ConceptResolution is the planned outcome for one path. Data is nil for
// regenerate and delete actions.
type ConceptResolution struct {
	Path   string
	Action ConceptAction
	Data   []byte
}

// ConceptUnionPlan is the read-only result of PlanConceptUnion.
type ConceptUnionPlan struct {
	Resolutions []ConceptResolution
}

// PlanConceptUnion derives the exact union of two concept-artifact sides over a
// common base. It performs no Git or filesystem writes. Any unknown shape refuses.
func PlanConceptUnion(in ConceptUnionInput) (ConceptUnionPlan, error) {
	if in.ObservedOursSHA != in.OursSHA || in.ObservedTheirsSHA != in.TheirsSHA {
		return ConceptUnionPlan{}, &ConceptRefusal{Code: RefuseStaleRef, Detail: "ours or theirs moved since the packet was read"}
	}
	if in.ObservedIndexTree != in.IndexTree {
		return ConceptUnionPlan{}, &ConceptRefusal{Code: RefuseStaleIndex, Detail: "index tree moved since the packet was read"}
	}
	if err := checkConceptPaths(in.Paths); err != nil {
		return ConceptUnionPlan{}, err
	}

	var plan ConceptUnionPlan
	needRegen := false
	for _, p := range in.Paths {
		res, regen, err := planConceptPath(p)
		if err != nil {
			return ConceptUnionPlan{}, err
		}
		needRegen = needRegen || regen
		plan.Resolutions = append(plan.Resolutions, res)
	}
	if needRegen && in.GeneratorOurs != in.GeneratorTheirs {
		return ConceptUnionPlan{}, &ConceptRefusal{Code: RefuseGeneratorDrift, Path: "generator", Detail: "generator changed differently on ours and theirs; regeneration would not be exact"}
	}
	return plan, nil
}

// checkConceptPaths enforces path shape, uniqueness, symlink and file/dir rules
// across the whole registered set before any per-path decision is made.
func checkConceptPaths(paths []ConceptPathInput) error {
	seen := make(map[string]bool, len(paths))
	for _, p := range paths {
		if p.Path == "" || path.Clean(p.Path) != p.Path || path.IsAbs(p.Path) || strings.HasPrefix(p.Path, "../") {
			return &ConceptRefusal{Code: RefuseInvalidPath, Path: p.Path, Detail: "path must be clean and repo-relative"}
		}
		if seen[p.Path] {
			return &ConceptRefusal{Code: RefuseSourceCollision, Path: p.Path, Detail: "path registered more than once"}
		}
		seen[p.Path] = true
		if p.Base.Symlink || p.Ours.Symlink || p.Theirs.Symlink {
			return &ConceptRefusal{Code: RefuseSymlink, Path: p.Path, Detail: "symlinks are never unioned"}
		}
	}
	for p := range seen {
		for q := range seen {
			if strings.HasPrefix(q, p+"/") {
				return &ConceptRefusal{Code: RefuseFileDirCollision, Path: p, Detail: "file path is a directory on another side: " + q}
			}
		}
	}
	return nil
}

// planConceptPath decides one path. The bool reports whether it needs regeneration.
func planConceptPath(p ConceptPathInput) (ConceptResolution, bool, error) {
	if blobEqual(p.Ours, p.Theirs) {
		action := ConceptTakeOurs
		if blobEqual(p.Base, p.Ours) {
			action = ConceptUnchanged
		}
		return resolveFrom(p.Path, p.Ours, action), false, nil
	}
	if blobEqual(p.Base, p.Ours) {
		return resolveFrom(p.Path, p.Theirs, ConceptTakeTheirs), false, nil
	}
	if blobEqual(p.Base, p.Theirs) {
		return resolveFrom(p.Path, p.Ours, ConceptTakeOurs), false, nil
	}

	// Both sides changed differently from base.
	switch p.Kind {
	case ConceptGenerated:
		return ConceptResolution{Path: p.Path, Action: ConceptRegenerate}, true, nil
	case ConceptAppendOnly:
		data, err := unionAppendOnly(p)
		if err != nil {
			return ConceptResolution{}, false, err
		}
		return ConceptResolution{Path: p.Path, Action: ConceptAppendUnion, Data: data}, false, nil
	case ConceptSource:
		if strings.HasSuffix(p.Path, ".md") {
			return ConceptResolution{}, false, &ConceptRefusal{Code: RefuseUnknownMarkdown, Path: p.Path, Detail: "both sides changed an unregistered Markdown file"}
		}
		return ConceptResolution{}, false, &ConceptRefusal{Code: RefuseSourceCollision, Path: p.Path, Detail: "both sides changed source or corpus content"}
	}
	return ConceptResolution{}, false, &ConceptRefusal{Code: RefuseInvalidPath, Path: p.Path, Detail: "unknown path kind " + string(p.Kind)}
}

// unionAppendOnly returns base followed by ours' appended tail and theirs' appended tail.
// Both sides must extend base byte-for-byte and the appended Markdown must be
// unambiguous: balanced fences, line-terminated, and no duplicate heading anchors.
func unionAppendOnly(p ConceptPathInput) ([]byte, error) {
	if !p.Ours.Exists || !p.Theirs.Exists {
		return nil, &ConceptRefusal{Code: RefuseAppendPrefix, Path: p.Path, Detail: "append-only path deleted on one side"}
	}
	base := p.Base.Data
	if !bytes.HasPrefix(p.Ours.Data, base) || !bytes.HasPrefix(p.Theirs.Data, base) {
		return nil, &ConceptRefusal{Code: RefuseAppendPrefix, Path: p.Path, Detail: "a side does not preserve the common base prefix"}
	}
	oursTail := p.Ours.Data[len(base):]
	theirsTail := p.Theirs.Data[len(base):]
	if len(base) > 0 && !bytes.HasSuffix(base, []byte("\n")) && len(oursTail)+len(theirsTail) > 0 {
		return nil, &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: p.Path, Detail: "base does not end at a line boundary"}
	}
	for _, tail := range [][]byte{oursTail, theirsTail} {
		if len(tail) > 0 && !bytes.HasSuffix(tail, []byte("\n")) {
			return nil, &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: p.Path, Detail: "appended section is not line-terminated"}
		}
		if fenceOpen(tail) {
			return nil, &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: p.Path, Detail: "appended section has an unbalanced code fence"}
		}
	}
	taken := map[string]bool{}
	for _, section := range [][]byte{base, oursTail, theirsTail} {
		for _, a := range headingAnchors(section) {
			if taken[a] {
				return nil, &ConceptRefusal{Code: RefuseAnchorAmbiguous, Path: p.Path, Detail: "duplicate glossary anchor " + a}
			}
			taken[a] = true
		}
	}

	out := make([]byte, 0, len(p.Ours.Data)+len(p.Theirs.Data))
	out = append(out, base...)
	out = append(out, oursTail...)
	out = append(out, theirsTail...)
	return out, nil
}

// fenceOpen reports whether a Markdown fence is left open at the end of data.
func fenceOpen(data []byte) bool {
	open := false
	for _, line := range strings.Split(string(data), "\n") {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "```") || strings.HasPrefix(t, "~~~") {
			open = !open
		}
	}
	return open
}

// headingAnchors returns the ATX heading anchors of data in document order, one
// entry per heading, so duplicates are visible to the caller.
func headingAnchors(data []byte) []string {
	var out []string
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "#") {
			continue
		}
		title := strings.TrimSpace(strings.TrimLeft(line, "#"))
		if title == "" {
			continue
		}
		var b strings.Builder
		for _, r := range strings.ToLower(title) {
			switch {
			case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '-', r == '_':
				b.WriteRune(r)
			case r == ' ':
				b.WriteRune('-')
			}
		}
		out = append(out, b.String())
	}
	return out
}

func blobEqual(a, b ConceptBlob) bool {
	return a.Exists == b.Exists && bytes.Equal(a.Data, b.Data)
}

func resolveFrom(p string, blob ConceptBlob, action ConceptAction) ConceptResolution {
	if !blob.Exists {
		return ConceptResolution{Path: p, Action: ConceptDelete}
	}
	return ConceptResolution{Path: p, Action: action, Data: blob.Data}
}
