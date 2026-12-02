package safesync

import (
	"bytes"
	"fmt"
	"path"
	"path/filepath"
	"strings"
)

// ConceptPathKind classifies one registered path in a concept-artifact union.
type ConceptPathKind string

const (
	// ConceptGenerated is a canonical generated output (INDEX/README). It is never
	// byte-unioned; it is always regenerated from the merged tree and must match.
	ConceptGenerated ConceptPathKind = "generated"
	// ConceptAppendOnly is authored glossary text. Each side may only append whole sections.
	ConceptAppendOnly ConceptPathKind = "append-only"
	// ConceptSource is source or corpus content. It is byte-preserved and never merged.
	ConceptSource ConceptPathKind = "source"
)

// ConceptRefusalCode is the closed vocabulary of union refusals.
type ConceptRefusalCode string

const (
	RefuseStaleRef         ConceptRefusalCode = "STALE_REF"
	RefuseStaleIndex       ConceptRefusalCode = "STALE_INDEX"
	RefuseUnresolved       ConceptRefusalCode = "UNRESOLVED_REF"
	RefuseInvalidPath      ConceptRefusalCode = "INVALID_PATH"
	RefuseSymlink          ConceptRefusalCode = "SYMLINK_REFUSED"
	RefuseFileDirCollision ConceptRefusalCode = "FILE_DIR_COLLISION"
	RefuseSourceCollision  ConceptRefusalCode = "SOURCE_CORPUS_COLLISION"
	RefuseUnknownMarkdown  ConceptRefusalCode = "UNKNOWN_MARKDOWN_OVERLAP"
	RefuseMarkdownSyntax   ConceptRefusalCode = "UNKNOWN_MARKDOWN_SEMANTICS"
	RefuseAppendPrefix     ConceptRefusalCode = "APPEND_PREFIX_MISMATCH"
	RefuseAnchorAmbiguous  ConceptRefusalCode = "AMBIGUOUS_GLOSSARY_ANCHOR"
	RefuseGeneratorDrift   ConceptRefusalCode = "GENERATOR_DRIFT"
	// RefuseApplyUnsupported: the planner is review-only; no union apply step exists yet.
	RefuseApplyUnsupported ConceptRefusalCode = "CONCEPT_APPLY_UNSUPPORTED"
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

// ConceptBlob is one side of one path. Exists=false means absent in that tree.
type ConceptBlob struct {
	Exists  bool
	Symlink bool
	Data    []byte
}

// ConceptPathSpec registers one path in a concept-artifact union. The caller names
// the path and its kind only; the planner reads every blob from Git itself.
type ConceptPathSpec struct {
	Path string
	Kind ConceptPathKind
}

// ConceptGitReader is the read-only Git surface the planner derives every input from.
// The planner never trusts a tree or blob identity supplied by the caller.
type ConceptGitReader interface {
	// RevTree resolves a ref or revision to the tree of the commit it names.
	RevTree(rev string) (string, error)
	// IndexTree returns the tree id of the current index.
	IndexTree() (string, error)
	// Blob reads path from tree. Exists is false when the path is absent in that tree.
	Blob(tree, path string) (ConceptBlob, error)
}

// ConceptGenerator regenerates every generated output from the merged non-generated
// files, keyed by repo-relative path. It must be pure: same input, same output.
type ConceptGenerator func(merged map[string][]byte) (map[string][]byte, error)

// ConceptUnionInput names the refs to derive from and the observed tree ids the
// packet was read against. Any movement between the two refuses the union.
type ConceptUnionInput struct {
	// Repo is the repository used by the default Git reader when Git is nil.
	Repo string
	// Git overrides the default reader. Tests inject an in-memory reader here.
	Git ConceptGitReader

	BaseRef, OursRef, TheirsRef string

	ObservedBaseTree   string
	ObservedOursTree   string
	ObservedTheirsTree string
	ObservedIndexTree  string

	// GeneratorPath names the generator source. Its bytes must match on ours and theirs.
	GeneratorPath string
	// Generate regenerates generated outputs. Nil refuses any generated path.
	Generate ConceptGenerator

	Paths []ConceptPathSpec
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

// ConceptResolution is the planned outcome for one path. Data is nil for delete
// actions. For regenerate it holds the bytes regenerated from the merged tree.
type ConceptResolution struct {
	Path   string
	Action ConceptAction
	Data   []byte
}

// ConceptUnionPlan is the read-only result of PlanConceptUnion.
type ConceptUnionPlan struct {
	Resolutions []ConceptResolution
	// Trees are the derived tree ids the plan was computed from. The apply receipt
	// pins them so a resume refuses when any input moved.
	Trees ConceptTreeIDs
}

// conceptTrees holds the trees derived from refs and the index.
type conceptTrees struct {
	base, ours, theirs, index string
}

// conceptPathState holds one registered path with the blobs read from each tree.
type conceptPathState struct {
	ConceptPathSpec
	base, ours, theirs ConceptBlob
}

// PlanConceptUnion derives the exact union of two concept-artifact sides over a
// common base. Trees, blobs and generator pins are read from Git through the
// reader; caller-supplied identities are only compared, never trusted. It performs
// no ref, index or worktree writes. Any unknown shape refuses with a typed code.
func PlanConceptUnion(in ConceptUnionInput) (ConceptUnionPlan, error) {
	git, err := in.reader()
	if err != nil {
		return ConceptUnionPlan{}, err
	}
	trees, err := deriveConceptTrees(git, in)
	if err != nil {
		return ConceptUnionPlan{}, err
	}
	if err := checkConceptShape(in.Paths); err != nil {
		return ConceptUnionPlan{}, err
	}
	states, err := readConceptPaths(git, trees, in.Paths)
	if err != nil {
		return ConceptUnionPlan{}, err
	}

	var plan ConceptUnionPlan
	plan.Trees = ConceptTreeIDs{Base: trees.base, Ours: trees.ours, Theirs: trees.theirs, Index: trees.index}
	hasGenerated := false
	for _, s := range states {
		if s.Kind == ConceptGenerated {
			hasGenerated = true
		}
		res, err := planConceptPath(s)
		if err != nil {
			return ConceptUnionPlan{}, err
		}
		plan.Resolutions = append(plan.Resolutions, res)
	}
	if hasGenerated {
		if err := regenerateConceptOutputs(git, in, trees, states, plan.Resolutions); err != nil {
			return ConceptUnionPlan{}, err
		}
	}
	return plan, nil
}

// reader returns the Git reader for this input or refuses when none is bound.
func (in ConceptUnionInput) reader() (ConceptGitReader, error) {
	if in.Git != nil {
		return in.Git, nil
	}
	if in.Repo == "" {
		return nil, &ConceptRefusal{Code: RefuseUnresolved, Detail: "no Git reader or repository bound"}
	}
	return gitConceptReader{dir: in.Repo}, nil
}

// deriveConceptTrees resolves base, ours and theirs refs and the index from Git and
// refuses when any observed tree id moved since the packet was read.
func deriveConceptTrees(git ConceptGitReader, in ConceptUnionInput) (conceptTrees, error) {
	var t conceptTrees
	var err error
	if t.base, err = resolveConceptRef(git, in.BaseRef); err != nil {
		return t, err
	}
	if t.ours, err = resolveConceptRef(git, in.OursRef); err != nil {
		return t, err
	}
	if t.theirs, err = resolveConceptRef(git, in.TheirsRef); err != nil {
		return t, err
	}
	if t.base != in.ObservedBaseTree || t.ours != in.ObservedOursTree || t.theirs != in.ObservedTheirsTree {
		return t, &ConceptRefusal{Code: RefuseStaleRef, Detail: "base, ours or theirs tree moved since the packet was read"}
	}
	if t.index, err = git.IndexTree(); err != nil {
		return t, &ConceptRefusal{Code: RefuseUnresolved, Path: "index", Detail: err.Error()}
	}
	if t.index != in.ObservedIndexTree {
		return t, &ConceptRefusal{Code: RefuseStaleIndex, Detail: "index tree moved since the packet was read"}
	}
	return t, nil
}

func resolveConceptRef(git ConceptGitReader, ref string) (string, error) {
	if ref == "" {
		return "", &ConceptRefusal{Code: RefuseUnresolved, Detail: "empty ref"}
	}
	tree, err := git.RevTree(ref)
	if err != nil {
		return "", &ConceptRefusal{Code: RefuseUnresolved, Path: ref, Detail: err.Error()}
	}
	return tree, nil
}

// checkConceptShape enforces path shape, uniqueness and file/directory rules across
// the registered set before any blob is read.
func checkConceptShape(paths []ConceptPathSpec) error {
	seen := make(map[string]bool, len(paths))
	for _, p := range paths {
		if p.Path == "" || path.Clean(p.Path) != p.Path || path.IsAbs(p.Path) || strings.HasPrefix(p.Path, "../") || strings.Contains(p.Path, `\`) || !filepath.IsLocal(filepath.FromSlash(p.Path)) {
			return &ConceptRefusal{Code: RefuseInvalidPath, Path: p.Path, Detail: "path must be clean and repo-relative"}
		}
		if seen[p.Path] {
			return &ConceptRefusal{Code: RefuseSourceCollision, Path: p.Path, Detail: "path registered more than once"}
		}
		seen[p.Path] = true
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

// readConceptPaths reads base, ours and theirs bytes for every path from its derived
// tree and refuses symlinks on any side.
func readConceptPaths(git ConceptGitReader, trees conceptTrees, specs []ConceptPathSpec) ([]conceptPathState, error) {
	states := make([]conceptPathState, 0, len(specs))
	for _, spec := range specs {
		s := conceptPathState{ConceptPathSpec: spec}
		var err error
		if s.base, err = readConceptBlob(git, trees.base, spec.Path); err != nil {
			return nil, err
		}
		if s.ours, err = readConceptBlob(git, trees.ours, spec.Path); err != nil {
			return nil, err
		}
		if s.theirs, err = readConceptBlob(git, trees.theirs, spec.Path); err != nil {
			return nil, err
		}
		if s.base.Symlink || s.ours.Symlink || s.theirs.Symlink {
			return nil, &ConceptRefusal{Code: RefuseSymlink, Path: spec.Path, Detail: "symlinks are never unioned"}
		}
		states = append(states, s)
	}
	return states, nil
}

func readConceptBlob(git ConceptGitReader, tree, p string) (ConceptBlob, error) {
	blob, err := git.Blob(tree, p)
	if err != nil {
		if refusal, ok := err.(*ConceptRefusal); ok {
			return ConceptBlob{}, refusal
		}
		return ConceptBlob{}, &ConceptRefusal{Code: RefuseUnresolved, Path: p, Detail: err.Error()}
	}
	return blob, nil
}

// planConceptPath decides one path from its base, ours and theirs bytes. Generated
// outputs that changed on both sides are left for regenerateConceptOutputs.
func planConceptPath(s conceptPathState) (ConceptResolution, error) {
	if blobEqual(s.ours, s.theirs) {
		action := ConceptTakeOurs
		if blobEqual(s.base, s.ours) {
			action = ConceptUnchanged
		}
		if err := checkOneSidedAppendOnly(s, s.ours); err != nil {
			return ConceptResolution{}, err
		}
		return resolveFrom(s.Path, s.ours, action), nil
	}
	if blobEqual(s.base, s.ours) {
		if err := checkOneSidedAppendOnly(s, s.theirs); err != nil {
			return ConceptResolution{}, err
		}
		return resolveFrom(s.Path, s.theirs, ConceptTakeTheirs), nil
	}
	if blobEqual(s.base, s.theirs) {
		if err := checkOneSidedAppendOnly(s, s.ours); err != nil {
			return ConceptResolution{}, err
		}
		return resolveFrom(s.Path, s.ours, ConceptTakeOurs), nil
	}

	// Both sides changed differently from base.
	switch s.Kind {
	case ConceptGenerated:
		return ConceptResolution{Path: s.Path, Action: ConceptRegenerate}, nil
	case ConceptAppendOnly:
		data, err := unionAppendOnly(s)
		if err != nil {
			return ConceptResolution{}, err
		}
		return ConceptResolution{Path: s.Path, Action: ConceptAppendUnion, Data: data}, nil
	case ConceptSource:
		if strings.HasSuffix(s.Path, ".md") {
			return ConceptResolution{}, &ConceptRefusal{Code: RefuseUnknownMarkdown, Path: s.Path, Detail: "both sides changed an unregistered Markdown file"}
		}
		return ConceptResolution{}, &ConceptRefusal{Code: RefuseSourceCollision, Path: s.Path, Detail: "both sides changed source or corpus content"}
	}
	return ConceptResolution{}, &ConceptRefusal{Code: RefuseInvalidPath, Path: s.Path, Detail: "unknown path kind " + string(s.Kind)}
}

// checkOneSidedAppendOnly applies the append-only rules to a side that changed
// alone (or to the identical change on both sides). The changed bytes must extend
// the base byte-for-byte and the appended tail must be whole glossary sections, so
// a one-sided title rewrite or a deletion of authored glossary text refuses. An
// unchanged path, a base-less path and a non-append-only path pass through.
func checkOneSidedAppendOnly(s conceptPathState, changed ConceptBlob) error {
	if s.Kind != ConceptAppendOnly || !s.base.Exists || blobEqual(s.base, changed) {
		return nil
	}
	if !changed.Exists {
		return &ConceptRefusal{Code: RefuseAppendPrefix, Path: s.Path, Detail: "append-only path deleted on one side"}
	}
	base := s.base.Data
	if !bytes.HasPrefix(changed.Data, base) {
		return &ConceptRefusal{Code: RefuseAppendPrefix, Path: s.Path, Detail: "a side does not preserve the common base prefix"}
	}
	tail := changed.Data[len(base):]
	if len(base) > 0 && !bytes.HasSuffix(base, []byte("\n")) && len(tail) > 0 {
		return &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: s.Path, Detail: "base does not end at a line boundary"}
	}
	return checkWholeSections(s.Path, tail)
}

// regenerateConceptOutputs pins the generator on ours and theirs, regenerates every
// generated output from the merged non-generated tree, and refuses when a checked-in
// output differs from that regeneration.
func regenerateConceptOutputs(git ConceptGitReader, in ConceptUnionInput, trees conceptTrees, states []conceptPathState, resolutions []ConceptResolution) error {
	if in.Generate == nil {
		return &ConceptRefusal{Code: RefuseGeneratorDrift, Path: "generator", Detail: "no generator bound for generated outputs"}
	}
	if in.GeneratorPath != "" {
		ours, err := readConceptBlob(git, trees.ours, in.GeneratorPath)
		if err != nil {
			return err
		}
		theirs, err := readConceptBlob(git, trees.theirs, in.GeneratorPath)
		if err != nil {
			return err
		}
		if !blobEqual(ours, theirs) {
			return &ConceptRefusal{Code: RefuseGeneratorDrift, Path: in.GeneratorPath, Detail: "generator changed differently on ours and theirs; regeneration would not be exact"}
		}
	}

	merged := map[string][]byte{}
	for _, r := range resolutions {
		if r.Action == ConceptRegenerate || r.Action == ConceptDelete {
			continue
		}
		if kindOf(states, r.Path) == ConceptGenerated {
			continue
		}
		merged[r.Path] = r.Data
	}
	regen, err := in.Generate(merged)
	if err != nil {
		return &ConceptRefusal{Code: RefuseGeneratorDrift, Path: "generator", Detail: "regeneration failed: " + err.Error()}
	}

	for i := range resolutions {
		r := &resolutions[i]
		if kindOf(states, r.Path) != ConceptGenerated {
			continue
		}
		want, ok := regen[r.Path]
		if !ok {
			return &ConceptRefusal{Code: RefuseGeneratorDrift, Path: r.Path, Detail: "generator produced no output for this path"}
		}
		if r.Action == ConceptRegenerate {
			r.Data = want
			continue
		}
		if r.Action == ConceptDelete || !bytes.Equal(r.Data, want) {
			return &ConceptRefusal{Code: RefuseGeneratorDrift, Path: r.Path, Detail: "checked-in output differs from regeneration of the merged tree"}
		}
	}
	return nil
}

func kindOf(states []conceptPathState, p string) ConceptPathKind {
	for _, s := range states {
		if s.Path == p {
			return s.Kind
		}
	}
	return ""
}

// unionAppendOnly returns base followed by ours' appended sections and then theirs'
// appended sections. Both sides must extend base byte-for-byte. Each appended tail
// must be exactly whole glossary sections: it begins at a level-2-or-deeper heading,
// contains no level-1 title rewrite, is line-terminated, has balanced fences, and
// introduces no duplicate heading anchor.
func unionAppendOnly(s conceptPathState) ([]byte, error) {
	if !s.ours.Exists || !s.theirs.Exists {
		return nil, &ConceptRefusal{Code: RefuseAppendPrefix, Path: s.Path, Detail: "append-only path deleted on one side"}
	}
	base := s.base.Data
	if !bytes.HasPrefix(s.ours.Data, base) || !bytes.HasPrefix(s.theirs.Data, base) {
		return nil, &ConceptRefusal{Code: RefuseAppendPrefix, Path: s.Path, Detail: "a side does not preserve the common base prefix"}
	}
	oursTail := s.ours.Data[len(base):]
	theirsTail := s.theirs.Data[len(base):]
	if len(base) > 0 && !bytes.HasSuffix(base, []byte("\n")) && len(oursTail)+len(theirsTail) > 0 {
		return nil, &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: s.Path, Detail: "base does not end at a line boundary"}
	}
	for _, tail := range [][]byte{oursTail, theirsTail} {
		if err := checkWholeSections(s.Path, tail); err != nil {
			return nil, err
		}
	}
	taken := map[string]bool{}
	for _, section := range [][]byte{base, oursTail, theirsTail} {
		for _, a := range headingAnchors(section) {
			if taken[a] {
				return nil, &ConceptRefusal{Code: RefuseAnchorAmbiguous, Path: s.Path, Detail: "duplicate glossary anchor " + a}
			}
			taken[a] = true
		}
	}

	out := make([]byte, 0, len(base)+len(oursTail)+len(theirsTail))
	out = append(out, base...)
	out = append(out, oursTail...)
	out = append(out, theirsTail...)
	return out, nil
}

// checkWholeSections refuses an appended tail that is not a sequence of complete
// glossary sections.
func checkWholeSections(p string, tail []byte) error {
	if len(tail) == 0 {
		return nil
	}
	if !bytes.HasSuffix(tail, []byte("\n")) {
		return &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: p, Detail: "appended section is not line-terminated"}
	}
	if fenceOpen(tail) {
		return &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: p, Detail: "appended section has an unbalanced code fence"}
	}
	first := ""
	for _, line := range strings.Split(string(tail), "\n") {
		if strings.TrimSpace(line) != "" {
			first = line
			break
		}
	}
	if !strings.HasPrefix(first, "##") {
		return &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: p, Detail: "appended text does not start at a glossary section heading"}
	}
	for _, line := range strings.Split(string(tail), "\n") {
		if strings.HasPrefix(line, "# ") {
			return &ConceptRefusal{Code: RefuseMarkdownSyntax, Path: p, Detail: "appended text rewrites the document title"}
		}
	}
	return nil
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
