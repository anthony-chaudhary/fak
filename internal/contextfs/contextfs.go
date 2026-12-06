package contextfs

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"path"
	"sort"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/memview"
)

type Kind string

const (
	KindResources Kind = "resources"
	KindMemories  Kind = "memories"
	KindSkills    Kind = "skills"
)

type Level string

const (
	LevelL0 Level = "L0"
	LevelL1 Level = "L1"
	LevelL2 Level = "L2"
)

type Durability string

const (
	DurabilityDurable   Durability = "durable"
	DurabilitySession   Durability = "session"
	DurabilityEphemeral Durability = "ephemeral"
)

const (
	Scheme         = "context"
	maxL0Bytes     = 160
	maxL1Bytes     = 512
	defaultDurable = DurabilitySession
)

var (
	ErrInvalidURI        = errors.New("contextfs: invalid URI")
	ErrUnsupportedScheme = errors.New("contextfs: unsupported URI scheme")
	ErrPathTraversal     = errors.New("contextfs: path traversal rejected")
	ErrCrossScope        = errors.New("contextfs: cross-scope access denied")
	ErrPolicyDenied      = errors.New("contextfs: policy or trust gate denied")
	ErrBudgetExceeded    = errors.New("contextfs: byte or token budget exceeded")
	ErrNotFound          = errors.New("contextfs: node not found")
)

type Scope struct {
	Account string `json:"account"`
	User    string `json:"user"`
	Agent   string `json:"agent"`
}

func (s Scope) Valid() bool {
	return validSegment(s.Account) && validSegment(s.User) && validSegment(s.Agent)
}

func (s Scope) Equal(other Scope) bool {
	return s.Account == other.Account && s.User == other.User && s.Agent == other.Agent
}

type URI struct {
	Raw       string `json:"raw"`
	Canonical string `json:"canonical"`
	Kind      Kind   `json:"kind"`
	Scope     Scope  `json:"scope"`
	Path      string `json:"path"`
}

func ParseURI(raw string) (URI, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return URI{}, fmt.Errorf("%w: empty URI", ErrInvalidURI)
	}
	if strings.ContainsRune(trimmed, 0) || strings.ContainsAny(trimmed, "\\?#") {
		return URI{}, fmt.Errorf("%w: disallowed character in %q", ErrPathTraversal, raw)
	}
	schemeEnd := strings.Index(trimmed, "://")
	if schemeEnd <= 0 {
		return URI{}, fmt.Errorf("%w: missing scheme in %q", ErrInvalidURI, raw)
	}
	scheme := strings.ToLower(trimmed[:schemeEnd])
	if scheme != Scheme {
		return URI{}, fmt.Errorf("%w: %q (expected %s://)", ErrUnsupportedScheme, scheme, Scheme)
	}
	rest := trimmed[schemeEnd+3:]
	parts := strings.Split(rest, "/")
	if len(parts) < 5 {
		return URI{}, fmt.Errorf("%w: expected context://<kind>/<account>/<user>/<agent>/<path>", ErrInvalidURI)
	}
	kind := Kind(strings.ToLower(parts[0]))
	switch kind {
	case KindResources, KindMemories, KindSkills:
	default:
		return URI{}, fmt.Errorf("%w: unknown kind %q", ErrInvalidURI, parts[0])
	}
	scope := Scope{Account: parts[1], User: parts[2], Agent: parts[3]}
	if !scope.Valid() {
		for _, seg := range []string{parts[1], parts[2], parts[3]} {
			if seg == "." || seg == ".." {
				return URI{}, fmt.Errorf("%w: scope segment %q", ErrPathTraversal, seg)
			}
		}
		return URI{}, fmt.Errorf("%w: invalid scope in %q", ErrInvalidURI, raw)
	}
	relSegs := parts[4:]
	for _, seg := range relSegs {
		if seg == "." || seg == ".." {
			return URI{}, fmt.Errorf("%w: segment %q", ErrPathTraversal, seg)
		}
		if !validSegment(seg) {
			return URI{}, fmt.Errorf("%w: invalid path segment %q", ErrInvalidURI, seg)
		}
	}
	rel := path.Clean(strings.Join(relSegs, "/"))
	if rel == "." || rel == ".." || strings.HasPrefix(rel, "../") {
		return URI{}, fmt.Errorf("%w: %q", ErrPathTraversal, raw)
	}
	canonical := fmt.Sprintf("%s://%s/%s/%s/%s/%s", Scheme, kind, scope.Account, scope.User, scope.Agent, rel)
	return URI{
		Raw:       raw,
		Canonical: canonical,
		Kind:      kind,
		Scope:     scope,
		Path:      rel,
	}, nil
}

func validSegment(seg string) bool {
	if seg == "" || seg == "." || seg == ".." {
		return false
	}
	for i := 0; i < len(seg); i++ {
		c := seg[i]
		if c < 0x20 || c == 0x7f || c == '/' || c == '\\' {
			return false
		}
	}
	return true
}

type WriteRequest struct {
	URI        string
	Caller     Scope
	Title      string
	Content    []byte
	Taint      abi.TaintLabel
	Durability Durability
	Producer   string
	Tags       []string
}

type NodeRecord struct {
	URI           URI
	Title         string
	Digest        string
	Bytes         int
	TokenEstimate int
	Taint         abi.TaintLabel
	Durability    Durability
	Producer      string
	Tags          []string
	Version       uint64
	L0            []byte
	L1            []byte
	Content       []byte
}

type WriteReceipt struct {
	CanonicalURI  string         `json:"canonical_uri"`
	Kind          Kind           `json:"kind"`
	Scope         Scope          `json:"scope"`
	Digest        string         `json:"digest"`
	Bytes         int            `json:"bytes"`
	TokenEstimate int            `json:"token_estimate"`
	Taint         abi.TaintLabel `json:"taint"`
	Durability    Durability     `json:"durability"`
	Producer      string         `json:"producer"`
	Version       uint64         `json:"version"`
}

type ReadRequest struct {
	URI          string
	Caller       Scope
	Level        Level
	BudgetBytes  int
	BudgetTokens int
	AllowTainted bool
	PolicyCheck  func(NodeRecord) error
}

type ReadReceipt struct {
	CanonicalURI    string         `json:"canonical_uri"`
	Kind            Kind           `json:"kind"`
	Scope           Scope          `json:"scope"`
	Level           Level          `json:"level"`
	Digest          string         `json:"digest"`
	ContentBytes    int            `json:"content_bytes"`
	ReturnedBytes   int            `json:"returned_bytes"`
	EstimatedTokens int            `json:"estimated_tokens"`
	Taint           abi.TaintLabel `json:"taint"`
	Durability      Durability     `json:"durability"`
	Producer        string         `json:"producer"`
	Version         uint64         `json:"version"`
}

type ReadResult struct {
	Content []byte
	View    memview.MemoryViewRecord
	Receipt ReadReceipt
}

type Store struct {
	mu    sync.RWMutex
	nodes map[string]NodeRecord
}

func NewStore() *Store {
	return &Store{nodes: make(map[string]NodeRecord)}
}

func (s *Store) Put(req WriteRequest) (WriteReceipt, error) {
	u, err := ParseURI(req.URI)
	if err != nil {
		return WriteReceipt{}, err
	}
	if !req.Caller.Valid() || !req.Caller.Equal(u.Scope) {
		return WriteReceipt{}, fmt.Errorf("%w: caller %+v cannot write %s", ErrCrossScope, req.Caller, u.Canonical)
	}
	dur := req.Durability
	if dur == "" {
		dur = defaultDurable
	}
	producer := strings.TrimSpace(req.Producer)
	if producer == "" {
		producer = "contextfs"
	}
	title := strings.TrimSpace(req.Title)
	if title == "" {
		title = path.Base(u.Path)
	}
	content := append([]byte(nil), req.Content...)
	sum := sha256.Sum256(content)
	digest := hex.EncodeToString(sum[:])

	s.mu.Lock()
	defer s.mu.Unlock()

	var version uint64 = 1
	if prev, exists := s.nodes[u.Canonical]; exists {
		version = prev.Version + 1
	}
	tags := append([]string(nil), req.Tags...)
	sort.Strings(tags)

	l0 := deriveL0(title, content)
	l1 := deriveL1(u, title, dur, digest, tags, content)
	rec := NodeRecord{
		URI:           u,
		Title:         title,
		Digest:        digest,
		Bytes:         len(content),
		TokenEstimate: estimateTokens(content),
		Taint:         req.Taint,
		Durability:    dur,
		Producer:      producer,
		Tags:          tags,
		Version:       version,
		L0:            l0,
		L1:            l1,
		Content:       content,
	}
	s.nodes[u.Canonical] = rec
	return WriteReceipt{
		CanonicalURI:  u.Canonical,
		Kind:          u.Kind,
		Scope:         u.Scope,
		Digest:        digest,
		Bytes:         rec.Bytes,
		TokenEstimate: rec.TokenEstimate,
		Taint:         rec.Taint,
		Durability:    rec.Durability,
		Producer:      rec.Producer,
		Version:       rec.Version,
	}, nil
}

func (s *Store) Read(req ReadRequest) (ReadResult, error) {
	u, err := ParseURI(req.URI)
	if err != nil {
		return ReadResult{}, err
	}
	if !req.Caller.Valid() || !req.Caller.Equal(u.Scope) {
		return ReadResult{}, fmt.Errorf("%w: caller %+v cannot read %s", ErrCrossScope, req.Caller, u.Canonical)
	}
	level := req.Level
	if level == "" {
		level = LevelL0
	}
	if level != LevelL0 && level != LevelL1 && level != LevelL2 {
		return ReadResult{}, fmt.Errorf("%w: unknown disclosure level %q", ErrInvalidURI, level)
	}

	s.mu.RLock()
	rec, ok := s.nodes[u.Canonical]
	s.mu.RUnlock()
	if !ok {
		return ReadResult{}, fmt.Errorf("%w: %s", ErrNotFound, u.Canonical)
	}
	if rec.Taint == abi.TaintQuarantined {
		return ReadResult{}, fmt.Errorf("%w: %s is quarantined", ErrPolicyDenied, u.Canonical)
	}
	if rec.Taint == abi.TaintTainted && !req.AllowTainted {
		return ReadResult{}, fmt.Errorf("%w: %s is tainted", ErrPolicyDenied, u.Canonical)
	}
	if req.PolicyCheck != nil {
		if err := req.PolicyCheck(cloneRecord(rec)); err != nil {
			return ReadResult{}, fmt.Errorf("%w: %v", ErrPolicyDenied, err)
		}
	}

	var payload []byte
	var viewKind memview.ViewKind
	switch level {
	case LevelL0:
		payload = append([]byte(nil), rec.L0...)
		viewKind = memview.KindSummary
	case LevelL1:
		payload = append([]byte(nil), rec.L1...)
		viewKind = memview.KindSummary
	case LevelL2:
		payload = append([]byte(nil), rec.Content...)
		viewKind = memview.KindSnippet
	}

	tokens := estimateTokens(payload)
	if req.BudgetBytes > 0 && len(payload) > req.BudgetBytes {
		return ReadResult{}, fmt.Errorf("%w: %s level %s requires %d bytes (budget %d)", ErrBudgetExceeded, u.Canonical, level, len(payload), req.BudgetBytes)
	}
	if req.BudgetTokens > 0 && tokens > req.BudgetTokens {
		return ReadResult{}, fmt.Errorf("%w: %s level %s requires %d tokens (budget %d)", ErrBudgetExceeded, u.Canonical, level, tokens, req.BudgetTokens)
	}

	spanLen := rec.Bytes
	if spanLen == 0 {
		spanLen = 1
	}
	view := memview.MemoryViewRecord{
		ID:           fmt.Sprintf("%s#%s@v%d", u.Canonical, level, rec.Version),
		Kind:         viewKind,
		Producer:     rec.Producer,
		Source:       memview.SourceSpan{Digest: rec.Digest, Offset: 0, Length: spanLen},
		Taint:        rec.Taint,
		Freshness:    rec.Version,
		Invalidation: memview.InvalidateOnDigestChange,
		Body:         payload,
	}
	return ReadResult{
		Content: payload,
		View:    view,
		Receipt: ReadReceipt{
			CanonicalURI:    u.Canonical,
			Kind:            u.Kind,
			Scope:           u.Scope,
			Level:           level,
			Digest:          rec.Digest,
			ContentBytes:    rec.Bytes,
			ReturnedBytes:   len(payload),
			EstimatedTokens: tokens,
			Taint:           rec.Taint,
			Durability:      rec.Durability,
			Producer:        rec.Producer,
			Version:         rec.Version,
		},
	}, nil
}

func cloneRecord(rec NodeRecord) NodeRecord {
	rec.Tags = append([]string(nil), rec.Tags...)
	rec.L0 = append([]byte(nil), rec.L0...)
	rec.L1 = append([]byte(nil), rec.L1...)
	rec.Content = append([]byte(nil), rec.Content...)
	return rec
}

func estimateTokens(b []byte) int {
	if len(b) == 0 {
		return 0
	}
	return (len(b) + 3) / 4
}

func deriveL0(title string, content []byte) []byte {
	line := firstNonEmptyLine(content)
	text := title
	if line != "" && line != title {
		text = title + ": " + line
	}
	return truncateUTF8Bytes([]byte(text), maxL0Bytes)
}

func deriveL1(u URI, title string, dur Durability, digest string, tags []string, content []byte) []byte {
	shortDigest := digest
	if len(shortDigest) > 12 {
		shortDigest = shortDigest[:12]
	}
	var b strings.Builder
	fmt.Fprintf(&b, "uri=%s\nkind=%s durability=%s digest=%s bytes=%d\ntitle=%s\n", u.Canonical, u.Kind, dur, shortDigest, len(content), title)
	if len(tags) > 0 {
		fmt.Fprintf(&b, "tags=%s\n", strings.Join(tags, ","))
	}
	preview := strings.TrimSpace(string(truncateUTF8Bytes(bytes.TrimSpace(content), 240)))
	if preview != "" {
		b.WriteString("preview=\n")
		b.WriteString(preview)
	}
	return truncateUTF8Bytes([]byte(b.String()), maxL1Bytes)
}

func firstNonEmptyLine(content []byte) string {
	for _, raw := range strings.Split(string(content), "\n") {
		s := strings.TrimSpace(raw)
		if s != "" {
			return s
		}
	}
	return ""
}

func truncateUTF8Bytes(b []byte, limit int) []byte {
	if limit <= 0 || len(b) <= limit {
		return append([]byte(nil), b...)
	}
	cut := limit
	for cut > 0 && (b[cut]&0xc0) == 0x80 {
		cut--
	}
	return append([]byte(nil), b[:cut]...)
}
