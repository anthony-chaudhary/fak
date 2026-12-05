package ctxmmu

import (
	"encoding/hex"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

type PageKind uint8

const (
	PageKindUnknown PageKind = iota
	PageKindPrefixSystem
	PageKindPrefixTools
	PageKindUser
	PageKindAssistant
	PageKindToolCall
	PageKindToolResult
)

func (k PageKind) String() string {
	switch k {
	case PageKindPrefixSystem:
		return "system_prefix"
	case PageKindPrefixTools:
		return "tools_prefix"
	case PageKindUser:
		return "user"
	case PageKindAssistant:
		return "assistant"
	case PageKindToolCall:
		return "tool_call"
	case PageKindToolResult:
		return "tool_result"
	default:
		return "unknown"
	}
}

func (k PageKind) IsPrefix() bool {
	return k == PageKindPrefixSystem || k == PageKindPrefixTools
}

type Tombstone struct {
	Active         bool     `json:"active"`
	Ref            string   `json:"ref,omitempty"`
	Digest         [32]byte `json:"-"`
	OriginalBytes  int      `json:"original_bytes"`
	OriginalTokens int      `json:"original_tokens"`
	Tool           string   `json:"tool,omitempty"`
	Summary        string   `json:"summary,omitempty"`
}

func (t *Tombstone) HasRef() bool {
	return t.Ref != "" || t.Digest != [32]byte{}
}

func (t *Tombstone) RefString() string {
	if t.Ref != "" {
		return t.Ref
	}
	if t.Digest != [32]byte{} {
		return hex.EncodeToString(t.Digest[:])
	}
	return ""
}

type TokenPage struct {
	ID             uint64    `json:"id"`
	TurnIndex      int       `json:"turn_index"`
	Kind           PageKind  `json:"kind"`
	Role           string    `json:"role"`
	ToolName       string    `json:"tool_name,omitempty"`
	Content        []byte    `json:"-"`
	Tokens         int       `json:"tokens"`
	Resident       bool      `json:"resident"`
	Pinned         bool      `json:"pinned,omitempty"`
	IsContinuation bool      `json:"is_continuation,omitempty"`
	Reasoning      string    `json:"reasoning,omitempty"`
	Tombstone      Tombstone `json:"tombstone,omitempty"`
}

func (p *TokenPage) Reset() {
	buf := p.Content[:0]
	*p = TokenPage{
		Content: buf,
	}
}

const (
	DefaultWindowSizeK            = 4
	DefaultVerboseThresholdBytes  = 512
	DefaultVerboseThresholdTokens = 128
)

type CompactorConfig struct {
	WindowSizeK            int
	VerboseThresholdBytes  int
	VerboseThresholdTokens int
	GenerateSummary        bool
	CASPageOut             bool
	// Opt-in; requires explicit FileWindowTools matching toolbound WindowView format.
	DeduplicateFileWindows bool
	FileWindowTools        []string
	PageOutBackendID       string
	DiskStore              *blobfs.Store
}

type ScanReport struct {
	TotalPages        int `json:"total_pages"`
	TotalTokens       int `json:"total_tokens"`
	TotalBytes        int `json:"total_bytes"`
	PrefixPages       int `json:"prefix_pages"`
	PrefixTokens      int `json:"prefix_tokens"`
	MiddlePages       int `json:"middle_pages"`
	MiddleTokens      int `json:"middle_tokens"`
	ActivePages       int `json:"active_pages"`
	ActiveTokens      int `json:"active_tokens"`
	ReclaimablePages  int `json:"reclaimable_pages"`
	ReclaimableTokens int `json:"reclaimable_tokens"`
	ReclaimableBytes  int `json:"reclaimable_bytes"`
	InteractiveTurns  int `json:"interactive_turns"`
	ActiveWindowTurns int `json:"active_window_turns"`
}

type CompactionReport struct {
	BeforeTokens      int  `json:"before_tokens"`
	AfterTokens       int  `json:"after_tokens"`
	TokensReclaimed   int  `json:"tokens_reclaimed"`
	BeforeBytes       int  `json:"before_bytes"`
	AfterBytes        int  `json:"after_bytes"`
	BytesReclaimed    int  `json:"bytes_reclaimed"`
	TombstonesCreated int  `json:"tombstones_created"`
	PagesReclaimed    int  `json:"pages_reclaimed"`
	PrefixWarm        bool `json:"prefix_warm"`
	NoOp              bool `json:"no_op"`
}

type TokenPageFreelist struct {
	mu        sync.Mutex
	freelist  []*TokenPage
	maxFree   int
	allocated int64
	reclaimed int64
}

func NewTokenPageFreelist(capacity int) *TokenPageFreelist {
	if capacity <= 0 {
		capacity = 1024
	}
	return &TokenPageFreelist{
		freelist: make([]*TokenPage, 0, capacity),
		maxFree:  capacity,
	}
}

func (p *TokenPageFreelist) Get() *TokenPage {
	if p == nil {
		return &TokenPage{Content: make([]byte, 0, 4096), Resident: true}
	}
	p.mu.Lock()
	n := len(p.freelist)
	if n > 0 {
		page := p.freelist[n-1]
		p.freelist = p.freelist[:n-1]
		p.mu.Unlock()
		page.Reset()
		page.Resident = true
		return page
	}
	p.mu.Unlock()
	atomic.AddInt64(&p.allocated, 1)
	return &TokenPage{
		Content:  make([]byte, 0, 4096),
		Resident: true,
	}
}

func (p *TokenPageFreelist) Put(page *TokenPage) {
	if p == nil || page == nil {
		return
	}
	atomic.AddInt64(&p.reclaimed, 1)
	page.Reset()
	page.Resident = false
	p.mu.Lock()
	if len(p.freelist) < p.maxFree {
		p.freelist = append(p.freelist, page)
	}
	p.mu.Unlock()
}

func (p *TokenPageFreelist) Stats() (allocated, reclaimed int64, freeCount int) {
	if p == nil {
		return 0, 0, 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return atomic.LoadInt64(&p.allocated), atomic.LoadInt64(&p.reclaimed), len(p.freelist)
}
