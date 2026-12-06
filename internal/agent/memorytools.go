package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/memoryread"
	"github.com/anthony-chaudhary/fak/internal/memq"
)

const (
	ToolMemoryList   = "memory_list"
	ToolMemorySearch = "memory_search"
	ToolMemoryRead   = "memory_read"

	EngineMemory   = "agent.memory"
	RungNameMemory = "memorytools"

	memoryToolRank = 24

	defaultMemoryReadLimit  = 200
	maxMemoryReadLimit      = 500
	defaultMemorySearchLim  = 10
	maxMemorySearchLim      = 50
	maxMemorySnippetChars   = 300
	maxMemoryHeadingsPerDoc = 20
)

type memoryToolsState struct {
	root  string
	store string
}

type memoryNoteEntry struct {
	Name       string   `json:"name"`
	Path       string   `json:"path"`
	Title      string   `json:"title,omitempty"`
	Descriptor string   `json:"descriptor,omitempty"`
	Headings   []string `json:"headings,omitempty"`
	Bytes      int64    `json:"bytes"`
	Sealed     bool     `json:"sealed,omitempty"`
	Tombstoned bool     `json:"tombstoned,omitempty"`
}

type memorySearchMatch struct {
	Name    string `json:"name"`
	Path    string `json:"path"`
	Title   string `json:"title,omitempty"`
	Score   int    `json:"score"`
	Snippet string `json:"snippet"`
}

var (
	armedMemoryTools   atomic.Pointer[memoryToolsState]
	memoryGateOnce     sync.Once
	memoryEngineOnce   sync.Once
	activeMemoryEngine *memoryEngine
)

type memoryEngine struct{}

func (*memoryEngine) Caps() []abi.Capability { return nil }
func (*memoryEngine) WeightBearing() bool    { return false }

func (e *memoryEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, m := decodeCallArgs(ctx, c.Args)
	st := armedMemoryTools.Load()
	if st == nil {
		out, _ := json.Marshal(map[string]any{"error": "memory tools are unarmed"})
		return engineResult(ctx, c, body, out, true, EngineMemory), nil
	}

	switch c.Tool {
	case ToolMemoryList:
		out, isErr := e.execList(ctx, st)
		return engineResult(ctx, c, body, out, isErr, EngineMemory), nil
	case ToolMemorySearch:
		out, isErr := e.execSearch(ctx, st, m)
		return engineResult(ctx, c, body, out, isErr, EngineMemory), nil
	case ToolMemoryRead:
		out, isErr := e.execRead(ctx, st, m)
		return engineResult(ctx, c, body, out, isErr, EngineMemory), nil
	default:
		out, _ := json.Marshal(map[string]any{"error": fmt.Sprintf("unknown memory tool %q", c.Tool)})
		return engineResult(ctx, c, body, out, true, EngineMemory), nil
	}
}

func (*memoryEngine) execList(ctx context.Context, st *memoryToolsState) ([]byte, bool) {
	storeDir := memoryStoreDir(st.store)
	if storeDir == "" {
		out, _ := json.Marshal(map[string]any{
			"store": "",
			"notes": []memoryNoteEntry{},
			"count": 0,
		})
		return out, false
	}

	backend, err := memq.NewNotesBackend(st.store)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}
	cells, err := backend.Cells(ctx)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}

	notes := make([]memoryNoteEntry, 0, len(cells))
	for _, cell := range cells {
		notePath := cell.Attrs["source_path"]
		if notePath == "" {
			notePath = filepath.Join(storeDir, cell.ID)
		}
		entry := memoryNoteEntry{
			Name:       cell.ID,
			Path:       filepath.ToSlash(notePath),
			Title:      cell.Attrs["title"],
			Descriptor: cell.Descriptor,
			Bytes:      cell.Bytes,
			Sealed:     cell.Sealed,
			Tombstoned: cell.Tombstoned,
		}
		if !cell.Sealed && !cell.Tombstoned {
			if body, err := backend.Materialize(ctx, cell.ID); err == nil {
				entry.Headings = extractMarkdownHeadings(string(body), maxMemoryHeadingsPerDoc)
			}
		}
		notes = append(notes, entry)
	}

	var indexHeadings []string
	if rawIdx, err := os.ReadFile(filepath.Join(storeDir, memoryread.MemoryFile)); err == nil {
		indexHeadings = extractMarkdownHeadings(memoryread.StripFrontmatter(string(rawIdx)), maxMemoryHeadingsPerDoc)
	}

	out, _ := json.Marshal(map[string]any{
		"store":          filepath.ToSlash(storeDir),
		"index_headings": indexHeadings,
		"notes":          notes,
		"count":          len(notes),
	})
	return out, false
}

func (*memoryEngine) execSearch(ctx context.Context, st *memoryToolsState, m map[string]any) ([]byte, bool) {
	query, _ := m["query"].(string)
	query = strings.TrimSpace(query)
	if query == "" {
		out, _ := json.Marshal(map[string]any{"error": "missing required field: query"})
		return out, true
	}

	limit := intArg(m, "limit", defaultMemorySearchLim)
	if limit <= 0 {
		limit = defaultMemorySearchLim
	}
	if limit > maxMemorySearchLim {
		limit = maxMemorySearchLim
	}

	storeDir := memoryStoreDir(st.store)
	if storeDir == "" {
		out, _ := json.Marshal(map[string]any{
			"query":   query,
			"matches": []memorySearchMatch{},
			"count":   0,
		})
		return out, false
	}

	backend, err := memq.NewNotesBackend(st.store)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}
	cells, err := backend.Cells(ctx)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}

	terms := strings.Fields(strings.ToLower(query))
	lowerQuery := strings.ToLower(query)
	matches := make([]memorySearchMatch, 0, len(cells))

	for _, cell := range cells {
		if cell.Sealed || cell.Tombstoned {
			continue
		}
		bodyBytes, err := backend.Materialize(ctx, cell.ID)
		if err != nil {
			continue
		}
		body := string(bodyBytes)
		title := cell.Attrs["title"]
		score := scoreMemoryText(lowerQuery, terms, cell.ID, title, cell.Descriptor, body)
		if score <= 0 {
			continue
		}
		notePath := cell.Attrs["source_path"]
		if notePath == "" {
			notePath = filepath.Join(storeDir, cell.ID)
		}
		matches = append(matches, memorySearchMatch{
			Name:    cell.ID,
			Path:    filepath.ToSlash(notePath),
			Title:   title,
			Score:   score,
			Snippet: extractMemorySnippet(body, lowerQuery, terms, maxMemorySnippetChars),
		})
	}

	if len(cells) == 0 {
		idxPath := filepath.Join(storeDir, memoryread.MemoryFile)
		if rawIdx, err := os.ReadFile(idxPath); err == nil {
			if _, caught := ctxmmu.ScreenBytes(rawIdx); !caught {
				body := memoryread.StripFrontmatter(string(rawIdx))
				if score := scoreMemoryText(lowerQuery, terms, memoryread.MemoryFile, "MEMORY", "", body); score > 0 {
					matches = append(matches, memorySearchMatch{
						Name:    memoryread.MemoryFile,
						Path:    filepath.ToSlash(idxPath),
						Title:   "MEMORY",
						Score:   score,
						Snippet: extractMemorySnippet(body, lowerQuery, terms, maxMemorySnippetChars),
					})
				}
			}
		}
	}

	sort.Slice(matches, func(i, j int) bool {
		if matches[i].Score != matches[j].Score {
			return matches[i].Score > matches[j].Score
		}
		return matches[i].Name < matches[j].Name
	})
	if len(matches) > limit {
		matches = matches[:limit]
	}

	out, _ := json.Marshal(map[string]any{
		"query":   query,
		"matches": matches,
		"count":   len(matches),
	})
	return out, false
}

func (*memoryEngine) execRead(ctx context.Context, st *memoryToolsState, m map[string]any) ([]byte, bool) {
	name, _ := m["name"].(string)
	pathArg, _ := m["path"].(string)
	name = strings.TrimSpace(name)
	pathArg = strings.TrimSpace(pathArg)
	if name == "" && pathArg == "" {
		out, _ := json.Marshal(map[string]any{"error": "missing required field: name or path"})
		return out, true
	}

	storeDir := memoryStoreDir(st.store)
	if storeDir == "" {
		out, _ := json.Marshal(map[string]any{"error": "no memory store found"})
		return out, true
	}

	target := name
	if target == "" {
		target = pathArg
	}

	offset := intArg(m, "offset", 1)
	if offset < 1 {
		offset = 1
	}
	limit := intArg(m, "limit", defaultMemoryReadLimit)
	if limit <= 0 {
		limit = defaultMemoryReadLimit
	}
	if limit > maxMemoryReadLimit {
		limit = maxMemoryReadLimit
	}

	if isMemoryIndexTarget(storeDir, target) {
		idxPath := filepath.Join(storeDir, memoryread.MemoryFile)
		rawIdx, err := os.ReadFile(idxPath)
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return out, true
		}
		if _, caught := ctxmmu.ScreenBytes(rawIdx); caught {
			out, _ := json.Marshal(map[string]any{"error": memq.ErrSealed.Error()})
			return out, true
		}
		return marshalBoundedRead(memoryread.MemoryFile, filepath.ToSlash(idxPath), string(rawIdx), offset, limit), false
	}

	backend, err := memq.NewNotesBackend(st.store)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}
	cells, err := backend.Cells(ctx)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}

	matchedID, matchedPath, ok := resolveMemoryCellTarget(storeDir, cells, name, pathArg)
	if !ok {
		out, _ := json.Marshal(map[string]any{"error": fmt.Sprintf("memory note %q not found in store", target)})
		return out, true
	}

	bodyBytes, err := backend.Materialize(ctx, matchedID)
	if err != nil {
		out, _ := json.Marshal(map[string]any{"error": err.Error()})
		return out, true
	}

	return marshalBoundedRead(matchedID, filepath.ToSlash(matchedPath), string(bodyBytes), offset, limit), false
}

func marshalBoundedRead(name, path, content string, offset, limit int) []byte {
	lines := strings.Split(strings.TrimRight(content, "\n"), "\n")
	totalLines := len(lines)
	if content == "" {
		lines = nil
		totalLines = 0
	}

	startIdx := offset - 1
	if startIdx > totalLines {
		startIdx = totalLines
	}
	endIdx := startIdx + limit
	if endIdx > totalLines {
		endIdx = totalLines
	}
	truncated := endIdx < totalLines
	var slice []string
	if startIdx < endIdx {
		slice = lines[startIdx:endIdx]
	}

	out, _ := json.Marshal(map[string]any{
		"name":        name,
		"path":        path,
		"offset":      offset,
		"limit":       limit,
		"total_lines": totalLines,
		"truncated":   truncated,
		"content":     strings.Join(slice, "\n"),
	})
	return out
}

func resolveMemoryCellTarget(storeDir string, cells []memq.Cell, name, pathArg string) (string, string, bool) {
	candidates := make([]string, 0, 2)
	if name != "" {
		candidates = append(candidates, name)
	}
	if pathArg != "" {
		candidates = append(candidates, pathArg)
	}

	for _, cand := range candidates {
		cleanCand := filepath.Clean(cand)
		if filepath.IsAbs(cleanCand) {
			rel, err := filepath.Rel(storeDir, cleanCand)
			if err != nil || strings.HasPrefix(rel, "..") {
				continue
			}
			cleanCand = rel
		} else if strings.HasPrefix(cleanCand, "..") {
			continue
		}
		base := filepath.Base(cleanCand)
		lowerCand := strings.ToLower(cand)
		lowerBase := strings.ToLower(base)
		stemCand := strings.TrimSuffix(lowerBase, ".md")

		for _, cell := range cells {
			if cell.ID == cand || cell.ID == base || strings.ToLower(cell.ID) == lowerCand || strings.ToLower(cell.ID) == lowerBase {
				p := cell.Attrs["source_path"]
				if p == "" {
					p = filepath.Join(storeDir, cell.ID)
				}
				return cell.ID, p, true
			}
			if strings.TrimSuffix(strings.ToLower(cell.ID), ".md") == stemCand {
				p := cell.Attrs["source_path"]
				if p == "" {
					p = filepath.Join(storeDir, cell.ID)
				}
				return cell.ID, p, true
			}
		}
	}
	return "", "", false
}

func isMemoryIndexTarget(storeDir, target string) bool {
	if strings.EqualFold(target, memoryread.MemoryFile) || strings.EqualFold(target, "memory") {
		return true
	}
	clean := filepath.Clean(target)
	if filepath.IsAbs(clean) {
		return filepath.Clean(filepath.Join(storeDir, memoryread.MemoryFile)) == clean
	}
	return strings.EqualFold(filepath.Base(clean), memoryread.MemoryFile)
}

func memoryStoreDir(store string) string {
	store = strings.TrimSpace(store)
	if store == "" {
		return ""
	}
	if fi, err := os.Stat(store); err == nil && !fi.IsDir() {
		return filepath.Dir(store)
	}
	return store
}

func extractMarkdownHeadings(body string, maxHeadings int) []string {
	var headings []string
	for _, line := range strings.Split(body, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#") {
			headings = append(headings, trimmed)
			if len(headings) >= maxHeadings {
				break
			}
		}
	}
	return headings
}

func scoreMemoryText(lowerQuery string, terms []string, name, title, descriptor, body string) int {
	lName := strings.ToLower(name)
	lTitle := strings.ToLower(title)
	lDesc := strings.ToLower(descriptor)
	lBody := strings.ToLower(body)

	score := 0
	if strings.Contains(lName, lowerQuery) {
		score += 8
	}
	if strings.Contains(lTitle, lowerQuery) {
		score += 6
	}
	if strings.Contains(lDesc, lowerQuery) {
		score += 4
	}
	if strings.Contains(lBody, lowerQuery) {
		score += 4
	}
	for _, term := range terms {
		if strings.Contains(lName, term) {
			score += 3
		}
		if strings.Contains(lTitle, term) {
			score += 3
		}
		if strings.Contains(lDesc, term) {
			score += 2
		}
		if cnt := strings.Count(lBody, term); cnt > 0 {
			if cnt > 5 {
				cnt = 5
			}
			score += cnt
		}
	}
	return score
}

func extractMemorySnippet(body, lowerQuery string, terms []string, maxChars int) string {
	lines := strings.Split(body, "\n")
	bestLine := ""
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		lowerLine := strings.ToLower(trimmed)
		if strings.Contains(lowerLine, lowerQuery) {
			bestLine = trimmed
			break
		}
		if bestLine == "" {
			for _, term := range terms {
				if strings.Contains(lowerLine, term) {
					bestLine = trimmed
					break
				}
			}
		}
	}
	if bestLine == "" {
		bestLine = strings.TrimSpace(body)
	}
	if len(bestLine) > maxChars {
		return bestLine[:maxChars-3] + "..."
	}
	return bestLine
}

func intArg(m map[string]any, key string, def int) int {
	v, ok := m[key]
	if !ok {
		return def
	}
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case int64:
		return int(n)
	case json.Number:
		if i, err := n.Int64(); err == nil {
			return int(i)
		}
	}
	return def
}

type memoryToolGate struct{}

func (memoryToolGate) Caps() []abi.Capability { return nil }

func (memoryToolGate) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	if armedMemoryTools.Load() == nil {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameMemory}
	}
	switch c.Tool {
	case ToolMemoryList, ToolMemorySearch, ToolMemoryRead:
		c.Engine = EngineMemory
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameMemory}
	default:
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameMemory}
	}
}

func ArmMemoryTools(root, storeOverride string) ([]ToolDef, error) {
	resolved := memoryread.ResolveStore(root, storeOverride)
	armedMemoryTools.Store(&memoryToolsState{
		root:  root,
		store: resolved,
	})

	memoryEngineOnce.Do(func() {
		activeMemoryEngine = &memoryEngine{}
		abi.RegisterEngine(EngineMemory, activeMemoryEngine)
	})

	memoryGateOnce.Do(func() {
		abi.RegisterAdjudicator(memoryToolRank, memoryToolGate{})
	})

	return MemoryToolCatalog(), nil
}

func DisarmMemoryTools() {
	armedMemoryTools.Store(nil)
}

func MemoryToolCatalog() []ToolDef {
	if armedMemoryTools.Load() == nil {
		return nil
	}
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolMemoryList,
				Description: "List memory note names, paths, and headings in the workspace memory store.",
				Parameters:  rawSchema(`{"type":"object","properties":{}}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolMemorySearch,
				Description: "Search memory notes by keyword and return ranked snippets and note names.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "query": {"type": "string", "description": "Search keywords or phrase"},
    "limit": {"type": "integer", "description": "Maximum number of results to return"}
  },
  "required": ["query"]
}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolMemoryRead,
				Description: "Read a specific memory note by name or path, bounded by offset and limit lines.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "name": {"type": "string", "description": "Memory note name or filename"},
    "path": {"type": "string", "description": "Memory note path within the memory store"},
    "offset": {"type": "integer", "description": "1-based starting line offset"},
    "limit": {"type": "integer", "description": "Maximum number of lines to return"}
  }
}`),
			},
		},
	}
}

func memoryToolAllow() []string {
	if armedMemoryTools.Load() == nil {
		return nil
	}
	return []string{ToolMemoryList, ToolMemorySearch, ToolMemoryRead}
}

func memoryToolMeta(tool string) (map[string]string, bool) {
	if armedMemoryTools.Load() == nil {
		return nil, false
	}
	switch tool {
	case ToolMemoryList, ToolMemorySearch, ToolMemoryRead:
		return map[string]string{
			"readOnlyHint":   "true",
			"idempotentHint": "true",
			"consistency":    "BEST_EFFORT",
		}, true
	default:
		return nil, false
	}
}
