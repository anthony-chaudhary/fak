package gateway

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/memq"
	"github.com/anthony-chaudhary/fak/internal/recall"
)

type MemoryRequest struct {
	Driver   string      `json:"driver,omitempty"`
	Query    *memq.Query `json:"query,omitempty"`
	Intent   string      `json:"intent,omitempty"`
	K        int         `json:"k,omitempty"`
	Budget   int64       `json:"budget,omitempty"`
	ImageDir string      `json:"image_dir,omitempty"`
	Apply    bool        `json:"apply,omitempty"`

	Backend          string `json:"backend,omitempty"`
	CodexHome        string `json:"codex_home,omitempty"`
	IncludeChronicle bool   `json:"include_chronicle,omitempty"`
}

func (r MemoryRequest) resolveQuery() (memq.Query, error) {
	if r.Query != nil {
		q := *r.Query
		if q.Intent == "" {
			q.Intent = r.Intent
		}
		return q, nil
	}
	if strings.TrimSpace(r.Driver) == "" {
		return memq.Query{}, errors.New("memory request needs a driver or an inline query")
	}
	d, ok := memq.Get(r.Driver)
	if !ok {
		return memq.Query{}, fmt.Errorf("unknown memory driver %q", r.Driver)
	}
	return d.Build(memq.Params{Intent: r.Intent, K: r.K, Budget: r.Budget}), nil
}

type MemoryDriverInfo struct {
	Name string    `json:"name"`
	Doc  string    `json:"doc"`
	Plan memq.Plan `json:"plan"`
}

// memoryDrivers lists every registered strategy with an example compiled plan.
func (s *Server) memoryDrivers() []MemoryDriverInfo {
	ds := memq.Drivers()
	out := make([]MemoryDriverInfo, 0, len(ds))
	for _, d := range ds {
		out = append(out, MemoryDriverInfo{Name: d.Name, Doc: d.Doc, Plan: memq.Explain(d.Build(memq.Params{Intent: "the task at hand"}))})
	}
	return out
}

// memoryExplain renders a request's query as a plan without touching any backend.
func (s *Server) memoryExplain(req MemoryRequest) (memq.Plan, error) {
	q, err := req.resolveQuery()
	if err != nil {
		return memq.Plan{}, err
	}
	return memq.Explain(q), nil
}

func (s *Server) memoryRun(ctx context.Context, req MemoryRequest) (memq.Result, error) {
	if req.Apply {
		return memq.Result{}, errors.New("fak_memory_run apply requires an act-bound lease")
	}
	q, err := req.resolveQuery()
	if err != nil {
		return memq.Result{}, err
	}
	var backend memq.Backend
	switch {
	case strings.TrimSpace(req.Backend) == "codex":
		home := strings.TrimSpace(req.CodexHome)
		if home == "" {
			home = strings.TrimSpace(os.Getenv("CODEX_HOME"))
		}
		b, err := memq.NewCodexBackend(home, req.IncludeChronicle)
		if err != nil {
			return memq.Result{}, fmt.Errorf("codex memories backend: %w", err)
		}
		backend = b
	case strings.TrimSpace(req.ImageDir) != "":
		dir := strings.TrimSpace(req.ImageDir)
		sess, err := recall.Load(dir)
		if err != nil {
			return memq.Result{}, fmt.Errorf("load core image: %w", err)
		}
		backend = memq.NewRecallBackend(sess, dir)
	default:
		backend = memq.NewDemoStore()
	}
	res, err := memq.Run(ctx, backend, q, memq.Caps{})
	if err != nil {
		return memq.Result{}, err
	}
	s.logf("gateway: memory run driver=%q backend=%q apply=%v image=%q rendered=%d effects=%d/%d",
		req.Driver, req.Backend, req.Apply, req.ImageDir, res.Stats.Rendered, res.Stats.EffectsApplied, res.Stats.EffectsProposed)
	return res, nil
}
