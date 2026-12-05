package main

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/codetools"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

type ctxTargetList []string

func (l *ctxTargetList) String() string { return strings.Join(*l, ",") }

func (l *ctxTargetList) Set(v string) error {
	for _, part := range strings.Split(v, ",") {
		if part = strings.TrimSpace(part); part != "" {
			*l = append(*l, part)
		}
	}
	return nil
}

type ctxTarget struct {
	Path   string
	Symbol string
}

func parseCtxTarget(spec string) ctxTarget {
	spec = strings.TrimSpace(spec)
	if i := strings.LastIndex(spec, ":"); i > 0 && !strings.ContainsAny(spec[i+1:], `/\`) {
		return ctxTarget{Path: spec[:i], Symbol: strings.TrimSpace(spec[i+1:])}
	}
	return ctxTarget{Path: spec}
}

func testFileNameFor(path string) string {
	ext := filepath.Ext(path)
	base := strings.TrimSuffix(filepath.ToSlash(path), ext)
	return base + "_<topic>_test" + ext
}

func buildTicketContextPacket(ctx context.Context, root string, specs []string, maxLines int) (string, error) {
	if len(specs) == 0 {
		return "", nil
	}
	if maxLines <= 0 {
		maxLines = defaultCtxSliceMaxLines
	}
	ts, err := codetools.New(codetools.Config{Root: root})
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString("[fak ctx packet] Pre-populated Turn-1 context. Edit/Write directly with the fv1 version below as expected_version; skip orientation Read/Glob/Grep.\n")
	for _, spec := range specs {
		t := parseCtxTarget(spec)
		out, bad := ts.Read(ctx, ctxPacketJSON(map[string]string{"file_path": t.Path}))
		var res struct {
			FilePath string `json:"file_path"`
			Content  string `json:"content"`
			Version  string `json:"version"`
			Detail   string `json:"detail"`
			Code     string `json:"code"`
		}
		if err := json.Unmarshal(out, &res); err != nil || bad || res.Version == "" {
			fmt.Fprintf(&b, "\n== %s: unavailable (%s %s)\n", t.Path, res.Code, res.Detail)
			continue
		}
		fmt.Fprintf(&b, "\n== %s version=%s\n", res.FilePath, res.Version)
		if t.Symbol == "" {
			fmt.Fprintf(&b, "(no symbol given; Read this file with offset/limit when needed)\n")
		} else if slice, err := ctxmmu.SliceGoSymbol([]byte(res.Content), t.Symbol); err != nil {
			fmt.Fprintf(&b, "(slice %s failed: %v)\n", t.Symbol, err)
		} else {
			b.WriteString(boundSliceLines(string(slice), maxLines))
			if !strings.HasSuffix(b.String(), "\n") {
				b.WriteString("\n")
			}
		}
		if strings.HasSuffix(res.FilePath, ".go") && !strings.HasSuffix(res.FilePath, "_test.go") {
			fmt.Fprintf(&b, "regression test: put it in a NEW file such as %s (do not edit existing *_test.go).\n", testFileNameFor(res.FilePath))
		}
	}
	return b.String(), nil
}

func ctxPacketJSON(v any) []byte {
	raw, _ := json.Marshal(v)
	return raw
}

func prependTicketContextPacket(ctx context.Context, root string, specs []string, task string) string {
	packet, err := buildTicketContextPacket(ctx, root, specs, defaultCtxSliceMaxLines)
	if err != nil || packet == "" {
		return task
	}
	return packet + "\n" + task
}
