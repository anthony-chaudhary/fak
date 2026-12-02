package ctxmmu

import (
	"fmt"
	"go/parser"
	"go/token"
	"strings"
	"testing"
)

func TestSliceGoSymbol_Table(t *testing.T) {
	sampleSrc := []byte(`package sample

type Unrelated struct {
	X int
}

type Config struct {
	MaxWorkers int
}

type Service struct {
	cfg Config
}

// helperOne is a 1-hop callee.
func helperOne(c Config) int {
	secret := c.MaxWorkers * 2
	return secret + twoHop()
}

func twoHop() int {
	return 99
}

func unusedFunc() string {
	return "never_called"
}

// Run executes the service.
func (s *Service) Run(limit int) int {
	n := helperOne(s.cfg)
	return n + s.localCheck(limit)
}

func (s *Service) localCheck(v int) int {
	if v < 0 {
		return 0
	}
	return v
}
`)

	tests := []struct {
		name         string
		src          []byte
		symbol       string
		wantErr      bool
		wantContains []string
		wantExcludes []string
		checkParse   bool
	}{
		{
			name:    "method with pointer receiver syntax",
			src:     sampleSrc,
			symbol:  "(*Service).Run",
			wantErr: false,
			wantContains: []string{
				"package sample",
				"type Service struct",
				"type Config struct",
				"func helperOne(c Config) int",
				"func (s *Service) localCheck(v int) int",
				"func (s *Service) Run(limit int) int",
				"n := helperOne(s.cfg)",
			},
			wantExcludes: []string{
				"Unrelated",
				"unusedFunc",
				"twoHop()",
				"secret := c.MaxWorkers * 2",
				"if v < 0",
			},
			checkParse: true,
		},
		{
			name:    "method with Value.Method syntax",
			src:     sampleSrc,
			symbol:  "Service.Run",
			wantErr: false,
			wantContains: []string{
				"func (s *Service) Run(limit int) int",
				"func helperOne(c Config) int",
			},
			wantExcludes: []string{
				"Unrelated",
				"unusedFunc",
			},
			checkParse: true,
		},
		{
			name:    "top-level function",
			src:     sampleSrc,
			symbol:  "helperOne",
			wantErr: false,
			wantContains: []string{
				"type Config struct",
				"func twoHop() int",
				"func helperOne(c Config) int",
				"secret := c.MaxWorkers * 2",
			},
			wantExcludes: []string{
				"Service",
				"Unrelated",
				"return 99",
			},
			checkParse: true,
		},
		{
			name:    "symbol not found",
			src:     sampleSrc,
			symbol:  "DoesNotExist",
			wantErr: true,
		},
		{
			name:    "empty symbol",
			src:     sampleSrc,
			symbol:  "   ",
			wantErr: true,
		},
		{
			name:    "invalid syntax",
			src:     []byte("package broken\nfunc ( {\n"),
			symbol:  "broken",
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := SliceGoSymbol(tc.src, tc.symbol)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil (output=%q)", string(out))
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			got := string(out)
			if lines := sliceLineCount(out); lines > maxSliceLines {
				t.Errorf("expected <= %d lines, got %d", maxSliceLines, lines)
			}
			if tc.checkParse {
				fset := token.NewFileSet()
				if _, perr := parser.ParseFile(fset, "slice.go", out, parser.ParseComments); perr != nil {
					t.Fatalf("output failed to parse as Go: %v\n%s", perr, got)
				}
			}
			for _, sub := range tc.wantContains {
				if !strings.Contains(got, sub) {
					t.Errorf("expected output to contain %q\nGot:\n%s", sub, got)
				}
			}
			for _, sub := range tc.wantExcludes {
				if strings.Contains(got, sub) {
					t.Errorf("expected output NOT to contain %q\nGot:\n%s", sub, got)
				}
			}
		})
	}
}

func TestSliceGoSymbol_Bounded150Lines(t *testing.T) {
	var b strings.Builder
	b.WriteString("package big\n\n")

	// Generate 40 1-hop callees and a 180-line target function.
	for i := 0; i < 40; i++ {
		fmt.Fprintf(&b, "func callee%d(x int) int {\n\treturn x + %d\n}\n\n", i, i)
	}
	b.WriteString("func BigTarget(x int) int {\n")
	for i := 0; i < 40; i++ {
		fmt.Fprintf(&b, "\tx += callee%d(x)\n", i)
	}
	for i := 0; i < 140; i++ {
		fmt.Fprintf(&b, "\tx += %d\n", i)
	}
	b.WriteString("\treturn x\n}\n")

	out, err := SliceGoSymbol([]byte(b.String()), "BigTarget")
	if err != nil {
		t.Fatalf("SliceGoSymbol failed: %v", err)
	}
	if lines := sliceLineCount(out); lines > maxSliceLines {
		t.Fatalf("expected <= %d lines, got %d", maxSliceLines, lines)
	}
	if !strings.Contains(string(out), "func BigTarget(x int) int") {
		t.Errorf("expected target function signature in bounded slice")
	}
}
