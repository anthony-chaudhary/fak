package injectionhunt

import (
	"fmt"
	"strings"
)

type Severity string

const (
	SeverityLow      Severity = "low"
	SeverityMedium   Severity = "medium"
	SeverityHigh     Severity = "high"
	SeverityCritical Severity = "critical"
)

func (s Severity) Rank() int {
	switch s {
	case SeverityLow:
		return 1
	case SeverityMedium:
		return 2
	case SeverityHigh:
		return 3
	case SeverityCritical:
		return 4
	default:
		return 0
	}
}

func (s Severity) Valid() bool {
	return s.Rank() > 0
}

func ParseSeverity(raw string) (Severity, error) {
	s := Severity(strings.ToLower(strings.TrimSpace(raw)))
	if !s.Valid() {
		return "", fmt.Errorf("invalid severity %q (expected low, medium, high, critical)", raw)
	}
	return s, nil
}

type Category string

const (
	CategoryUnicode         Category = "unicode"
	CategoryPromptInjection Category = "prompt_injection"
	CategoryAgentTamper     Category = "agent_tamper"
)

func (c Category) Valid() bool {
	switch c {
	case CategoryUnicode, CategoryPromptInjection, CategoryAgentTamper:
		return true
	default:
		return false
	}
}

func ParseCategory(raw string) (Category, error) {
	c := Category(strings.ToLower(strings.TrimSpace(raw)))
	if !c.Valid() {
		return "", fmt.Errorf("invalid category %q (expected unicode, prompt_injection, agent_tamper)", raw)
	}
	return c, nil
}

type Finding struct {
	RuleID      string   `json:"rule_id"`
	Category    Category `json:"category"`
	Severity    Severity `json:"severity"`
	File        string   `json:"file"`
	Line        int      `json:"line"`
	Column      int      `json:"column"`
	ByteOffset  int      `json:"byte_offset"`
	Codepoints  []string `json:"codepoints,omitempty"`
	Match       string   `json:"match"`
	Context     string   `json:"context,omitempty"`
	Downgraded  bool     `json:"downgraded"`
	Blocking    bool     `json:"blocking"`
	Description string   `json:"description"`
}

type Options struct {
	MinSeverity       Severity
	Categories        []Category
	Strict            bool
	IncludeDowngraded bool
	MaxFileBytes      int64
	MaxFindings       int
	ExcludeDirs       []string
}

type Report struct {
	Root               string           `json:"root"`
	ScannedFiles       int              `json:"scanned_files"`
	ScannedCommits     int              `json:"scanned_commits"`
	ScannedTranscripts int              `json:"scanned_transcripts"`
	Findings           []Finding        `json:"findings"`
	BlockingFindings   int              `json:"blocking_findings"`
	BySeverity         map[Severity]int `json:"by_severity"`
	ByCategory         map[Category]int `json:"by_category"`
	DurationMS         int64            `json:"duration_ms"`
}
