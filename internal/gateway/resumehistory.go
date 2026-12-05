package gateway

import (
	"bufio"
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/resume"
)

const resumeHistorySchema = "fak.resume-history.v1"

type ResumeHistoryRequest struct {
	Session     string `json:"session"`
	Ledger      string `json:"ledger"`
	MaxAttempts int    `json:"max_attempts"`
}

type ResumeHistoryReport struct {
	Schema      string                 `json:"schema"`
	Session     string                 `json:"session,omitempty"`
	LedgerPath  string                 `json:"ledger_path,omitempty"`
	Resolved    bool                   `json:"resolved"`
	Reason      string                 `json:"reason,omitempty"`
	Observation resume.SelfObservation `json:"observation"`
}

func (s *Server) ResumeHistoryFor(req ResumeHistoryRequest) ResumeHistoryReport {
	sid := strings.TrimSpace(req.Session)
	if sid == "" {
		sid = strings.TrimSpace(os.Getenv("CLAUDE_SESSION_ID"))
	}
	if sid == "" {
		sid = strings.TrimSpace(s.traceFor(""))
	}
	rep := ResumeHistoryReport{Schema: resumeHistorySchema, Session: sid}

	ledgerPath := strings.TrimSpace(req.Ledger)
	if ledgerPath == "" {
		ledgerPath = resolveResumeLedgerPath()
	}
	if ledgerPath == "" {
		// No ledger to read: fold the honest empty floor and say why, rather than guess a path.
		rep.Reason = "no resume ledger path resolvable — pass ledger, or set FLEET_REG_DIR/FLEET_STATE_DIR"
		rep.Observation = resume.FoldSelfObservation(resume.SelfFacts{Session: sid, MaxAttempts: req.MaxAttempts})
		return rep
	}
	rep.LedgerPath = ledgerPath
	rep.Resolved = true

	hist := readResumeLedgerHistory(ledgerPath)[sid]
	rep.Observation = resume.FoldSelfObservation(resume.SelfFacts{
		Session:     sid,
		History:     hist,
		Outcome:     resume.OutcomeUnknown,
		MaxAttempts: req.MaxAttempts,
	})
	return rep
}

func resolveResumeLedgerPath() string {
	if reg := strings.TrimSpace(os.Getenv("FLEET_REG_DIR")); reg != "" {
		return filepath.Join(reg, "resume_ledger.jsonl")
	}
	if v := strings.TrimSpace(os.Getenv("FLEET_STATE_DIR")); v != "" {
		return filepath.Join(v, "registry", "resume_ledger.jsonl")
	}
	if v := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); v != "" {
		cand := filepath.Join(v, "Fleet", "registry")
		if fi, err := os.Stat(cand); err == nil && fi.IsDir() {
			return filepath.Join(cand, "resume_ledger.jsonl")
		}
	}
	return ""
}

func readResumeLedgerHistory(path string) map[string][]resume.Attempt {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()

	type lrec struct {
		Ts             string `json:"ts"`
		Session        string `json:"session"`
		Phase          string `json:"phase"`
		Action         string `json:"action"`
		ManualOverride bool   `json:"manual_override"`
	}
	out := make(map[string][]resume.Attempt)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 1<<16), 1<<20)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var r lrec
		if json.Unmarshal(line, &r) != nil || r.Session == "" {
			continue
		}
		out[r.Session] = append(out[r.Session], resume.Attempt{
			UnixSeconds:    parseLedgerUnix(r.Ts),
			Phase:          r.Phase,
			Action:         r.Action,
			ManualOverride: r.ManualOverride,
		})
	}
	return out
}

func parseLedgerUnix(s string) int64 {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0
	}
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		return t.Unix()
	}
	if t, err := time.Parse(time.RFC3339Nano, s); err == nil {
		return t.Unix()
	}
	return 0
}
