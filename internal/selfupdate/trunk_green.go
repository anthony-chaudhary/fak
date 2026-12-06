package selfupdate

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/selfinstall"
)

const (
	TrunkVerdictSchema        = "fak.trunk-green.v1"
	TrunkVerdictGreen         = "green"
	TrunkVerdictRed           = "red"
	trunkGreenLedgerEnv       = "FAK_TRUNK_GREEN_LEDGER"
	trunkGreenLedgerDefault   = ".fak/trunk-green.jsonl"
	defaultGreenAncestorDepth = 64
)

type TrunkVerdictRecord struct {
	Schema  string `json:"schema"`
	Ts      string `json:"ts,omitempty"`
	Commit  string `json:"commit"`
	Verdict string `json:"verdict"`
	Stage   string `json:"stage,omitempty"`
	Detail  string `json:"detail,omitempty"`
}

func TrunkGreenLedgerPath(repoRoot string) string {
	if p := strings.TrimSpace(os.Getenv(trunkGreenLedgerEnv)); p != "" {
		return p
	}
	r := strings.TrimSpace(repoRoot)
	if r == "" {
		return ""
	}
	return filepath.Join(r, filepath.FromSlash(trunkGreenLedgerDefault))
}

func isHexCommit40(s string) bool {
	if len(s) != 40 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') && (c < 'A' || c > 'F') {
			return false
		}
	}
	return true
}

func RecordTrunkVerdict(repoRoot, commit, verdict, stage, detail string, now time.Time) error {
	path := TrunkGreenLedgerPath(repoRoot)
	if path == "" {
		return nil
	}
	sha := strings.ToLower(strings.TrimSpace(commit))
	if !isHexCommit40(sha) {
		return nil
	}
	v := strings.ToLower(strings.TrimSpace(verdict))
	if v != TrunkVerdictGreen && v != TrunkVerdictRed {
		return nil
	}
	d := strings.TrimSpace(detail)
	if len(d) > 240 {
		d = d[:240]
	}
	rec := TrunkVerdictRecord{
		Schema:  TrunkVerdictSchema,
		Ts:      now.UTC().Format(time.RFC3339),
		Commit:  sha,
		Verdict: v,
		Stage:   strings.TrimSpace(stage),
		Detail:  d,
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	line, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	_, wErr := f.Write(line)
	cErr := f.Close()
	if wErr != nil {
		return wErr
	}
	return cErr
}

func LoadTrunkVerdicts(repoRoot string) (map[string]TrunkVerdictRecord, error) {
	path := TrunkGreenLedgerPath(repoRoot)
	if path == "" {
		return map[string]TrunkVerdictRecord{}, nil
	}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return map[string]TrunkVerdictRecord{}, nil
		}
		return nil, err
	}
	defer f.Close()

	out := make(map[string]TrunkVerdictRecord)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 16*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec TrunkVerdictRecord
		if json.Unmarshal([]byte(line), &rec) != nil || rec.Schema != TrunkVerdictSchema {
			continue
		}
		sha := strings.ToLower(strings.TrimSpace(rec.Commit))
		if !isHexCommit40(sha) {
			continue
		}
		rec.Commit = sha
		rec.Verdict = strings.ToLower(strings.TrimSpace(rec.Verdict))
		out[sha] = rec
	}
	if err := sc.Err(); err != nil {
		return out, err
	}
	return out, nil
}

func NewestGreenAncestor(ctx context.Context, runner selfinstall.Runner, repoRoot, headRev string, maxDepth int) (string, bool, error) {
	sha := strings.ToLower(strings.TrimSpace(headRev))
	if !isHexCommit40(sha) {
		return "", false, nil
	}
	verdicts, err := LoadTrunkVerdicts(repoRoot)
	if err != nil {
		return "", false, err
	}
	if len(verdicts) == 0 {
		return "", false, nil
	}
	if runner == nil {
		runner = selfinstall.RealRunner
	}
	if maxDepth <= 0 {
		maxDepth = defaultGreenAncestorDepth
	}
	out, ok := runner(ctx, repoRoot, "git", "rev-list", "--first-parent", "-n", itoa(maxDepth), sha)
	if !ok {
		return "", false, nil
	}
	for _, raw := range strings.Split(out, "\n") {
		cand := strings.ToLower(strings.TrimSpace(raw))
		if cand == "" || cand == sha || !isHexCommit40(cand) {
			continue
		}
		if rec, exists := verdicts[cand]; exists && rec.Verdict == TrunkVerdictGreen {
			return cand, true, nil
		}
	}
	return "", false, nil
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
