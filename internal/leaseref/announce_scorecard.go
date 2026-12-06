package leaseref

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

const (
	AnnounceScorecardSchema  = "fak.leaseref-announce-scorecard/v1"
	AnnounceScorecardDebtKey = "leaseref_announce_debt"
)

type AnnounceOutcomeCounts struct {
	Success int `json:"success"`
	Refusal int `json:"refusal"`
	Error   int `json:"error"`
}

type AnnounceScorecardInput struct {
	Outcomes      AnnounceOutcomeCounts `json:"outcomes"`
	CommentBodies []string              `json:"comment_bodies,omitempty"`
	Sources       []string              `json:"sources,omitempty"`
}

var announceOutcomeLineRe = regexp.MustCompile(`ambient-announcement-outcomes\s+success=(\d+)\s+refusal=(\d+)\s+error=(\d+)`)

func ParseAnnounceOutcomeLines(text string) AnnounceOutcomeCounts {
	var counts AnnounceOutcomeCounts
	for _, line := range strings.Split(text, "\n") {
		if m := announceOutcomeLineRe.FindStringSubmatch(line); len(m) == 4 {
			s, _ := strconv.Atoi(m[1])
			r, _ := strconv.Atoi(m[2])
			e, _ := strconv.Atoi(m[3])
			counts.Success += s
			counts.Refusal += r
			counts.Error += e
			continue
		}
		trim := strings.TrimSpace(line)
		if !strings.HasPrefix(trim, "{") || !strings.Contains(trim, "success") {
			continue
		}
		var row struct {
			Success int `json:"success"`
			Refusal int `json:"refusal"`
			Error   int `json:"error"`
		}
		if err := json.Unmarshal([]byte(trim), &row); err == nil && (row.Success > 0 || row.Refusal > 0 || row.Error > 0) {
			counts.Success += row.Success
			counts.Refusal += row.Refusal
			counts.Error += row.Error
		}
	}
	return counts
}

func FoldAnnounceScorecard(in AnnounceScorecardInput) scorecard.Payload {
	var publicCount, legacyCount int
	holders := map[string]struct{}{}
	actions := map[string]struct{}{}
	for _, body := range in.CommentBodies {
		for _, rec := range scanAnnouncements(body) {
			if rec.Action != "" {
				actions[rec.Action] = struct{}{}
			}
			if rec.LeaseFingerprint != "" {
				publicCount++
				if rec.HolderFingerprint != "" {
					holders[rec.HolderFingerprint] = struct{}{}
				}
			} else if rec.LeaseID != "" {
				legacyCount++
				if rec.Holder != "" {
					holders[rec.Holder] = struct{}{}
				}
			}
		}
	}

	totalAnnounces := publicCount + legacyCount
	totalOutcomes := in.Outcomes.Success + in.Outcomes.Refusal + in.Outcomes.Error

	adoptionScore := 100.0
	var adoptionDefects, adoptionSoft []string
	adoptionDetail := "no announcement comments or outcomes observed yet"
	if totalAnnounces > 0 {
		adoptionScore = scorecard.Round1(100.0 * float64(publicCount) / float64(totalAnnounces))
		adoptionDetail = fmt.Sprintf("%d/%d parsed announcements use %s", publicCount, totalAnnounces, PublicAnnounceSchema)
		if legacyCount > 0 {
			adoptionDefects = append(adoptionDefects, fmt.Sprintf("%d unprojected %s announcement(s) detected (drift)", legacyCount, AnnounceSchema))
		}
	} else if totalOutcomes > 0 {
		adoptionDetail = fmt.Sprintf("%d ambient announcement outcome(s) logged (%d success, %d refusal, %d error)", totalOutcomes, in.Outcomes.Success, in.Outcomes.Refusal, in.Outcomes.Error)
		if in.Outcomes.Success == 0 {
			adoptionSoft = append(adoptionSoft, "no successful ambient announcements recorded in observed logs")
		}
	} else {
		adoptionSoft = append(adoptionSoft, "no ambient announcement comments or outcome logs observed")
	}

	activeAttempts := in.Outcomes.Success + in.Outcomes.Error
	deliveryScore := 100.0
	var deliveryDefects, deliverySoft []string
	deliveryDetail := "no active delivery attempts observed"
	if activeAttempts > 0 {
		deliveryScore = scorecard.Round1(100.0 * float64(in.Outcomes.Success) / float64(activeAttempts))
		deliveryDetail = fmt.Sprintf("%d/%d active announcement attempts succeeded (%d refusal/opt-out)", in.Outcomes.Success, activeAttempts, in.Outcomes.Refusal)
		if in.Outcomes.Error > 0 {
			deliveryDefects = append(deliveryDefects, fmt.Sprintf("%d ambient announcement projection/post error(s)", in.Outcomes.Error))
		}
	} else if in.Outcomes.Refusal > 0 {
		deliveryDetail = fmt.Sprintf("0 errors; %d opt-out/config refusal outcome(s)", in.Outcomes.Refusal)
		deliverySoft = append(deliverySoft, "all observed outcomes were expected opt-out/disabled states")
	} else {
		deliverySoft = append(deliverySoft, "no ambient announcement outcome lines observed")
	}

	envelopeScore := 100.0
	var envelopeDefects, envelopeSoft []string
	envelopeDetail := "no lifecycle transitions observed"
	if totalAnnounces > 0 {
		envelopeDetail = fmt.Sprintf("%d/3 lifecycle transitions, %d distinct holder(s)", len(actions), len(holders))
		if len(actions) < 3 {
			envelopeScore = scorecard.Round1(100.0 * float64(len(actions)) / 3.0)
			envelopeSoft = append(envelopeSoft, fmt.Sprintf("observed %d/3 lifecycle transitions (target: acquire, renew, release)", len(actions)))
		}
		if len(holders) < 2 {
			envelopeSoft = append(envelopeSoft, fmt.Sprintf("observed %d distinct holder(s) (target: >=2 machines)", len(holders)))
		}
	} else {
		envelopeSoft = append(envelopeSoft, "no parsed announcement bodies supplied")
	}

	kpis := []scorecard.KPI{
		{
			Key:     "public_safe_adoption",
			Group:   "adoption",
			Score:   adoptionScore,
			Detail:  adoptionDetail,
			Defects: adoptionDefects,
			Soft:    adoptionSoft,
		},
		{
			Key:     "delivery_health",
			Group:   "reliability",
			Score:   deliveryScore,
			Detail:  deliveryDetail,
			Defects: deliveryDefects,
			Soft:    deliverySoft,
		},
		{
			Key:     "lifecycle_envelope",
			Group:   "coverage",
			Score:   envelopeScore,
			Detail:  envelopeDetail,
			Defects: envelopeDefects,
			Soft:    envelopeSoft,
		},
	}

	seenActions := make([]string, 0, len(actions))
	for act := range actions {
		seenActions = append(seenActions, act)
	}
	sort.Strings(seenActions)

	extra := map[string]any{
		"public_announcements": publicCount,
		"legacy_announcements": legacyCount,
		"outcome_success":      in.Outcomes.Success,
		"outcome_refusal":      in.Outcomes.Refusal,
		"outcome_error":        in.Outcomes.Error,
		"distinct_holders":     len(holders),
		"transitions_seen":     len(actions),
		"lifecycle_actions":    seenActions,
	}
	if len(in.Sources) > 0 {
		extra["sources"] = append([]string(nil), in.Sources...)
	}

	return scorecard.Fold(AnnounceScorecardSchema, kpis, AnnounceScorecardDebtKey, nil, scorecard.Messages{
		Finding:         "ambient public-safe leaseref announcements carry unprojected schema drift or delivery errors",
		FindingClean:    "ambient public-safe leaseref announcements passed health and adoption checks",
		NextAction:      "verify FAK_LEASEREF_ANNOUNCE_KEY_FILE and re-project any legacy fak-leaseref-announce/1 records",
		NextActionClean: "keep ambient public-safe announcements clean with `make leaseref-announce-score`",
		ExtraCorpus:     extra,
		Grade:           scorecard.GradeStd,
	})
}

func loadCommentBodiesFile(path string) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var payload struct {
		Comments []struct {
			Body string `json:"body"`
		} `json:"comments"`
	}
	if json.Unmarshal(raw, &payload) == nil && len(payload.Comments) > 0 {
		out := make([]string, 0, len(payload.Comments))
		for _, c := range payload.Comments {
			out = append(out, c.Body)
		}
		return out, nil
	}
	return []string{string(raw)}, nil
}

func RunAnnounceScorecard(stdout, stderr io.Writer, argv []string, defaultRoot string) int {
	fs := flag.NewFlagSet("fak score leaseref-announce", flag.ContinueOnError)
	fs.SetOutput(stderr)
	logPath := fs.String("log", "", "path to stderr/ledger file carrying ambient-announcement-outcomes lines")
	commentsPath := fs.String("comments-file", "", "path to saved `gh issue view --json comments` payload or announcement text")
	asJSON := fs.Bool("json", false, "emit control-pane JSON payload")
	check := fs.Bool("check", false, "exit 1 when leaseref_announce_debt > 0")
	if err := fs.Parse(argv); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintf(stderr, "fak score leaseref-announce: unexpected argument %q\n", fs.Arg(0))
		return 2
	}

	var input AnnounceScorecardInput
	resolve := func(p string) string {
		if p == "" || filepath.IsAbs(p) || defaultRoot == "" {
			return p
		}
		if _, err := os.Stat(p); err == nil {
			return p
		}
		return filepath.Join(defaultRoot, p)
	}

	if *logPath != "" {
		p := resolve(*logPath)
		raw, err := os.ReadFile(p)
		if err != nil {
			fmt.Fprintf(stderr, "fak score leaseref-announce: read --log: %v\n", err)
			return 1
		}
		input.Outcomes = ParseAnnounceOutcomeLines(string(raw))
		input.Sources = append(input.Sources, p)
	}
	if *commentsPath != "" {
		p := resolve(*commentsPath)
		bodies, err := loadCommentBodiesFile(p)
		if err != nil {
			fmt.Fprintf(stderr, "fak score leaseref-announce: read --comments-file: %v\n", err)
			return 1
		}
		input.CommentBodies = append(input.CommentBodies, bodies...)
		input.Sources = append(input.Sources, p)
	}

	payload := FoldAnnounceScorecard(input)
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(payload); err != nil {
			fmt.Fprintf(stderr, "fak score leaseref-announce: encode json: %v\n", err)
			return 1
		}
	} else {
		fmt.Fprintf(stdout, "leaseref-announce: grade=%v score=%v debt=%v ok=%t (%s)\n",
			payload.Corpus["grade"], payload.Corpus["score"], payload.Corpus[AnnounceScorecardDebtKey], payload.OK, payload.Reason)
	}
	if *check && !payload.OK {
		return 1
	}
	return 0
}
