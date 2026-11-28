package readmenext

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// HeadlinesFile mirrors docs/benchmarks/published/HEADLINES.json.
type HeadlinesFile struct {
	Schema    string        `json:"schema"`
	Generator string        `json:"generator"`
	Rows      []HeadlineRow `json:"rows"`
}

// HeadlineRow represents one published benchmark headline entry.
type HeadlineRow struct {
	ID              string   `json:"id"`
	Kind            string   `json:"kind"`
	Metric          string   `json:"metric"`
	Unit            string   `json:"unit"`
	HigherIsBetter  bool     `json:"higher_is_better"`
	Value           float64  `json:"value"`
	DisplayDecimals int      `json:"display_decimals"`
	ComparatorValue *float64 `json:"comparator_value"`
	HWClass         string   `json:"hw_class"`
	FakCommit       string   `json:"fak_commit"`
	Campaign        string   `json:"campaign"`
}

// SyncHeadlinesOptions configures syncing hero sweep panels from HEADLINES.json.
type SyncHeadlinesOptions struct {
	HeadlinesPath string
	HeroDataPath  string
	ReadmePath    string
	Date          string
	MinDeltaPct   float64
	Apply         bool
	Force         bool
}

// SyncHeadlinesOutcome summarizes bound panel evaluations and applied updates.
type SyncHeadlinesOutcome struct {
	Applied       bool            `json:"applied"`
	Date          string          `json:"date"`
	BoundPanels   int             `json:"bound_panels"`
	UpdatedPanels []RecordOutcome `json:"updated_panels,omitempty"`
	SkippedPanels []RecordOutcome `json:"skipped_panels,omitempty"`
	UpdatedFiles  []string        `json:"updated_files,omitempty"`
}

var reReadmeVerifiedDate = regexp.MustCompile(`(<!--\s*readme-verified:\s*)(\d{4}-\d{2}-\d{2})`)

// SyncHeadlines compares panels carrying headline_id against HEADLINES.json and,
// when Apply is true, updates hero_sweep.data.json and README.md's freshness date.
func SyncHeadlines(repoRoot string, opts SyncHeadlinesOptions) (*SyncHeadlinesOutcome, error) {
	headlinesRel := opts.HeadlinesPath
	if headlinesRel == "" {
		headlinesRel = DefaultHeadlinesPath
	}
	heroRel := opts.HeroDataPath
	if heroRel == "" {
		heroRel = DefaultHeroSweepDataPath
	}
	readmeRel := opts.ReadmePath
	if readmeRel == "" {
		readmeRel = DefaultReadmePath
	}
	dateStr := strings.TrimSpace(opts.Date)
	if dateStr == "" {
		dateStr = time.Now().UTC().Format("2006-01-02")
	}
	if _, err := time.Parse("2006-01-02", dateStr); err != nil {
		return nil, fmt.Errorf("invalid date %q: expected YYYY-MM-DD", dateStr)
	}
	minDelta := opts.MinDeltaPct
	if minDelta <= 0 {
		minDelta = DefaultMinDeltaPct
	}

	headlinesAbs := filepath.Join(repoRoot, headlinesRel)
	hBytes, err := os.ReadFile(headlinesAbs)
	if err != nil {
		return nil, fmt.Errorf("read headlines %s: %w", headlinesRel, err)
	}
	var headlines HeadlinesFile
	if err := json.Unmarshal(hBytes, &headlines); err != nil {
		return nil, fmt.Errorf("parse headlines %s: %w", headlinesRel, err)
	}
	byID := make(map[string]HeadlineRow, len(headlines.Rows))
	for _, r := range headlines.Rows {
		if r.ID != "" {
			byID[r.ID] = r
		}
	}

	heroAbs := filepath.Join(repoRoot, heroRel)
	heroBytes, err := os.ReadFile(heroAbs)
	if err != nil {
		return nil, fmt.Errorf("read hero sweep %s: %w", heroRel, err)
	}
	var sweep HeroSweepFile
	if err := json.Unmarshal(heroBytes, &sweep); err != nil {
		return nil, fmt.Errorf("parse hero sweep %s: %w", heroRel, err)
	}

	outcome := &SyncHeadlinesOutcome{
		Applied: opts.Apply,
		Date:    dateStr,
	}

	for i := range sweep.Panels {
		p := &sweep.Panels[i]
		if strings.TrimSpace(p.HeadlineID) == "" {
			continue
		}
		outcome.BoundPanels++
		row, ok := byID[p.HeadlineID]
		if !ok {
			outcome.SkippedPanels = append(outcome.SkippedPanels, RecordOutcome{
				Panel:      p.Name,
				Skipped:    true,
				SkipReason: fmt.Sprintf("headline_id %q not found in %s", p.HeadlineID, headlinesRel),
			})
			continue
		}
		fakIdx := findFakBarIndex(*p)
		if fakIdx < 0 {
			outcome.SkippedPanels = append(outcome.SkippedPanels, RecordOutcome{
				Panel:      p.Name,
				Skipped:    true,
				SkipReason: "panel has no fak bar",
			})
			continue
		}

		priorVal := p.Bars[fakIdx].V
		newVal := row.Value
		lowerIsBetter := p.LowerIsBetter || !row.HigherIsBetter
		var beat bool
		var deltaPct float64
		if lowerIsBetter {
			beat = newVal < priorVal
			if priorVal > 0 {
				deltaPct = (priorVal - newVal) / priorVal * 100.0
			}
		} else {
			beat = newVal > priorVal
			if priorVal > 0 {
				deltaPct = (newVal - priorVal) / priorVal * 100.0
			}
		}
		material := beat && deltaPct >= minDelta
		rec := RecordOutcome{
			Panel:         p.Name,
			Material:      material,
			Beat:          beat,
			PriorValue:    priorVal,
			NewValue:      newVal,
			DeltaPct:      deltaPct,
			LowerIsBetter: lowerIsBetter,
		}

		if !opts.Force && !material {
			rec.Skipped = true
			if !beat {
				rec.SkipReason = "headline value does not beat prior panel value"
			} else {
				rec.SkipReason = fmt.Sprintf("improvement %.2f%% is below materiality floor %.2f%%", deltaPct, minDelta)
			}
			outcome.SkippedPanels = append(outcome.SkippedPanels, rec)
			continue
		}

		if opts.Apply {
			p.Bars[fakIdx].V = newVal
			p.Bars[fakIdx].Label = formatBarLabel(p.Bars[fakIdx].Label, newVal)
			if strings.TrimSpace(row.FakCommit) != "" {
				p.Commit = strings.TrimSpace(row.FakCommit)
			}
			if row.ComparatorValue != nil {
				for j := range p.Bars {
					if j != fakIdx && !p.Bars[j].Subject {
						p.Bars[j].V = *row.ComparatorValue
						p.Bars[j].Label = formatBarLabel(p.Bars[j].Label, *row.ComparatorValue)
						break
					}
				}
			}
			if newVal > p.YMax*0.92 {
				p.YMax = newVal * 1.15
			}
		}
		outcome.UpdatedPanels = append(outcome.UpdatedPanels, rec)
	}

	if opts.Apply && len(outcome.UpdatedPanels) > 0 {
		sweep.Meta.AsOf = dateStr
		if reISODateTrailing.MatchString(sweep.Kicker) {
			sweep.Kicker = reISODateTrailing.ReplaceAllString(sweep.Kicker, dateStr)
		}
		outBytes, err := json.MarshalIndent(&sweep, "", "  ")
		if err != nil {
			return nil, fmt.Errorf("marshal hero sweep: %w", err)
		}
		outBytes = append(outBytes, '\n')
		if err := os.WriteFile(heroAbs, outBytes, 0o644); err != nil {
			return nil, fmt.Errorf("write hero sweep %s: %w", heroRel, err)
		}
		outcome.UpdatedFiles = append(outcome.UpdatedFiles, heroRel)

		readmeAbs := filepath.Join(repoRoot, readmeRel)
		if rBytes, err := os.ReadFile(readmeAbs); err == nil {
			updated := reReadmeVerifiedDate.ReplaceAllString(string(rBytes), "${1}"+dateStr)
			if updated != string(rBytes) {
				if err := os.WriteFile(readmeAbs, []byte(updated), 0o644); err != nil {
					return nil, fmt.Errorf("write %s: %w", readmeRel, err)
				}
				outcome.UpdatedFiles = append(outcome.UpdatedFiles, readmeRel)
			}
		}
	}

	return outcome, nil
}
