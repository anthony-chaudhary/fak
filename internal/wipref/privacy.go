package wipref

import (
	"fmt"
	"sort"
	"strings"
)

type PrivacyRow struct {
	Session    string       `json:"session"`
	Host       string       `json:"host"`
	DeltaBytes int64        `json:"delta_bytes,omitempty"`
	Class      PublishClass `json:"class"`
}

func SyncPrivacySummary(recs []RefRecord, maxDeltaBytes int64) []PrivacyRow {
	rows := make([]PrivacyRow, 0, len(recs))
	for _, r := range recs {
		sess := r.Stamp.SessionID
		if sess == "" {
			sess = SessionFromRef(r.Ref)
		}
		if sess == "" {
			continue
		}
		host := r.Stamp.Host
		if host == "" {
			host = HostUnknown
		}
		rows = append(rows, PrivacyRow{
			Session:    sess,
			Host:       host,
			DeltaBytes: r.Stamp.DeltaBytes,
			Class:      ClassifyPublish(r.Stamp, maxDeltaBytes),
		})
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].Session < rows[j].Session })
	return rows
}

func SyncPrivacyRequired(recs []RefRecord) bool {
	seen := map[string]bool{}
	for _, r := range recs {
		sess := r.Stamp.SessionID
		if sess == "" {
			sess = SessionFromRef(r.Ref)
		}
		if sess == "" {
			continue
		}
		seen[sess] = true
	}
	return len(seen) > 1
}

func FormatPrivacySummary(rows []PrivacyRow) string {
	var b strings.Builder
	fmt.Fprintf(&b, "about to publish %d session(s)' checkpoints:\n", len(rows))
	for _, r := range rows {
		size := "unmeasured"
		if r.DeltaBytes > 0 {
			size = fmt.Sprintf("%d bytes", r.DeltaBytes)
		}
		fmt.Fprintf(&b, "  %s  host=%s  %s  %s\n", r.Session, r.Host, r.Class, size)
	}
	return b.String()
}
