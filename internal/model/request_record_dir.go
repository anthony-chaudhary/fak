package model

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	EnvHalogenRecordDir  = "HALOGEN_RECORD_DIR"
	EnvHalogenRecordText = "HALOGEN_RECORD_TEXT"
	EnvHalogenRecordGiB  = "HALOGEN_RECORD_GIB"
	EnvHalogenRecordDays = "HALOGEN_RECORD_DAYS"

	bytesPerGiB = int64(1024 * 1024 * 1024)
)

// RequestRecordPolicy defines directory, text capture, size cap, and age retention
// for persisted request records.
type RequestRecordPolicy struct {
	Dir        string
	RecordText bool
	MaxBytes   int64
	Retention  time.Duration
}

// SweepResult summarizes deletions performed during a request record sweep.
type SweepResult struct {
	RemovedByAge   int
	RemovedBySize  int
	BytesFreed     int64
	RemainingBytes int64
	RemainingFiles int
}

// ParseRequestRecordPolicy parses HALOGEN_RECORD_* environment variables via lookupEnv.
func ParseRequestRecordPolicy(lookupEnv func(string) (string, bool)) (RequestRecordPolicy, error) {
	var p RequestRecordPolicy
	if lookupEnv == nil {
		return p, nil
	}
	if dir, ok := lookupEnv(EnvHalogenRecordDir); ok {
		p.Dir = strings.TrimSpace(dir)
	}
	if rawText, ok := lookupEnv(EnvHalogenRecordText); ok && strings.TrimSpace(rawText) != "" {
		b, err := parseEnvBool(rawText)
		if err != nil {
			return p, fmt.Errorf("invalid %s=%q: %w", EnvHalogenRecordText, rawText, err)
		}
		p.RecordText = b
	}
	if rawGiB, ok := lookupEnv(EnvHalogenRecordGiB); ok && strings.TrimSpace(rawGiB) != "" {
		gib, err := strconv.ParseFloat(strings.TrimSpace(rawGiB), 64)
		if err != nil || gib < 0 {
			return p, fmt.Errorf("invalid %s=%q", EnvHalogenRecordGiB, rawGiB)
		}
		p.MaxBytes = int64(gib * float64(bytesPerGiB))
	}
	if rawDays, ok := lookupEnv(EnvHalogenRecordDays); ok && strings.TrimSpace(rawDays) != "" {
		days, err := strconv.Atoi(strings.TrimSpace(rawDays))
		if err != nil || days < 0 {
			return p, fmt.Errorf("invalid %s=%q", EnvHalogenRecordDays, rawDays)
		}
		p.Retention = time.Duration(days) * 24 * time.Hour
	}
	return p, nil
}

// RequestRecordPolicyFromEnv reads request record policy from process environment variables.
func RequestRecordPolicyFromEnv() (RequestRecordPolicy, error) {
	return ParseRequestRecordPolicy(os.LookupEnv)
}

func parseEnvBool(raw string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes", "on":
		return true, nil
	case "0", "false", "no", "off":
		return false, nil
	default:
		return false, fmt.Errorf("expected boolean")
	}
}

type recordFileEntry struct {
	path    string
	name    string
	size    int64
	modTime time.Time
}

// SweepRequestRecords enforces age retention and size cap on regular files in policy.Dir.
// Files expired by Retention are removed first; if total bytes still exceed MaxBytes,
// oldest files are removed until total bytes are within MaxBytes.
func SweepRequestRecords(policy RequestRecordPolicy, now time.Time) (SweepResult, error) {
	var res SweepResult
	if strings.TrimSpace(policy.Dir) == "" {
		return res, nil
	}
	entries, err := os.ReadDir(policy.Dir)
	if err != nil {
		if os.IsNotExist(err) {
			return res, nil
		}
		return res, err
	}

	var kept []recordFileEntry
	for _, entry := range entries {
		if !entry.Type().IsRegular() {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			return res, err
		}
		fullPath := filepath.Join(policy.Dir, entry.Name())
		if policy.Retention > 0 && now.Sub(info.ModTime()) > policy.Retention {
			if err := os.Remove(fullPath); err != nil && !os.IsNotExist(err) {
				return res, err
			}
			res.RemovedByAge++
			res.BytesFreed += info.Size()
			continue
		}
		kept = append(kept, recordFileEntry{
			path:    fullPath,
			name:    entry.Name(),
			size:    info.Size(),
			modTime: info.ModTime(),
		})
	}

	var totalBytes int64
	for _, f := range kept {
		totalBytes += f.size
	}

	if policy.MaxBytes > 0 && totalBytes > policy.MaxBytes {
		sort.Slice(kept, func(i, j int) bool {
			if !kept[i].modTime.Equal(kept[j].modTime) {
				return kept[i].modTime.Before(kept[j].modTime)
			}
			return kept[i].name < kept[j].name
		})
		idx := 0
		for idx < len(kept) && totalBytes > policy.MaxBytes {
			f := kept[idx]
			if err := os.Remove(f.path); err != nil && !os.IsNotExist(err) {
				return res, err
			}
			totalBytes -= f.size
			res.RemovedBySize++
			res.BytesFreed += f.size
			idx++
		}
		kept = kept[idx:]
	}

	res.RemainingFiles = len(kept)
	res.RemainingBytes = totalBytes
	return res, nil
}
