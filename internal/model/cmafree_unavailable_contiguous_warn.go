package model

import (
	"fmt"
	"strconv"
	"strings"
)

// MemInfoSnapshot holds memory availability fields parsed from /proc/meminfo.
type MemInfoSnapshot struct {
	MemAvailableKB int64
	CmaFreeKB      int64
}

// ParseProcMemInfo extracts MemAvailable and CmaFree (in KiB) from
// /proc/meminfo content.
func ParseProcMemInfo(content string) (MemInfoSnapshot, error) {
	var snap MemInfoSnapshot
	var sawAvailable bool
	for _, line := range strings.Split(content, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		colon := strings.IndexByte(line, ':')
		if colon <= 0 {
			continue
		}
		key := strings.TrimSpace(line[:colon])
		fields := strings.Fields(line[colon+1:])
		if len(fields) == 0 {
			continue
		}
		switch key {
		case "MemAvailable":
			v, err := strconv.ParseInt(fields[0], 10, 64)
			if err != nil || v < 0 {
				return MemInfoSnapshot{}, fmt.Errorf("invalid MemAvailable value %q", fields[0])
			}
			snap.MemAvailableKB = v
			sawAvailable = true
		case "CmaFree":
			v, err := strconv.ParseInt(fields[0], 10, 64)
			if err != nil || v < 0 {
				return MemInfoSnapshot{}, fmt.Errorf("invalid CmaFree value %q", fields[0])
			}
			snap.CmaFreeKB = v
		}
	}
	if !sawAvailable {
		return MemInfoSnapshot{}, fmt.Errorf("MemAvailable not found in meminfo")
	}
	return snap, nil
}

// EffectiveAvailableKB returns available memory in KiB after counting CmaFree
// as unavailable, clamped at 0.
func EffectiveAvailableKB(snap MemInfoSnapshot) int64 {
	if snap.MemAvailableKB <= snap.CmaFreeKB {
		return 0
	}
	return snap.MemAvailableKB - snap.CmaFreeKB
}

// ContiguousWarnLevel classifies a largest-contiguous-block measurement.
type ContiguousWarnLevel int

const (
	ContiguousLevelOK ContiguousWarnLevel = iota
	ContiguousLevelWarn
	ContiguousLevelCritical
)

// ContiguousWarnThresholds holds byte thresholds for contiguous-block memory
// warnings.
type ContiguousWarnThresholds struct {
	WarnBytes     int64
	CriticalBytes int64
}

// Evaluate classifies maxContiguousBytes against the configured thresholds.
func (t ContiguousWarnThresholds) Evaluate(maxContiguousBytes int64) ContiguousWarnLevel {
	if t.CriticalBytes > 0 && maxContiguousBytes < t.CriticalBytes {
		return ContiguousLevelCritical
	}
	if t.WarnBytes > 0 && maxContiguousBytes < t.WarnBytes {
		return ContiguousLevelWarn
	}
	return ContiguousLevelOK
}

// ParseContiguousWarnThresholds parses contiguous-block warn thresholds from
// either positional form ("<warn>[,<critical>]") or keyed form
// ("warn=<size>,critical=<size>"). Supported units: B, K/KB/KiB, M/MB/MiB,
// G/GB/GiB (bare integers are treated as bytes).
func ParseContiguousWarnThresholds(spec string) (ContiguousWarnThresholds, error) {
	trimmed := strings.TrimSpace(spec)
	if trimmed == "" {
		return ContiguousWarnThresholds{}, fmt.Errorf("empty contiguous warn thresholds")
	}
	parts := strings.Split(trimmed, ",")
	if len(parts) > 2 {
		return ContiguousWarnThresholds{}, fmt.Errorf("expected at most 2 threshold entries, got %d", len(parts))
	}

	var out ContiguousWarnThresholds
	var hasWarn, hasCrit bool
	for i, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			return ContiguousWarnThresholds{}, fmt.Errorf("empty threshold entry at index %d", i)
		}
		if eq := strings.IndexByte(part, '='); eq >= 0 {
			key := strings.ToLower(strings.TrimSpace(part[:eq]))
			val, err := parseByteSize(part[eq+1:])
			if err != nil {
				return ContiguousWarnThresholds{}, err
			}
			switch key {
			case "warn":
				out.WarnBytes = val
				hasWarn = true
			case "critical", "crit":
				out.CriticalBytes = val
				hasCrit = true
			default:
				return ContiguousWarnThresholds{}, fmt.Errorf("unknown threshold key %q", key)
			}
			continue
		}
		val, err := parseByteSize(part)
		if err != nil {
			return ContiguousWarnThresholds{}, err
		}
		if i == 0 && !hasWarn {
			out.WarnBytes = val
			hasWarn = true
		} else if !hasCrit {
			out.CriticalBytes = val
			hasCrit = true
		} else {
			return ContiguousWarnThresholds{}, fmt.Errorf("duplicate threshold entry %q", part)
		}
	}

	if hasWarn && hasCrit && out.WarnBytes > 0 && out.CriticalBytes > out.WarnBytes {
		return ContiguousWarnThresholds{}, fmt.Errorf("critical threshold (%d) must be <= warn threshold (%d)", out.CriticalBytes, out.WarnBytes)
	}
	return out, nil
}

func parseByteSize(raw string) (int64, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, fmt.Errorf("empty byte size")
	}
	cut := 0
	for cut < len(s) && s[cut] >= '0' && s[cut] <= '9' {
		cut++
	}
	if cut == 0 {
		return 0, fmt.Errorf("invalid byte size %q", raw)
	}
	num, err := strconv.ParseInt(s[:cut], 10, 64)
	if err != nil || num < 0 {
		return 0, fmt.Errorf("invalid byte size %q", raw)
	}
	unit := strings.ToUpper(strings.TrimSpace(s[cut:]))
	var mult int64
	switch unit {
	case "", "B":
		mult = 1
	case "K", "KB", "KIB":
		mult = 1024
	case "M", "MB", "MIB":
		mult = 1024 * 1024
	case "G", "GB", "GIB":
		mult = 1024 * 1024 * 1024
	default:
		return 0, fmt.Errorf("unknown byte unit %q in %q", unit, raw)
	}
	if num > (1<<62)/mult {
		return 0, fmt.Errorf("byte size %q overflows int64", raw)
	}
	return num * mult, nil
}
