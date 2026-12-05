package checkerpin

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

const ReasonCheckerTampered = "CHECKER_TAMPERED"

const (
	checkerAbsent     = "absent"
	checkerUnreadable = "unreadable"
)

type CheckerBaseline map[string]string

type CheckerDrift struct {
	Tampered bool     `json:"tampered"`
	Reason   string   `json:"reason,omitempty"`
	Changed  []string `json:"changed,omitempty"`
	Missing  []string `json:"missing,omitempty"`
	Appeared []string `json:"appeared,omitempty"`
}

func PinCheckers(root string, paths []string) (CheckerBaseline, error) {
	base := make(CheckerBaseline, len(paths))
	for _, rel := range paths {
		fp, err := fingerprint(root, rel)
		if err != nil {
			return nil, fmt.Errorf("pin checker %q: %w", rel, err)
		}
		base[filepath.ToSlash(rel)] = fp
	}
	return base, nil
}

func VerifyCheckers(root string, baseline CheckerBaseline) CheckerDrift {
	var d CheckerDrift
	keys := make([]string, 0, len(baseline))
	for k := range baseline {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, rel := range keys {
		want := baseline[rel]
		got, err := fingerprint(root, rel)
		if err != nil {
			got = checkerUnreadable
		}
		if got == want {
			continue
		}
		switch {
		case want != checkerAbsent && got == checkerAbsent:
			d.Missing = append(d.Missing, rel)
		case want == checkerAbsent && got != checkerAbsent:
			d.Appeared = append(d.Appeared, rel)
		default:
			d.Changed = append(d.Changed, rel)
		}
	}
	if len(d.Changed)+len(d.Missing)+len(d.Appeared) > 0 {
		d.Tampered = true
		d.Reason = ReasonCheckerTampered
	}
	return d
}

func GuardCheckerPin(root string, baseline CheckerBaseline) (reason string, refused bool) {
	if d := VerifyCheckers(root, baseline); d.Tampered {
		return d.Reason, true
	}
	return "", false
}

func fingerprint(root, rel string) (string, error) {
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
	if err != nil {
		if os.IsNotExist(err) {
			return checkerAbsent, nil
		}
		return checkerUnreadable, err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}
