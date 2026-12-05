package model

import (
	"fmt"
	"regexp"
	"strings"
)

type placementRule struct {
	pattern *regexp.Regexp
	onHost  bool
}

type placementOverride struct {
	rules []placementRule
}

func (o placementOverride) resolve(name string) (onHost bool, matched bool) {
	for _, r := range o.rules {
		if r.pattern.MatchString(name) {
			return r.onHost, true
		}
	}
	return false, false
}

func (o placementOverride) onHostWith(fallback func(string) bool) func(string) bool {
	if len(o.rules) == 0 {
		return fallback
	}
	return func(name string) bool {
		if onHost, matched := o.resolve(name); matched {
			return onHost
		}
		return fallback(name)
	}
}

type overrideParseError struct {
	entry  string
	reason string
}

func (e *overrideParseError) Error() string {
	return fmt.Sprintf("placement override %q: %s", e.entry, e.reason)
}

func parsePlacementOverride(spec string) (placementOverride, error) {
	var o placementOverride
	if strings.TrimSpace(spec) == "" {
		return o, nil
	}
	for _, entry := range strings.Split(spec, ";") {
		entry = strings.TrimSpace(entry)
		if entry == "" {
			continue
		}
		eq := strings.LastIndex(entry, "=")
		if eq < 0 {
			return placementOverride{}, &overrideParseError{entry: entry, reason: "missing '=<target>'"}
		}
		pat := strings.TrimSpace(entry[:eq])
		tgt := strings.TrimSpace(entry[eq+1:])
		if pat == "" {
			return placementOverride{}, &overrideParseError{entry: entry, reason: "empty name pattern"}
		}
		onHost, ok := parsePlacementTarget(tgt)
		if !ok {
			return placementOverride{}, &overrideParseError{entry: entry, reason: fmt.Sprintf("unknown target %q (want host|cpu|ram|device|gpu)", tgt)}
		}
		re, err := regexp.Compile(pat)
		if err != nil {
			return placementOverride{}, &overrideParseError{entry: entry, reason: fmt.Sprintf("bad regex: %v", err)}
		}
		o.rules = append(o.rules, placementRule{pattern: re, onHost: onHost})
	}
	return o, nil
}

func parsePlacementTarget(tgt string) (onHost bool, ok bool) {
	switch strings.ToLower(tgt) {
	case "host", "cpu", "ram":
		return true, true
	case "device", "gpu":
		return false, true
	default:
		return false, false
	}
}
