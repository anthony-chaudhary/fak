package canon

func isBidiControl(r rune) bool {
	switch {
	case r >= 0x202A && r <= 0x202E:
		return true
	case r >= 0x2066 && r <= 0x2069:
		return true
	case r == 0x200E || r == 0x200F || r == 0x061C:
		return true
	}
	return false
}

func hasBidiControl(s string) bool {
	for _, r := range s {
		if isBidiControl(r) {
			return true
		}
	}
	return false
}

func hasCanonicalPIIViewsExcept(raw, norm, dec, rev string, exemptClasses map[string]bool) bool {
	for _, view := range []string{norm, dec} {
		if HasPIIExcept([]byte(view), exemptClasses) {
			return true
		}
	}
	if hasBidiControl(raw) {
		return HasPIIExcept([]byte(rev), exemptClasses)
	}
	revExempt := make(map[string]bool, len(exemptClasses)+1)
	for k, v := range exemptClasses {
		if v {
			revExempt[k] = true
		}
	}
	revExempt[PIIClassEmail] = true
	return HasPIIExcept([]byte(rev), revExempt)
}
