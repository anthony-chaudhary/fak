package gateway

import (
	"regexp"
	"strings"
)

const forbiddenDetailMax = 240

var tokenShapedRe = regexp.MustCompile(`(?i)(sk-[a-z0-9-]{8,}|bearer\s+[a-z0-9._-]{8,}|[a-z0-9+/_-]{24,})`)

func scrubForbiddenDetail(body string) string {
	s := strings.Join(strings.Fields(body), " ")
	if s == "" {
		return ""
	}
	s = tokenShapedRe.ReplaceAllString(s, "[redacted]")
	if len(s) > forbiddenDetailMax {
		s = s[:forbiddenDetailMax] + "…"
	}
	return s
}
