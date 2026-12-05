package gateway

import "strconv"

const reasonPIIRedacted = "PII_REDACTED"

func redactedSpanWarn(n int, kind, reason, subject, posture string) string {
	if n <= 0 {
		return ""
	}
	span := "span"
	if n > 1 {
		span = "spans"
	}
	return "[fak] masked " + strconv.Itoa(n) + " " + kind + " " + span +
		" in a tool result (" + reason + ") — the rest of the output is intact and in context. " +
		"Warn-first default: your own output is not withheld, only " + subject + " is masked. " +
		"To hold the whole result instead, set the " + posture + "."
}

func piiRedactedWarn(n int) string {
	return redactedSpanWarn(n, "PII", reasonPIIRedacted,
		"the PII itself (email/phone/ID/card)", "fail_closed posture")
}
