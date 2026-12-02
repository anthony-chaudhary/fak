package agent

// SystemPlacement declares what a backend's chat template accepts about where system
// messages may sit. It is per-backend data, not a global rewrite: the default
// (SystemPlacementAny) forwards the transcript unchanged, so non-strict backends keep
// byte-identical cache prefixes. Only a backend that declares a leading-only template
// (Qwen-family jinja served by llama.cpp) opts into the late-system fold.
type SystemPlacement int

const (
	// SystemPlacementAny forwards system messages wherever the caller placed them.
	// This is the zero value and the default for every backend without a declaration.
	SystemPlacementAny SystemPlacement = iota
	// SystemPlacementLeadingOnly declares a strict template that rejects any system
	// message after the first non-system message. Late system messages are folded into
	// user turns (see foldLateSystemMessages) before the request leaves fak.
	SystemPlacementLeadingOnly
)

// String names the placement for logs and tests.
func (p SystemPlacement) String() string {
	switch p {
	case SystemPlacementLeadingOnly:
		return "leading_only"
	default:
		return "any"
	}
}

// placeSystemMessages applies a backend's declared placement to a transcript. It never
// mutates the caller's slice: the fold builds a new one.
func placeSystemMessages(messages []Message, p SystemPlacement) []Message {
	if p == SystemPlacementLeadingOnly {
		return foldLateSystemMessages(messages)
	}
	return messages
}
