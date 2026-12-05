package ctxmmu

import "regexp"

type SituationalKind int

const (
	SituationalNone SituationalKind = iota
	SituationalTimestamp
	SituationalCurrentStep
	SituationalMood
	SituationalOther
)

func (k SituationalKind) String() string {
	switch k {
	case SituationalNone:
		return "none"
	case SituationalTimestamp:
		return "timestamp"
	case SituationalCurrentStep:
		return "current-step"
	case SituationalMood:
		return "mood"
	case SituationalOther:
		return "other"
	default:
		return "other"
	}
}

var currentStepFrame = regexp.MustCompile(`(?i)\b(i'?m on step|we'?re on step|on step \d+|current step|step \d+ of)\b`)

var moodFrame = regexp.MustCompile(`(?i)\bi'?m (?:feeling )?(tired|exhausted|frustrated|stressed|anxious|overwhelmed|in a hurry|irritated|annoyed)\b|\bi am (?:feeling )?(tired|exhausted|frustrated|stressed|anxious|overwhelmed|irritated|annoyed)\b`)

func ClassifySituational(text string) SituationalKind {
	if ClassifyText("", text) == DurabilityDurable {
		return SituationalNone
	}
	switch {
	case currentStepFrame.MatchString(text):
		return SituationalCurrentStep
	case moodFrame.MatchString(text):
		return SituationalMood
	case turnFrame.MatchString(text):
		return SituationalTimestamp
	default:
		return SituationalOther
	}
}

type Reclassification int

const (
	ReclassifyNone Reclassification = iota
	ReclassifyExplicitConsent
	ReclassifyUserConfirmed
	ReclassifyEstablishedPattern
)

type EphemeralGateOutcome struct {
	Allowed          bool
	Situational      SituationalKind
	Reclassification Reclassification
	Reason           string
}

func GateEphemeral(text string, reclass Reclassification) EphemeralGateOutcome {
	kind := ClassifySituational(text)
	if kind == SituationalNone {
		return EphemeralGateOutcome{
			Allowed:          true,
			Situational:      kind,
			Reclassification: reclass,
			Reason:           "not situational: classified durable on its own tense",
		}
	}
	if reclass != ReclassifyNone {
		return EphemeralGateOutcome{
			Allowed:          true,
			Situational:      kind,
			Reclassification: reclass,
			Reason:           kind.String() + "-class observation allowed via explicit reclassification (" + reclass.String() + ")",
		}
	}
	return EphemeralGateOutcome{
		Allowed:          false,
		Situational:      kind,
		Reclassification: reclass,
		Reason:           kind.String() + "-class observation refused for durable memory: expire by default, promotion is the earned exception",
	}
}

func (r Reclassification) String() string {
	switch r {
	case ReclassifyNone:
		return "none"
	case ReclassifyExplicitConsent:
		return "explicit-consent"
	case ReclassifyUserConfirmed:
		return "user-confirmed"
	case ReclassifyEstablishedPattern:
		return "established-pattern"
	default:
		return "none"
	}
}
