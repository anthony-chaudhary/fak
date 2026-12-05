package ctxmmu

import "strings"

type Observation struct {
	Text   string
	Source string
}

func (o Observation) situationalClass() string {
	return ClassifyText(o.Source, o.Text)
}

type Disposition struct {
	Trait      string
	Durability string
}

type EvidenceKind int

const (
	EvidenceNone EvidenceKind = iota
	EvidenceCorroboration
	EvidenceUserConfirmed
	EvidenceEstablishedPattern
)

type Evidence struct {
	Kind          EvidenceKind
	Corroborating []Observation
	Confirmed     string
	Pattern       string
}

const MinCorroboration = 2

type OutcomeKind int

const (
	OutcomeRefusedUnsupported OutcomeKind = iota
	OutcomeRefusedInsufficientCorroboration
	OutcomeMinted
)

type DispositionOutcome struct {
	Kind        OutcomeKind
	Disposition Disposition
	Reason      string
}

func (o DispositionOutcome) Minted() bool { return o.Kind == OutcomeMinted }

func GateDisposition(obs Observation, want Disposition, ev Evidence) DispositionOutcome {
	switch ev.Kind {
	case EvidenceUserConfirmed:
		if strings.TrimSpace(ev.Confirmed) != "" {
			return mint(want)
		}
		return refuseUnsupported(obs)

	case EvidenceEstablishedPattern:
		if strings.TrimSpace(ev.Pattern) != "" {
			return mint(want)
		}
		return refuseUnsupported(obs)

	case EvidenceCorroboration:
		n := independentCorroborators(obs, ev.Corroborating)
		if n >= MinCorroboration {
			return mint(want)
		}
		return DispositionOutcome{
			Kind:   OutcomeRefusedInsufficientCorroboration,
			Reason: "only " + itoa(n) + " independent corroborating observation(s); need " + itoa(MinCorroboration),
		}

	default:
		return refuseUnsupported(obs)
	}
}

func mint(want Disposition) DispositionOutcome {
	d := want
	d.Durability = DurabilityDurable
	return DispositionOutcome{Kind: OutcomeMinted, Disposition: d, Reason: "explicit support present"}
}

func refuseUnsupported(obs Observation) DispositionOutcome {
	return DispositionOutcome{
		Kind:   OutcomeRefusedUnsupported,
		Reason: "single situational observation (" + obs.situationalClass() + "-class) with no corroboration, confirmation, or established pattern",
	}
}

func independentCorroborators(obs Observation, candidates []Observation) int {
	seen := map[string]bool{strings.TrimSpace(obs.Text): true}
	n := 0
	for _, c := range candidates {
		t := strings.TrimSpace(c.Text)
		if t == "" || seen[t] {
			continue
		}
		seen[t] = true
		n++
	}
	return n
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}
