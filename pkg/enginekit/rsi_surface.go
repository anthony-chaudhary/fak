package enginekit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
)

const maxPolicyHistory = 64

type WorkloadRule struct {
	Name             string  `json:"name"`
	TenantID         string  `json:"tenant_id,omitempty"`
	Workload         string  `json:"workload,omitempty"`
	MinPromptChars   int     `json:"min_prompt_chars,omitempty"`
	MaxPromptChars   int     `json:"max_prompt_chars,omitempty"`
	Priority         int     `json:"priority,omitempty"`
	BatchCap         int     `json:"batch_cap,omitempty"`
	DraftDepth       *int    `json:"draft_depth,omitempty"`
	KVTier           string  `json:"kv_tier,omitempty"`
	MaxTokensCap     int     `json:"max_tokens_cap,omitempty"`
	PrefixPin        bool    `json:"prefix_pin,omitempty"`
	ShedOnKVPressure float64 `json:"shed_on_kv_pressure,omitempty"`
}

type ExternalPolicy struct {
	Version          string            `json:"version,omitempty"`
	PolicyDigest     string            `json:"policy_digest,omitempty"`
	Author           string            `json:"author,omitempty"`
	Hypothesis       string            `json:"hypothesis,omitempty"`
	Objective        string            `json:"objective,omitempty"`
	ControlOverrides *ControlAction    `json:"control_overrides,omitempty"`
	WorkloadRules    []WorkloadRule    `json:"workload_rules,omitempty"`
	CustomParams     map[string]string `json:"custom_params,omitempty"`
	DisableFloors    []string          `json:"disable_floors,omitempty"`
}

type PolicyTransition struct {
	Action       string         `json:"action"`
	PrevDigest   string         `json:"prev_digest"`
	NewDigest    string         `json:"new_digest"`
	HistoryDepth int            `json:"history_depth"`
	AppliedAt    string         `json:"applied_at"`
	Policy       ExternalPolicy `json:"policy"`
}

func ComputePolicyDigest(p ExternalPolicy) (string, error) {
	normalized := cloneExternalPolicy(p)
	normalized.PolicyDigest = ""
	raw, err := json.Marshal(normalized)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

func (r *Runner) ActivePolicy() ExternalPolicy {
	r.mu.Lock()
	defer r.mu.Unlock()
	return cloneExternalPolicy(r.activePolicy)
}

func (r *Runner) PolicyHistoryDepth() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.policyHistory)
}

func (r *Runner) ApplyExternalPolicy(p ExternalPolicy) (PolicyTransition, error) {
	spec := r.engine.Spec()

	for _, floor := range p.DisableFloors {
		f := strings.TrimSpace(floor)
		if f != "" && slices.Contains(spec.Cyber.LockedFloors, f) {
			return PolicyTransition{}, &Error{
				Code: CodePolicyViolation,
				Op:   "rsi.policy",
				Err:  fmt.Errorf("cannot disable locked cyber floor %q", f),
			}
		}
	}
	if spec.Cyber.ZeroEgress && strings.EqualFold(strings.TrimSpace(p.CustomParams["egress"]), "allow") {
		return PolicyTransition{}, &Error{
			Code: CodePolicyViolation,
			Op:   "rsi.policy",
			Err:  errors.New("cannot enable egress when zero_egress is locked"),
		}
	}

	candidate := cloneExternalPolicy(p)
	for i := range candidate.WorkloadRules {
		rule := &candidate.WorkloadRules[i]
		if rule.ShedOnKVPressure < 0 || rule.ShedOnKVPressure > 1 {
			return PolicyTransition{}, &Error{
				Code: CodeInvalid,
				Op:   "rsi.policy",
				Err:  fmt.Errorf("workload rule %q shed_on_kv_pressure %.3f out of [0,1]", rule.Name, rule.ShedOnKVPressure),
			}
		}
		if rule.BatchCap < 0 || rule.MaxTokensCap < 0 {
			return PolicyTransition{}, &Error{
				Code: CodeInvalid,
				Op:   "rsi.policy",
				Err:  fmt.Errorf("workload rule %q batch_cap and max_tokens_cap must be non-negative", rule.Name),
			}
		}
		if rule.MaxPromptChars > 0 && rule.MinPromptChars > rule.MaxPromptChars {
			return PolicyTransition{}, &Error{
				Code: CodeInvalid,
				Op:   "rsi.policy",
				Err:  fmt.Errorf("workload rule %q min_prompt_chars exceeds max_prompt_chars", rule.Name),
			}
		}
		if rule.DraftDepth != nil || rule.BatchCap > 0 || rule.KVTier != "" {
			base := r.State()
			if rule.BatchCap > 0 {
				base.BatchSize = rule.BatchCap
			}
			if rule.DraftDepth != nil {
				base.DraftDepth = *rule.DraftDepth
			}
			if rule.KVTier != "" {
				base.KVTier = rule.KVTier
			}
			clamped := ClampAction(ControlAction{
				BatchSize:      base.BatchSize,
				DraftDepth:     base.DraftDepth,
				KVTier:         base.KVTier,
				MaxConcurrency: base.MaxConcurrency,
			}, spec.Cybernetics.Guardrails)
			if rule.BatchCap > 0 {
				rule.BatchCap = clamped.BatchSize
			}
			if rule.DraftDepth != nil {
				d := clamped.DraftDepth
				rule.DraftDepth = &d
			}
			if rule.KVTier != "" {
				rule.KVTier = clamped.KVTier
			}
		}
	}

	if candidate.ControlOverrides != nil {
		clamped := ClampAction(*candidate.ControlOverrides, spec.Cybernetics.Guardrails)
		candidate.ControlOverrides = &clamped
	}

	digest, err := ComputePolicyDigest(candidate)
	if err != nil {
		return PolicyTransition{}, &Error{
			Code: CodeInvalid,
			Op:   "rsi.policy",
			Err:  err,
		}
	}
	candidate.PolicyDigest = digest

	r.mu.Lock()
	defer r.mu.Unlock()

	prevDigest := r.activePolicy.PolicyDigest
	if len(r.policyHistory) >= maxPolicyHistory {
		copy(r.policyHistory, r.policyHistory[1:])
		r.policyHistory[len(r.policyHistory)-1] = cloneExternalPolicy(r.activePolicy)
		copy(r.stateHistory, r.stateHistory[1:])
		r.stateHistory[len(r.stateHistory)-1] = r.state
	} else {
		r.policyHistory = append(r.policyHistory, cloneExternalPolicy(r.activePolicy))
		r.stateHistory = append(r.stateHistory, r.state)
	}

	r.activePolicy = candidate
	if candidate.ControlOverrides != nil {
		r.state = ControlState{
			BatchSize:      candidate.ControlOverrides.BatchSize,
			DraftDepth:     candidate.ControlOverrides.DraftDepth,
			KVTier:         candidate.ControlOverrides.KVTier,
			MaxConcurrency: candidate.ControlOverrides.MaxConcurrency,
		}
	}

	return PolicyTransition{
		Action:       "apply",
		PrevDigest:   prevDigest,
		NewDigest:    candidate.PolicyDigest,
		HistoryDepth: len(r.policyHistory),
		AppliedAt:    time.Now().UTC().Format(time.RFC3339Nano),
		Policy:       cloneExternalPolicy(candidate),
	}, nil
}

func (r *Runner) RevertExternalPolicy() (PolicyTransition, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if len(r.policyHistory) == 0 {
		return PolicyTransition{}, &Error{
			Code: CodeConflict,
			Op:   "rsi.revert",
			Err:  errors.New("no prior external policy to revert to"),
		}
	}

	prevDigest := r.activePolicy.PolicyDigest
	lastIdx := len(r.policyHistory) - 1
	restoredPolicy := r.policyHistory[lastIdx]
	restoredState := r.stateHistory[lastIdx]
	r.policyHistory = r.policyHistory[:lastIdx]
	r.stateHistory = r.stateHistory[:lastIdx]
	r.activePolicy = restoredPolicy
	r.state = restoredState

	return PolicyTransition{
		Action:       "revert",
		PrevDigest:   prevDigest,
		NewDigest:    restoredPolicy.PolicyDigest,
		HistoryDepth: len(r.policyHistory),
		AppliedAt:    time.Now().UTC().Format(time.RFC3339Nano),
		Policy:       cloneExternalPolicy(restoredPolicy),
	}, nil
}

func matchWorkloadRule(policy ExternalPolicy, req TurnRequest) (WorkloadRule, bool) {
	workload := classifyWorkload(req)
	promptChars := len(req.Prompt)
	for _, rule := range policy.WorkloadRules {
		if rule.TenantID != "" && rule.TenantID != req.TenantID {
			continue
		}
		if rule.Workload != "" && rule.Workload != workload {
			continue
		}
		if rule.MinPromptChars > 0 && promptChars < rule.MinPromptChars {
			continue
		}
		if rule.MaxPromptChars > 0 && promptChars > rule.MaxPromptChars {
			continue
		}
		return rule, true
	}
	return WorkloadRule{}, false
}

func cloneExternalPolicy(p ExternalPolicy) ExternalPolicy {
	out := p
	if p.ControlOverrides != nil {
		ov := *p.ControlOverrides
		out.ControlOverrides = &ov
	}
	if p.WorkloadRules != nil {
		out.WorkloadRules = make([]WorkloadRule, len(p.WorkloadRules))
		for i, r := range p.WorkloadRules {
			out.WorkloadRules[i] = r
			if r.DraftDepth != nil {
				d := *r.DraftDepth
				out.WorkloadRules[i].DraftDepth = &d
			}
		}
	}
	if p.CustomParams != nil {
		out.CustomParams = maps.Clone(p.CustomParams)
	}
	if p.DisableFloors != nil {
		out.DisableFloors = slices.Clone(p.DisableFloors)
	}
	return out
}
