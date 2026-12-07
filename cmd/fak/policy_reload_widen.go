package main

import (
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/journal"
	"github.com/anthony-chaudhary/fak/internal/policy"
)

const policyReloadWidenConfirmEnv = "FAK_POLICY_RELOAD_ALLOW_WIDEN"

type policyWideningDelta struct {
	AddedAllow             []string
	AddedAllowPrefix       []string
	RemovedDeny            []string
	RemovedSelfModifyGlobs []string
	PostureLoosened        bool
}

func diffPolicyWidening(old, next adjudicator.Policy) policyWideningDelta {
	var d policyWideningDelta
	for key, allowed := range next.Allow {
		if allowed && !old.Allow[key] {
			d.AddedAllow = append(d.AddedAllow, key)
		}
	}
	oldPrefixes := stringSet(old.AllowPrefix)
	for _, prefix := range next.AllowPrefix {
		if _, ok := oldPrefixes[prefix]; !ok {
			d.AddedAllowPrefix = append(d.AddedAllowPrefix, prefix)
		}
	}
	// The installed floor folds Deny keys to lowercase while a freshly parsed
	// manifest keeps its authored case, so a case-only difference is not a removal.
	nextDeny := make(map[string]struct{}, len(next.Deny))
	for key := range next.Deny {
		nextDeny[strings.ToLower(key)] = struct{}{}
	}
	removedDeny := make(map[string]struct{})
	for key := range old.Deny {
		folded := strings.ToLower(key)
		if _, ok := nextDeny[folded]; !ok {
			removedDeny[folded] = struct{}{}
		}
	}
	for key := range removedDeny {
		d.RemovedDeny = append(d.RemovedDeny, key)
	}
	nextGlobs := stringSet(next.SelfModifyGlobs)
	for _, glob := range old.SelfModifyGlobs {
		if _, ok := nextGlobs[glob]; !ok {
			d.RemovedSelfModifyGlobs = append(d.RemovedSelfModifyGlobs, glob)
		}
	}
	d.PostureLoosened = old.Posture == adjudicator.PostureFailClosed && next.Posture == adjudicator.PostureAdmitAndLog
	sort.Strings(d.AddedAllow)
	sort.Strings(d.AddedAllowPrefix)
	sort.Strings(d.RemovedDeny)
	sort.Strings(d.RemovedSelfModifyGlobs)
	return d
}

func stringSet(values []string) map[string]struct{} {
	set := make(map[string]struct{}, len(values))
	for _, value := range values {
		set[value] = struct{}{}
	}
	return set
}

func (d policyWideningDelta) Empty() bool {
	return len(d.AddedAllow) == 0 && len(d.AddedAllowPrefix) == 0 && len(d.RemovedDeny) == 0 && len(d.RemovedSelfModifyGlobs) == 0 && !d.PostureLoosened
}

func (d policyWideningDelta) String() string {
	parts := make([]string, 0, 5)
	if len(d.AddedAllow) > 0 {
		parts = append(parts, "added_allow="+strings.Join(d.AddedAllow, ","))
	}
	if len(d.AddedAllowPrefix) > 0 {
		parts = append(parts, "added_allow_prefix="+strings.Join(d.AddedAllowPrefix, ","))
	}
	if len(d.RemovedDeny) > 0 {
		parts = append(parts, "removed_deny="+strings.Join(d.RemovedDeny, ","))
	}
	if len(d.RemovedSelfModifyGlobs) > 0 {
		parts = append(parts, "removed_self_modify_globs="+strings.Join(d.RemovedSelfModifyGlobs, ","))
	}
	if d.PostureLoosened {
		parts = append(parts, "posture=fail_closed->admit_and_log")
	}
	return strings.Join(parts, "; ")
}

func declaredClassForField(field string) string {
	if knob, ok := policy.KnobByField(field); ok {
		return string(knob.Class)
	}
	return string(policy.AmendGatedWiden)
}

func liveReloadGrantEntrySource(fallback, knob, value string) string {
	if knob != "Allow" && knob != "AllowPrefix" {
		return fallback
	}
	layers := guardAllowEffectiveReadLayers()
	for i := len(layers) - 1; i >= 0; i-- {
		layer := layers[i]
		ov, err := loadGuardAllowOverlay(layer.Path)
		if err != nil {
			continue
		}
		entries := ov.Allow
		if knob == "AllowPrefix" {
			entries = ov.AllowPrefix
		}
		for _, entry := range entries {
			if entry == value {
				return layer.Path
			}
		}
	}
	return fallback
}

func liveReloadGrantSource(j *journal.Journal, fallback, knob, value string) string {
	source := liveReloadGrantEntrySource(fallback, knob, value)
	if j == nil || knob != "Allow" {
		return source
	}
	rows := j.Recent(0)
	for i := len(rows) - 1; i >= 0; i-- {
		row := rows[i]
		if row.Verdict == "DENY" && row.Reason == abi.ReasonName(abi.ReasonDefaultDeny) && row.Tool == value {
			return fmt.Sprintf("%s#source-denial-seq=%d", source, row.Seq)
		}
	}
	return source
}

func recordLiveWidenings(j *journal.Journal, current adjudicator.Policy, widening policyWideningDelta, source, reason string) {
	if j == nil || widening.Empty() {
		return
	}
	appendGrant := func(knob, old, next string) {
		j.AppendCapabilityGrant(journal.CapabilityGrantRow{
			Knob:    knob,
			Class:   declaredClassForField(knob),
			Old:     old,
			New:     next,
			Channel: journal.GrantChannelLiveReload,
			Actor:   "operator",
			Source:  liveReloadGrantSource(j, source, knob, next),
			Reason:  reason,
		})
	}
	for _, tool := range widening.AddedAllow {
		appendGrant("Allow", "", tool)
	}
	for _, prefix := range widening.AddedAllowPrefix {
		appendGrant("AllowPrefix", "", prefix)
	}
	for _, tool := range widening.RemovedDeny {
		appendGrant("Deny", abi.ReasonName(current.Deny[tool]), "")
	}
	for _, glob := range widening.RemovedSelfModifyGlobs {
		appendGrant("SelfModifyGlobs", glob, "")
	}
	if widening.PostureLoosened {
		appendGrant("Posture", "fail_closed", "admit_and_log")
	}
}

func policyReloadWidenConfirmed() bool {
	value := strings.TrimSpace(os.Getenv(policyReloadWidenConfirmEnv))
	return value == "1" || strings.EqualFold(value, "true") || strings.EqualFold(value, "yes")
}

func policyWideningError(d policyWideningDelta) error {
	return fmt.Errorf("policy widening rejected (set %s=1 to confirm): %s", policyReloadWidenConfirmEnv, d.String())
}

var (
	activePolicyRuntime    policy.Runtime
	hasActivePolicyRuntime bool
)

func applyPolicyRuntimeLocked(rt policy.Runtime, source, digest, warning string, enforceWideningGate bool) (string, error) {
	current := adjudicator.Default.PolicySnapshot()
	// CORE-LOCK-ALL (#5423) is checked FIRST and is unconditional: it outranks both
	// escapes the widening gate below carries. That gate only runs when the caller asks
	// for it (enforceWideningGate) and is defeatable with FAK_POLICY_RELOAD_ALLOW_WIDEN=1
	// — reasonable for an operator's own reload, but the whole point of launching under
	// --core-lock-all is that the session cannot be widened afterwards, including by an
	// env var the wrapped agent could set on a process it spawns. On a launch WITHOUT the
	// flag guardCoreLockAllActive() is false and the verdict admits unconditionally, so
	// this path stays byte-for-byte what it was. Note the classification differs from
	// diffPolicyWidening's: it routes through policy.DiffAmendment, the canonical
	// amendment-class engine, and so fails CLOSED on anything it cannot classify.
	if admit, reason := guardCoreLockAllAdmitAmendment(current, rt.Adjudicator); !admit {
		err := fmt.Errorf("policy reload refused: %s", reason)
		journal.Active().AppendConfigSwap(journal.ConfigSwapFloor, source, digest, journal.ConfigSwapRejected, err.Error())
		return "", err
	}
	widening := diffPolicyWidening(current, rt.Adjudicator)
	if enforceWideningGate && !widening.Empty() && !policyReloadWidenConfirmed() {
		err := policyWideningError(widening)
		journal.Active().AppendConfigSwap(journal.ConfigSwapFloor, source, digest, journal.ConfigSwapRejected, err.Error())
		return "", err
	}

	adjudicator.Default.SetPolicy(rt.Adjudicator)
	applyRuntime(rt)
	activePolicyRuntime = rt
	hasActivePolicyRuntime = true
	if enforceWideningGate && !widening.Empty() {
		if warning != "" {
			warning += "\n"
		}
		warning += "confirmed_widening: " + widening.String()
	}
	j := journal.Active()
	j.AppendConfigSwap(journal.ConfigSwapFloor, source, digest, journal.ConfigSwapOK, warning)
	if enforceWideningGate && !widening.Empty() {
		recordLiveWidenings(j, current, widening, source, "operator confirmed policy reload")
	}
	return warning, nil
}
