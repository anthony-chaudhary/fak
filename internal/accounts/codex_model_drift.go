package accounts

import (
	"fmt"
	"sort"
	"strings"
)

// CodexModelDriftError is the typed refusal for a Codex model slug the credential's live
// served list does not contain (#14506). It names the served list so an operator can pin a
// served model without a separate probe session.
type CodexModelDriftError struct {
	Model  string
	Served []string
}

func (e *CodexModelDriftError) Error() string {
	served := append([]string(nil), e.Served...)
	sort.Strings(served)
	return fmt.Sprintf("CODEX_MODEL_DRIFT: model %q is not served by this credential; credential serves [%s]; pin a served model (account_profiles.codex.model or --worker-model)",
		e.Model, strings.Join(served, ", "))
}

// CheckCodexModelServed returns a *CodexModelDriftError when model (after alias
// normalization) is absent from the credential's live served list. An empty served list is
// unverifiable rather than drifted, so it returns nil.
func CheckCodexModelServed(model string, served []string) error {
	if len(served) == 0 {
		return nil
	}
	want := NormalizeCodexModelSlug(model)
	for _, s := range served {
		if strings.EqualFold(NormalizeCodexModelSlug(s), want) {
			return nil
		}
	}
	return &CodexModelDriftError{Model: want, Served: served}
}

// VerifyCodexDefaultModel checks the compiled-in CodexDefaultModel against a live served list.
// Drift yields a typed *CodexModelDriftError instead of a silent offer.
func VerifyCodexDefaultModel(served []string) error {
	return CheckCodexModelServed(CodexDefaultModel, served)
}
