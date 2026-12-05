package model

import "fmt"

type AuthenticatedArtifactIdentity struct {
	ManifestSHA256     string
	ShardSetSHA256     string
	ChatTemplateSHA256 string
}

func (m *Model) AuthenticatedArtifactIdentity() (AuthenticatedArtifactIdentity, bool) {
	if m == nil || m.authenticatedArtifact == nil {
		return AuthenticatedArtifactIdentity{}, false
	}
	return *m.authenticatedArtifact, true
}

func (b *QuantBuilder) BindAuthenticatedArtifactIdentity(id AuthenticatedArtifactIdentity) error {
	if b == nil || b.m == nil || b.built || b.m.authenticatedArtifact != nil {
		return fmt.Errorf("model: authenticated artifact identity already bound or builder unavailable")
	}
	valid := func(s string) bool {
		if len(s) != 64 {
			return false
		}
		for _, c := range s {
			if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
				return false
			}
		}
		return true
	}
	if !valid(id.ManifestSHA256) || !valid(id.ShardSetSHA256) || id.ChatTemplateSHA256 != "" && !valid(id.ChatTemplateSHA256) {
		return fmt.Errorf("model: malformed authenticated artifact identity")
	}
	b.m.authenticatedArtifact = &id
	return nil
}
