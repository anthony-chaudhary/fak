package gateway

import "testing"

func TestParseKeyPrincipalsReservedPrincipalRefused(t *testing.T) {
	env := map[string]string{"ACME_KEY": "tenant-secret"}
	lookup := func(name string) string { return env[name] }

	reserved := []string{"human", "self-model", "peer-agent", "timer", "network-tool", "unknown", "Human", "PEER-AGENT"}
	for _, name := range reserved {
		if _, err := ParseKeyPrincipals([]string{name + "=ACME_KEY"}, lookup); err == nil {
			t.Errorf("principal %q must be refused at boot: a tenant key may not name a kernel authority label", name)
		}
	}

	got, err := ParseKeyPrincipals([]string{"acme=ACME_KEY"}, lookup)
	if err != nil {
		t.Fatalf("an ordinary org name must parse: %v", err)
	}
	if got["tenant-secret"] != "acme" {
		t.Fatalf("ordinary principal misbound: %v", got)
	}
}
