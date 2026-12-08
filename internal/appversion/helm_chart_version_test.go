package appversion

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// semverRE is the semver.org 2.0.0 grammar (numeric core, optional
// pre-release and build metadata).
var semverRE = regexp.MustCompile(`^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$`)

// helmChartField returns the unquoted value of a top-level `key: value` line
// in deploy/helm/fak/Chart.yaml. It deliberately avoids a YAML dependency:
// the chart keeps both fields as plain scalars.
func helmChartField(t *testing.T, key string) string {
	t.Helper()
	path := filepath.Join("..", "..", "deploy", "helm", "fak", "Chart.yaml")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	for _, line := range strings.Split(string(raw), "\n") {
		if !strings.HasPrefix(line, key+":") {
			continue
		}
		v := strings.TrimSpace(strings.TrimPrefix(line, key+":"))
		return strings.Trim(v, `"'`)
	}
	t.Fatalf("%s: no top-level %q field", path, key)
	return ""
}

// TestHelmChartVersionsAreSemver guards the committed Chart.yaml. helm
// publishes a version-stamped chart from the release tag, so the committed
// values are only checkout-install defaults; the guard asserts they are valid
// semver so `helm install fak deploy/helm/fak` never gets a malformed chart.
// Parity with VERSION is owned by the release cut, not this test.
func TestHelmChartVersionsAreSemver(t *testing.T) {
	for _, key := range []string{"version", "appVersion"} {
		got := helmChartField(t, key)
		if !semverRE.MatchString(got) {
			t.Errorf("Chart.yaml %s = %q, want valid semver", key, got)
		}
	}
}
