package projectassets

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// GuidanceMarker prefixes every generated host-guidance adapter. A host file
// without it is user-owned and is never overwritten.
const GuidanceMarker = "<!-- fak-generated: projectassets guidance"

// GuidanceAdapter declares one thin host-guidance projection. Only the
// host-specific Text is carried; the shared semantic body stays in the
// canonical file and is linked, not copied.
type GuidanceAdapter struct {
	Path  string   `json:"path"`
	Title string   `json:"title"`
	Text  []string `json:"text"`
}

// GuidancePolicy is the authored guidance-surface policy in the manifest.
type GuidancePolicy struct {
	Canonical string                     `json:"canonical"`
	Adapters  map[string]GuidanceAdapter `json:"adapters"`
}

// GuidanceReceipt reports one adapter's parity state.
type GuidanceReceipt struct {
	Host   string `json:"host"`
	Path   string `json:"path"`
	Digest string `json:"canonical_digest"`
	Status string `json:"status"` // ok | missing | drift | unowned
}

// LoadGuidance reads the guidance policy from the authored manifest.
func LoadGuidance(root string) (GuidancePolicy, error) {
	var m struct {
		Guidance *GuidancePolicy `json:"guidance"`
	}
	b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(ManifestPath)))
	if err != nil {
		return GuidancePolicy{}, err
	}
	if err := json.Unmarshal(b, &m); err != nil {
		return GuidancePolicy{}, err
	}
	if m.Guidance == nil || m.Guidance.Canonical == "" || len(m.Guidance.Adapters) == 0 {
		return GuidancePolicy{}, errors.New("manifest declares no guidance surface")
	}
	return *m.Guidance, nil
}

func renderGuidance(host string, a GuidanceAdapter, canonical, digest string) []byte {
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s; canonical=%s sha256=%s; generator=%s; do not edit -->\n", GuidanceMarker, host, canonical, digest, ManifestPath)
	fmt.Fprintf(&b, "# %s\n\n", a.Title)
	fmt.Fprintf(&b, "> Thin generated adapter. The canonical build, test, repo-map, and rules live in [`%s`](%s); read it first. Humans: [`README.md`](README.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).\n\n", canonical, canonical)
	b.WriteString(strings.Join(a.Text, "\n"))
	b.WriteString("\n")
	return []byte(b.String())
}

func guidanceExpected(root string, p GuidancePolicy, host string) ([]byte, string, error) {
	a, ok := p.Adapters[host]
	if !ok || a.Path == "" {
		return nil, "", fmt.Errorf("no guidance adapter %q", host)
	}
	src, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(p.Canonical)))
	if err != nil {
		return nil, "", err
	}
	sum := sha256.Sum256(bytes.ReplaceAll(src, []byte("\r\n"), []byte("\n")))
	digest := hex.EncodeToString(sum[:])
	return renderGuidance(host, a, p.Canonical, digest), digest, nil
}

// ParityGuidance is read-only: it reports each adapter as ok, missing, drift
// (marked but not byte-equal to the projection), or unowned (no marker).
func ParityGuidance(root string) ([]GuidanceReceipt, error) {
	p, err := LoadGuidance(root)
	if err != nil {
		return nil, err
	}
	var out []GuidanceReceipt
	for host, a := range p.Adapters {
		want, digest, err := guidanceExpected(root, p, host)
		if err != nil {
			return nil, err
		}
		r := GuidanceReceipt{Host: host, Path: a.Path, Digest: digest, Status: "ok"}
		got, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(a.Path)))
		switch {
		case errors.Is(err, os.ErrNotExist):
			r.Status = "missing"
		case err != nil:
			return nil, err
		case !bytes.HasPrefix(got, []byte(GuidanceMarker)):
			r.Status = "unowned"
		case !bytes.Equal(got, want):
			r.Status = "drift"
		}
		out = append(out, r)
	}
	return out, nil
}

// SyncGuidance writes missing or drifted marker-owned adapters and reports
// whether anything changed. An unmarked file is refused unless adopt is true
// (explicit operator opt-in once its pre-image is recoverable).
func SyncGuidance(root string, adopt bool) (bool, error) {
	p, err := LoadGuidance(root)
	if err != nil {
		return false, err
	}
	rs, err := ParityGuidance(root)
	if err != nil {
		return false, err
	}
	changed := false
	for _, r := range rs {
		if r.Status == "ok" {
			continue
		}
		if r.Status == "unowned" && !adopt {
			return changed, fmt.Errorf("%s exists without the generated marker; refusing to overwrite", r.Path)
		}
		want, _, err := guidanceExpected(root, p, r.Host)
		if err != nil {
			return changed, err
		}
		if err := os.WriteFile(filepath.Join(root, filepath.FromSlash(r.Path)), want, 0o644); err != nil {
			return changed, err
		}
		changed = true
	}
	return changed, nil
}
