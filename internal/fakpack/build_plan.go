package fakpack

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

const (
	BuildProfilePublicFak = "public-fak"
	EntrypointPublicFak   = "./cmd/fak"
)

var approvedBuildProfiles = map[string]string{
	BuildProfilePublicFak: EntrypointPublicFak,
}

var approvedBuildTargets = map[string]bool{
	"linux/amd64":   true,
	"linux/arm64":   true,
	"darwin/arm64":  true,
	"darwin/amd64":  true,
	"windows/amd64": true,
}

var approvedBuildTags = map[string]bool{
	"cuda":   true,
	"vulkan": true,
	"metal":  true,
	"cgo":    true,
	"netgo":  true,
}

type BuildPlanInput struct {
	Profile           string
	SourceRevision    string
	SourceDirty       bool
	ModuleGraphDigest string
	GoSumDigest       string
	GoToolchain       string
	TargetOS          string
	TargetArch        string
	BuildTags         []string
	NativeDeps        []NativeDepDigest
	EmbeddedAssets    []AssetDigest
	ProductLockDigest string
	CoordLockDigest   string
	RuntimeConfigHash string
	AgentID           string
	PromptDigest      string
	SecretRef         string
	ReplicaCount      int
}

type NativeDepDigest struct {
	Name     string `json:"name"`
	Digest   string `json:"digest"`
	Required bool   `json:"required,omitempty"`
}

type AssetDigest struct {
	Path   string `json:"path"`
	Digest string `json:"digest"`
}

type BuildPlan struct {
	Profile        string            `json:"profile"`
	Entrypoint     string            `json:"entrypoint"`
	TargetOS       string            `json:"target_os"`
	TargetArch     string            `json:"target_arch"`
	BuildTags      []string          `json:"build_tags,omitempty"`
	NativeDeps     []NativeDepDigest `json:"native_deps,omitempty"`
	EmbeddedAssets []AssetDigest     `json:"embedded_assets,omitempty"`
	BuildKey       string            `json:"build_key"`
	OutputSHA256   string            `json:"output_sha256,omitempty"`
	ReleaseReceipt ReleaseReceipt    `json:"release_receipt"`
}

type ReleaseReceipt struct {
	BuildKey          string `json:"build_key"`
	OutputSHA256      string `json:"output_sha256,omitempty"`
	ProductLockDigest string `json:"product_lock_digest,omitempty"`
	CoordLockDigest   string `json:"coord_lock_digest,omitempty"`
	RuntimeConfigHash string `json:"runtime_config_hash,omitempty"`
}

// DeriveBuildPlan computes a deterministic BuildPlan keyed only by compiled inputs.
func DeriveBuildPlan(in BuildPlanInput) (BuildPlan, error) {
	entrypoint, ok := approvedBuildProfiles[in.Profile]
	if !ok {
		return BuildPlan{}, wrapError("UNSUPPORTED_BUILD_PROFILE", fmt.Sprintf("unsupported profile %q", in.Profile), nil)
	}
	if in.SourceDirty || strings.TrimSpace(in.SourceRevision) == "" {
		return BuildPlan{}, wrapError("UNPINNED_SOURCE", "source revision must be pinned and clean", nil)
	}
	if strings.TrimSpace(in.ModuleGraphDigest) == "" || strings.TrimSpace(in.GoSumDigest) == "" || strings.TrimSpace(in.GoToolchain) == "" {
		return BuildPlan{}, wrapError("UNPINNED_TOOLCHAIN", "module graph, go.sum, and Go toolchain must be pinned", nil)
	}
	target := in.TargetOS + "/" + in.TargetArch
	if !approvedBuildTargets[target] {
		return BuildPlan{}, wrapError("UNSUPPORTED_BUILD_TARGET", fmt.Sprintf("unsupported target %q", target), nil)
	}

	tags := normalizeTags(in.BuildTags)
	for _, tag := range tags {
		if !approvedBuildTags[tag] {
			return BuildPlan{}, wrapError("UNSUPPORTED_BUILD_TAG", fmt.Sprintf("unapproved build tag %q", tag), nil)
		}
	}

	deps, err := normalizeNativeDeps(in.NativeDeps)
	if err != nil {
		return BuildPlan{}, err
	}
	assets, err := normalizeAssets(in.EmbeddedAssets)
	if err != nil {
		return BuildPlan{}, err
	}

	keyPayload := struct {
		Profile           string            `json:"profile"`
		Entrypoint        string            `json:"entrypoint"`
		SourceRevision    string            `json:"source_revision"`
		ModuleGraphDigest string            `json:"module_graph_digest"`
		GoSumDigest       string            `json:"go_sum_digest"`
		GoToolchain       string            `json:"go_toolchain"`
		TargetOS          string            `json:"target_os"`
		TargetArch        string            `json:"target_arch"`
		BuildTags         []string          `json:"build_tags,omitempty"`
		NativeDeps        []NativeDepDigest `json:"native_deps,omitempty"`
		EmbeddedAssets    []AssetDigest     `json:"embedded_assets,omitempty"`
	}{
		Profile:           in.Profile,
		Entrypoint:        entrypoint,
		SourceRevision:    in.SourceRevision,
		ModuleGraphDigest: in.ModuleGraphDigest,
		GoSumDigest:       in.GoSumDigest,
		GoToolchain:       in.GoToolchain,
		TargetOS:          in.TargetOS,
		TargetArch:        in.TargetArch,
		BuildTags:         tags,
		NativeDeps:        deps,
		EmbeddedAssets:    assets,
	}
	raw, err := json.Marshal(keyPayload)
	if err != nil {
		return BuildPlan{}, err
	}
	sum := sha256.Sum256(raw)
	buildKey := "sha256:" + hex.EncodeToString(sum[:])

	return BuildPlan{
		Profile:        in.Profile,
		Entrypoint:     entrypoint,
		TargetOS:       in.TargetOS,
		TargetArch:     in.TargetArch,
		BuildTags:      tags,
		NativeDeps:     deps,
		EmbeddedAssets: assets,
		BuildKey:       buildKey,
		ReleaseReceipt: ReleaseReceipt{
			BuildKey:          buildKey,
			ProductLockDigest: in.ProductLockDigest,
			CoordLockDigest:   in.CoordLockDigest,
			RuntimeConfigHash: in.RuntimeConfigHash,
		},
	}, nil
}

func (p BuildPlan) WithOutputSHA256(sha string) BuildPlan {
	p.OutputSHA256 = sha
	p.ReleaseReceipt.OutputSHA256 = sha
	return p
}

func normalizeTags(tags []string) []string {
	if len(tags) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(tags))
	out := make([]string, 0, len(tags))
	for _, t := range tags {
		t = strings.TrimSpace(t)
		if t == "" || seen[t] {
			continue
		}
		seen[t] = true
		out = append(out, t)
	}
	slices.Sort(out)
	return out
}

func normalizeNativeDeps(deps []NativeDepDigest) ([]NativeDepDigest, error) {
	if len(deps) == 0 {
		return nil, nil
	}
	out := make([]NativeDepDigest, 0, len(deps))
	for _, d := range deps {
		name := strings.TrimSpace(d.Name)
		digest := strings.TrimSpace(d.Digest)
		if name == "" || digest == "" {
			return nil, wrapError("UNRESOLVED_NATIVE_DEP", fmt.Sprintf("unresolved native dependency %q", d.Name), nil)
		}
		out = append(out, NativeDepDigest{Name: name, Digest: digest, Required: d.Required})
	}
	slices.SortFunc(out, func(a, b NativeDepDigest) int {
		return strings.Compare(a.Name, b.Name)
	})
	return out, nil
}

func normalizeAssets(assets []AssetDigest) ([]AssetDigest, error) {
	if len(assets) == 0 {
		return nil, nil
	}
	out := make([]AssetDigest, 0, len(assets))
	for _, a := range assets {
		p := strings.TrimSpace(a.Path)
		d := strings.TrimSpace(a.Digest)
		if p == "" || d == "" {
			return nil, wrapError("UNRESOLVED_ASSET", fmt.Sprintf("unresolved embedded asset %q", a.Path), nil)
		}
		out = append(out, AssetDigest{Path: p, Digest: d})
	}
	slices.SortFunc(out, func(a, b AssetDigest) int {
		return strings.Compare(a.Path, b.Path)
	})
	return out, nil
}
