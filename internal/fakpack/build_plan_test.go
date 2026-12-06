package fakpack

import "testing"

func TestRollupBuildPlan(t *testing.T) {
	base := BuildPlanInput{
		Profile:           BuildProfilePublicFak,
		SourceRevision:    "abc1234",
		ModuleGraphDigest: "sha256:mod1",
		GoSumDigest:       "sha256:sum1",
		GoToolchain:       "go1.26.11",
		TargetOS:          "linux",
		TargetArch:        "amd64",
		BuildTags:         []string{"netgo", "cuda"},
		NativeDeps: []NativeDepDigest{
			{Name: "cudart", Digest: "sha256:cu1", Required: true},
			{Name: "cublas", Digest: "sha256:cb1", Required: true},
		},
		EmbeddedAssets: []AssetDigest{
			{Path: "examples/b.json", Digest: "sha256:eb"},
			{Path: "examples/a.json", Digest: "sha256:ea"},
		},
		ProductLockDigest: "sha256:prod1",
		CoordLockDigest:   "sha256:coord1",
		RuntimeConfigHash: "sha256:cfg1",
		AgentID:           "agent-alpha",
		PromptDigest:      "sha256:p1",
		SecretRef:         "secret://a",
		ReplicaCount:      1,
	}

	p1, err := DeriveBuildPlan(base)
	if err != nil {
		t.Fatalf("DeriveBuildPlan(base): %v", err)
	}
	if p1.Entrypoint != EntrypointPublicFak || p1.BuildKey == "" || p1.OutputSHA256 != "" {
		t.Fatalf("unexpected plan: %+v", p1)
	}
	if p1.ReleaseReceipt.ProductLockDigest != "sha256:prod1" || p1.ReleaseReceipt.CoordLockDigest != "sha256:coord1" {
		t.Fatalf("release receipt missing lock digests: %+v", p1.ReleaseReceipt)
	}

	reordered := base
	reordered.BuildTags = []string{"cuda", "netgo", "cuda"}
	reordered.NativeDeps = []NativeDepDigest{base.NativeDeps[1], base.NativeDeps[0]}
	reordered.EmbeddedAssets = []AssetDigest{base.EmbeddedAssets[1], base.EmbeddedAssets[0]}
	reordered.AgentID = "agent-beta"
	reordered.PromptDigest = "sha256:p2"
	reordered.SecretRef = "secret://b"
	reordered.ReplicaCount = 16
	reordered.ProductLockDigest = "sha256:prod2"
	reordered.CoordLockDigest = "sha256:coord2"
	reordered.RuntimeConfigHash = "sha256:cfg2"

	p2, err := DeriveBuildPlan(reordered)
	if err != nil {
		t.Fatalf("DeriveBuildPlan(reordered): %v", err)
	}
	if p1.BuildKey != p2.BuildKey {
		t.Fatalf("reordered/dynamic fields changed BuildKey: %s != %s", p1.BuildKey, p2.BuildKey)
	}

	withOut := p1.WithOutputSHA256("sha256:bin1")
	if withOut.OutputSHA256 != "sha256:bin1" || withOut.BuildKey != p1.BuildKey {
		t.Fatalf("WithOutputSHA256 mutated BuildKey or missed OutputSHA256: %+v", withOut)
	}

	for name, mutate := range map[string]func(*BuildPlanInput){
		"source":    func(in *BuildPlanInput) { in.SourceRevision = "def5678" },
		"toolchain": func(in *BuildPlanInput) { in.GoToolchain = "go1.26.12" },
		"target":    func(in *BuildPlanInput) { in.TargetArch = "arm64" },
		"native":    func(in *BuildPlanInput) { in.NativeDeps[0].Digest = "sha256:cu2" },
		"asset":     func(in *BuildPlanInput) { in.EmbeddedAssets[0].Digest = "sha256:ea2" },
	} {
		in := base
		in.NativeDeps = append([]NativeDepDigest(nil), base.NativeDeps...)
		in.EmbeddedAssets = append([]AssetDigest(nil), base.EmbeddedAssets...)
		mutate(&in)
		pMut, err := DeriveBuildPlan(in)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if pMut.BuildKey == p1.BuildKey {
			t.Fatalf("%s change did not invalidate BuildKey", name)
		}
	}

	refuseCases := []struct {
		name   string
		mutate func(*BuildPlanInput)
		code   string
	}{
		{"dirty", func(in *BuildPlanInput) { in.SourceDirty = true }, "UNPINNED_SOURCE"},
		{"profile", func(in *BuildPlanInput) { in.Profile = "unknown" }, "UNSUPPORTED_BUILD_PROFILE"},
		{"target", func(in *BuildPlanInput) { in.TargetOS = "plan9" }, "UNSUPPORTED_BUILD_TARGET"},
		{"tag", func(in *BuildPlanInput) { in.BuildTags = []string{"evil"} }, "UNSUPPORTED_BUILD_TAG"},
		{"native", func(in *BuildPlanInput) { in.NativeDeps = []NativeDepDigest{{Name: "cudart", Required: true}} }, "UNRESOLVED_NATIVE_DEP"},
	}
	for _, tc := range refuseCases {
		in := base
		tc.mutate(&in)
		_, err := DeriveBuildPlan(in)
		if got := Code(err); got != tc.code {
			t.Fatalf("%s: got code %q (%v), want %q", tc.name, got, err, tc.code)
		}
	}
}
