package model

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

var ErrV41DSparkResidencyOverclaim = errors.New("model: V4.1 Flash DSpark resident claim exceeds the host budget without a passing load")

type V41DSparkPortClass string

const (
	V41DSparkPortAdapt       V41DSparkPortClass = "ADAPT"
	V41DSparkPortDirectPort  V41DSparkPortClass = "DIRECT-PORT"
	V41DSparkPortInspireOnly V41DSparkPortClass = "INSPIRE-ONLY"
)

func v41DSparkPortClassValid(c V41DSparkPortClass) bool {
	switch c {
	case V41DSparkPortAdapt, V41DSparkPortDirectPort, V41DSparkPortInspireOnly:
		return true
	default:
		return false
	}
}

type V41DSparkSourcePin struct {
	// Repo is the upstream repository in owner/name form.
	Repo string
	// Revision is the exact upstream commit (full 40-character lowercase hex SHA), not a branch or tag.
	Revision string
	// Path is the repository-relative path of the pinned artifact.
	Path string
	// LineStart / LineEnd bound the studied window (1-based); both 0 for a documentation-only pin.
	LineStart int
	LineEnd   int
	// BlobSHA is the 40-hex git blob hash when the artifact was fetched; empty for doc-only pins.
	BlobSHA string
	// License is the SPDX-style license id ("Apache-2.0" or "MIT"), validated against a closed set.
	License string
	// Class is the port class; an unset class fails validation.
	Class V41DSparkPortClass
}

func V41DSparkPins() []V41DSparkSourcePin {
	return []V41DSparkSourcePin{
		{
			Repo:      "sgl-project/sglang",
			Revision:  "45418d7dc648d0d71501b8b905a2499a40e9b971",
			Path:      "python/sglang/srt/models/deepseek_v4_dspark.py",
			LineStart: 1,
			LineEnd:   1203,
			BlobSHA:   "62b57766582dcfbed071c8f4f3a5d347328264f3",
			License:   "Apache-2.0",
			Class:     V41DSparkPortAdapt,
		},
		{
			Repo:     "evolvemarketingitalia/ds4",
			Revision: "5c3fde8e2cbcb7e1a4e81e1bca2db528e9b56c75",
			Path:     "docs/STRIX_HALO_DSPARK.md",
			License:  "MIT",
			Class:    V41DSparkPortAdapt,
		},
		{
			Repo:     "evolvemarketingitalia/ds4",
			Revision: "5c3fde8e2cbcb7e1a4e81e1bca2db528e9b56c75",
			Path:     "docs/SPECULATIVE_DECODING.md",
			License:  "MIT",
			Class:    V41DSparkPortAdapt,
		},
		{
			Repo:     "evolvemarketingitalia/ds4",
			Revision: "5c3fde8e2cbcb7e1a4e81e1bca2db528e9b56c75",
			Path:     "tools/strix-halo/dspark41_config.json",
			License:  "MIT",
			Class:    V41DSparkPortAdapt,
		},
	}
}

func v41DSparkRevisionValid(rev string) bool {
	if len(rev) != 40 {
		return false
	}
	return strings.Trim(rev, "0123456789abcdef") == ""
}

func v41DSparkLicenseValid(license string) bool {
	switch license {
	case "Apache-2.0", "MIT":
		return true
	default:
		return false
	}
}

func ValidateV41DSparkPins(pins []V41DSparkSourcePin) error {
	if len(pins) == 0 {
		return fmt.Errorf("model: V4.1 Flash DSpark pin set is empty; a port study with no anchored source is unverifiable")
	}
	for i, p := range pins {
		if p.Repo == "" {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d has an empty repo", i)
		}
		if !v41DSparkRevisionValid(p.Revision) {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s %s) revision %q is not a full 40-hex lowercase commit", i, p.Repo, p.Path, p.Revision)
		}
		if p.Path == "" {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s) has an empty path", i, p.Repo)
		}
		if p.License == "" {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s %s) has an empty license", i, p.Repo, p.Path)
		}
		if !v41DSparkLicenseValid(p.License) {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s %s) has unadmitted license %q", i, p.Repo, p.Path, p.License)
		}
		if !v41DSparkPortClassValid(p.Class) {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s %s) has unadmitted port class %q", i, p.Repo, p.Path, p.Class)
		}
		if p.LineStart < 0 || p.LineEnd < p.LineStart {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s %s) has invalid line window [%d,%d]", i, p.Repo, p.Path, p.LineStart, p.LineEnd)
		}
		if p.LineStart > 0 && p.BlobSHA == "" {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s %s) is a code anchor (LineStart %d) with an empty BlobSHA", i, p.Repo, p.Path, p.LineStart)
		}
		if p.BlobSHA != "" && !v41DSparkRevisionValid(p.BlobSHA) {
			return fmt.Errorf("model: V4.1 Flash DSpark pin %d (%s %s) blob %q is not a full 40-hex lowercase blob hash", i, p.Repo, p.Path, p.BlobSHA)
		}
	}
	return nil
}

type V41DSparkWorkload string

const (
	// V41DSparkWorkloadCode is the code-editing acceptance workload.
	V41DSparkWorkloadCode V41DSparkWorkload = "code"
	// V41DSparkWorkloadProse is the natural-language/prose acceptance workload.
	V41DSparkWorkloadProse V41DSparkWorkload = "prose"
)

type V41DSparkAcceptance struct {
	// Workload is the measured workload ("code" or "prose").
	Workload V41DSparkWorkload
	// BaselineTokPerSec is the upstream no-speculation decode rate in tokens/s.
	BaselineTokPerSec      float64
	DSparkTokPerSec        float64
	AcceptedTokensPerCycle float64
	// AcceptanceRate is the upstream fraction of drafted tokens accepted, in (0,1].
	AcceptanceRate float64
	ByteIdentical  bool
	// EvidenceClass labels the provenance of the row; every row here is UPSTREAM-REPORTED.
	EvidenceClass string
}

const V41DSparkEvidenceUpstreamReported = "UPSTREAM-REPORTED"

const V41DSparkGiB int64 = 1 << 30

const V41DSparkDefaultTargetBytes int64 = 152 * V41DSparkGiB

const V41DSparkDefaultDraftBytes int64 = 74 * V41DSparkGiB / 10

const V41DSparkDefaultHostBudgetBytes int64 = 128 * V41DSparkGiB

const V41DSparkDefaultNodeCount = 2

type V41DSparkResidency struct {
	// DraftBytes is the draft-model bytes held resident in host memory.
	DraftBytes int64
	// TargetBytes is the target-model bytes streamed rather than held resident.
	TargetBytes int64
	// HostBudgetBytes is the per-node host memory budget the plan is checked against.
	HostBudgetBytes int64
	// NodeCount is how many hosts the plan spans; the census shape requires >= 2.
	NodeCount int
	// DraftResident records the invariant that the draft stages stay resident.
	DraftResident bool
	// TargetStreamed records the invariant that the target model streams rather than staying resident.
	TargetStreamed bool
}

func (r V41DSparkResidency) ResidentBytes() int64 {
	return r.DraftBytes + r.TargetBytes
}

func (r V41DSparkResidency) FitsHost() bool {
	return r.validBytePlan() && r.ResidentBytes() <= r.HostBudgetBytes
}

func (r V41DSparkResidency) validBytePlan() bool {
	return r.DraftBytes >= 0 && r.TargetBytes >= 0 && r.DraftBytes <= math.MaxInt64-r.TargetBytes
}

type V41DSparkStudy struct {
	// Pins are the revision-anchored upstream sources; a study must have at least one.
	Pins []V41DSparkSourcePin
	// Residency is the draft-resident / target-streamed byte plan.
	Residency  V41DSparkResidency
	Acceptance []V41DSparkAcceptance
}

func DefaultV41DSparkStudy() V41DSparkStudy {
	return V41DSparkStudy{
		Pins: V41DSparkPins(),
		Residency: V41DSparkResidency{
			DraftBytes:      V41DSparkDefaultDraftBytes,
			TargetBytes:     V41DSparkDefaultTargetBytes,
			HostBudgetBytes: V41DSparkDefaultHostBudgetBytes,
			NodeCount:       V41DSparkDefaultNodeCount,
			DraftResident:   true,
			TargetStreamed:  true,
		},
		Acceptance: []V41DSparkAcceptance{
			{
				Workload:               V41DSparkWorkloadCode,
				BaselineTokPerSec:      13.8,
				DSparkTokPerSec:        31.7,
				AcceptedTokensPerCycle: 3.6,
				AcceptanceRate:         0.975,
				ByteIdentical:          true,
				EvidenceClass:          V41DSparkEvidenceUpstreamReported,
			},
			{
				Workload:               V41DSparkWorkloadProse,
				BaselineTokPerSec:      13.4,
				DSparkTokPerSec:        16.6,
				AcceptedTokensPerCycle: 1.5,
				AcceptanceRate:         0.55,
				ByteIdentical:          true,
				EvidenceClass:          V41DSparkEvidenceUpstreamReported,
			},
		},
	}
}

func (s V41DSparkStudy) AcceptanceFor(w V41DSparkWorkload) (V41DSparkAcceptance, bool) {
	for _, a := range s.Acceptance {
		if a.Workload == w {
			return a, true
		}
	}
	return V41DSparkAcceptance{}, false
}

func v41DSparkFinitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func v41DSparkValidateAcceptance(a V41DSparkAcceptance) error {
	if a.Workload != V41DSparkWorkloadCode && a.Workload != V41DSparkWorkloadProse {
		return fmt.Errorf("model: V4.1 Flash DSpark acceptance row has unknown workload %q", a.Workload)
	}
	if a.EvidenceClass != V41DSparkEvidenceUpstreamReported {
		return fmt.Errorf("model: V4.1 Flash DSpark %s acceptance row has evidence class %q, want %q", a.Workload, a.EvidenceClass, V41DSparkEvidenceUpstreamReported)
	}
	if !v41DSparkFinitePositive(a.BaselineTokPerSec) {
		return fmt.Errorf("model: V4.1 Flash DSpark %s acceptance baseline %v is not a finite positive rate", a.Workload, a.BaselineTokPerSec)
	}
	if !v41DSparkFinitePositive(a.DSparkTokPerSec) || a.DSparkTokPerSec <= a.BaselineTokPerSec {
		return fmt.Errorf("model: V4.1 Flash DSpark %s acceptance DSpark rate %v does not exceed baseline %v", a.Workload, a.DSparkTokPerSec, a.BaselineTokPerSec)
	}
	if !v41DSparkFinitePositive(a.AcceptedTokensPerCycle) {
		return fmt.Errorf("model: V4.1 Flash DSpark %s accepted tokens per cycle %v is not finite and positive", a.Workload, a.AcceptedTokensPerCycle)
	}
	if math.IsNaN(a.AcceptanceRate) || a.AcceptanceRate <= 0 || a.AcceptanceRate > 1 {
		return fmt.Errorf("model: V4.1 Flash DSpark %s acceptance rate %v is outside (0,1]", a.Workload, a.AcceptanceRate)
	}
	return nil
}

func (s V41DSparkStudy) Validate() error {
	if err := ValidateV41DSparkPins(s.Pins); err != nil {
		return err
	}
	r := s.Residency
	if !r.validBytePlan() {
		return fmt.Errorf("model: V4.1 Flash DSpark residency has negative or overflowing byte counts")
	}
	if r.NodeCount < V41DSparkDefaultNodeCount {
		return fmt.Errorf("model: V4.1 Flash DSpark residency needs at least %d nodes, got %d", V41DSparkDefaultNodeCount, r.NodeCount)
	}
	if !r.DraftResident {
		return fmt.Errorf("model: V4.1 Flash DSpark residency must hold the draft stages resident")
	}
	if !r.TargetStreamed {
		return fmt.Errorf("model: V4.1 Flash DSpark residency must stream the target model")
	}
	if r.ResidentBytes() <= 0 {
		return fmt.Errorf("model: V4.1 Flash DSpark residency declares no resident bytes")
	}
	if r.HostBudgetBytes <= 0 {
		return fmt.Errorf("model: V4.1 Flash DSpark residency declares no host budget")
	}
	for _, w := range []V41DSparkWorkload{V41DSparkWorkloadCode, V41DSparkWorkloadProse} {
		if _, ok := s.AcceptanceFor(w); !ok {
			return fmt.Errorf("model: V4.1 Flash DSpark study is missing the %s acceptance row", w)
		}
	}
	for _, a := range s.Acceptance {
		if err := v41DSparkValidateAcceptance(a); err != nil {
			return err
		}
	}
	return nil
}

func (s V41DSparkStudy) AdmitResidentClaim(nodeCount int, loadPassed bool) error {
	if nodeCount < 1 {
		return fmt.Errorf("model: V4.1 Flash DSpark resident claim needs at least one node, got %d", nodeCount)
	}
	if !s.Residency.validBytePlan() {
		return fmt.Errorf("%w: negative or overflowing residency byte counts", ErrV41DSparkResidencyOverclaim)
	}
	if nodeCount >= V41DSparkDefaultNodeCount {
		if s.Residency.ResidentBytes() <= 0 || !s.Residency.DraftResident || !s.Residency.TargetStreamed {
			return fmt.Errorf("%w: study does not declare the draft-resident / target-streamed plan; an unconfigured study claims nothing at any node count", ErrV41DSparkResidencyOverclaim)
		}
		return nil
	}
	if s.Residency.ResidentBytes() <= 0 {
		return fmt.Errorf("%w: study declares no resident bytes; a zero-value plan cannot substantiate residency", ErrV41DSparkResidencyOverclaim)
	}
	if loadPassed {
		return nil
	}
	if !s.Residency.FitsHost() {
		return fmt.Errorf("%w: %d resident bytes exceed the %d-byte host budget at one node", ErrV41DSparkResidencyOverclaim, s.Residency.ResidentBytes(), s.Residency.HostBudgetBytes)
	}
	return nil
}
