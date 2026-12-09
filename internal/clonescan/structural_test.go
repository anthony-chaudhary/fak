package clonescan

import (
	"strings"
	"testing"
)

func TestAlphaWindowKeyRenameInvariance(t *testing.T) {
	qwen35 := `package model
func qwen35Forward(qwen35Ctx int, qwen35Weights []int) int {
	qwen35Acc := 0
	for i := 0; i < len(qwen35Weights); i++ {
		if qwen35Weights[i] > qwen35Ctx {
			qwen35Acc += qwen35Weights[i] * 2
		} else {
			qwen35Acc -= qwen35Ctx
		}
	}
	return qwen35Acc
}
`
	qwen38 := `package model
func qwen38Forward(qwen38Ctx int, qwen38Weights []int) int {
	qwen38Acc := 0
	for idx := 0; idx < len(qwen38Weights); idx++ {
		if qwen38Weights[idx] > qwen38Ctx {
			qwen38Acc += qwen38Weights[idx] * 2
		} else {
			qwen38Acc -= qwen38Ctx
		}
	}
	return qwen38Acc
}
`
	differentTopology := `package model
func qwen38Forward(qwen38Ctx int, qwen38Weights []int) int {
	qwen38Acc := 0
	for idx := 0; idx < len(qwen38Weights); idx++ {
		if qwen38Weights[idx] > qwen38Ctx {
			qwen38Acc += qwen38Weights[idx] * 2
		} else {
			qwen38Acc -= qwen38Weights[idx]
		}
	}
	return qwen38Ctx
}
`
	k35 := StructuralCandidateKeys(qwen35, StructuralOptions{})
	k38 := StructuralCandidateKeys(qwen38, StructuralOptions{})
	if len(k35) == 0 {
		t.Fatal("expected non-empty alpha keys for qwen35")
	}
	if len(k35) != len(k38) {
		t.Fatalf("key count mismatch: qwen35=%d qwen38=%d", len(k35), len(k38))
	}
	for k := range k35 {
		if !k38[k] {
			t.Fatalf("expected qwen38 to share key %q", k)
		}
	}

	kDiff := StructuralCandidateKeys(differentTopology, StructuralOptions{})
	sameCount := 0
	for k := range k35 {
		if kDiff[k] {
			sameCount++
		}
	}
	if sameCount == len(k35) {
		t.Fatalf("topology change should alter at least one alpha window key, matched %d/%d", sameCount, len(k35))
	}
}

func TestAlphaWindowKeyBackendAndReuseBounds(t *testing.T) {
	cudaToks := goTokens(`func cudaLaunch(cudaDev int, cudaBuf []int) int { return cudaDev + cudaBuf[0] }`, false)
	vulkanToks := goTokens(`func vulkanLaunch(vulkanDev int, vulkanBuf []int) int { return vulkanDev + vulkanBuf[0] }`, false)
	if len(cudaToks) != len(vulkanToks) {
		t.Fatalf("token length mismatch: %d vs %d", len(cudaToks), len(vulkanToks))
	}
	kc := alphaWindowKey(cudaToks, 0, len(cudaToks))
	kv := alphaWindowKey(vulkanToks, 0, len(vulkanToks))
	if kc == "" || kc != kv {
		t.Fatalf("expected cuda and vulkan alpha keys to match: %q vs %q", kc, kv)
	}
	if !strings.Contains(kc, "I0\x1f") || !strings.Contains(kc, "func\x1f") {
		t.Fatalf("expected I0 and preserved keyword in %q", kc)
	}
	if alphaWindowKey(cudaToks, -1, 5) != "" || alphaWindowKey(cudaToks, 0, 0) != "" || alphaWindowKey(cudaToks, 1, len(cudaToks)) != "" {
		t.Fatal("expected out-of-bounds alphaWindowKey to return empty string")
	}

	litA := goTokens(`func f() string { return "alpha" }`, false)
	litB := goTokens(`func g() string { return "beta" }`, false)
	if alphaWindowKey(litA, 0, len(litA)) != alphaWindowKey(litB, 0, len(litB)) {
		t.Fatal("expected literals collapsed to L to preserve alpha key equality")
	}
}

func TestQueryStructuralFilesTestAwarenessAndSelfExclusion(t *testing.T) {
	recordingA := `package model
type v41AttnRecorder struct {
	calls []string
	count int
}
func (r *v41AttnRecorder) Record(name string, n int) int {
	if n <= 0 {
		return 0
	}
	for i := 0; i < n; i++ {
		r.calls = append(r.calls, name)
		r.count += i + 1
	}
	return r.count
}
`
	recordingB := `package model
type v41NormRecorder struct {
	events []string
	total  int
}
func (rec *v41NormRecorder) Record(op string, limit int) int {
	if limit <= 0 {
		return 0
	}
	for idx := 0; idx < limit; idx++ {
		rec.events = append(rec.events, op)
		rec.total += idx + 1
	}
	return rec.total
}
`
	distinct := `package model
func unrelatedMap(items map[string]int) int {
	acc := 1
	for _, v := range items {
		acc *= v + 3
	}
	return acc
}
`
	corpus := map[string]string{
		"internal/model/a_test.go": recordingA,
		"internal/model/b_test.go": recordingB,
		"internal/model/prod.go":   distinct,
	}
	files := []string{"internal/model/a_test.go", "internal/model/b_test.go", "internal/model/prod.go"}
	read := func(p string) (string, bool) {
		s, ok := corpus[p]
		return s, ok
	}

	noTests := QueryStructuralFiles(map[string]string{"internal/model/a_test.go": recordingA}, files, read, StructuralOptions{IncludeTests: false})
	if len(noTests["internal/model/a_test.go"]) != 0 {
		t.Fatalf("expected no test matches when IncludeTests=false, got %+v", noTests)
	}

	withTests := QueryStructuralFiles(map[string]string{"internal/model/a_test.go": recordingA}, files, read, StructuralOptions{IncludeTests: true})
	hits := withTests["internal/model/a_test.go"]
	if len(hits) != 1 || hits[0].File != "internal/model/b_test.go" {
		t.Fatalf("expected only b_test.go (self excluded) when IncludeTests=true, got %+v", hits)
	}
	if hits[0].Windows < 1 {
		t.Fatalf("expected positive matched windows, got %+v", hits[0])
	}
}

func TestQueryStructuralFilesIgnoresDataAndCapsMaxResults(t *testing.T) {
	dataOnly := `package model
var table = []struct {
	a string
	b string
	c string
	d string
	e string
	f string
	g string
}{
	{"1", "2", "3", "4", "5", "6", "7"},
	{"a", "b", "c", "d", "e", "f", "g"},
}
`
	if keys := StructuralCandidateKeys(dataOnly, StructuralOptions{}); len(keys) != 0 {
		t.Fatalf("expected 0 qualifying windows for data block, got %d", len(keys))
	}

	logicBlock := `package model
func f%d(xs []int) int {
	sum := 0
	for i := 0; i < len(xs); i++ {
		if xs[i] > 0 {
			sum += xs[i] * 2
		} else {
			sum -= xs[i]
		}
	}
	return sum
}
`
	corpus := map[string]string{
		"a.go": strings.ReplaceAll(logicBlock, "%d", "1"),
		"b.go": strings.ReplaceAll(logicBlock, "%d", "2"),
		"c.go": strings.ReplaceAll(logicBlock, "%d", "3"),
	}
	res := QueryStructuralFiles(
		map[string]string{"cand.go": corpus["a.go"]},
		[]string{"a.go", "b.go", "c.go"},
		func(p string) (string, bool) { s, ok := corpus[p]; return s, ok },
		StructuralOptions{MaxResults: 2},
	)
	if len(res["cand.go"]) != 2 {
		t.Fatalf("expected MaxResults=2 cap, got %d", len(res["cand.go"]))
	}
}
