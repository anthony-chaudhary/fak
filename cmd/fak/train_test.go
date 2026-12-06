package main

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/train"
)

// fak-test:runtime fast est=1s
func TestRunTrainSelfTestJSON(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := runTrain(&stdout, &stderr, []string{"--self-test", "--json"}); code != 0 {
		t.Fatalf("runTrain --self-test --json exit=%d stderr=%s", code, stderr.String())
	}
	var res train.TrainResult
	if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
		t.Fatalf("decode output: %v (%s)", err, stdout.String())
	}
	if !res.OK || res.FinalLoss >= res.InitialLoss || res.Tensors != 2 {
		t.Fatalf("unexpected train self-test result: %+v", res)
	}
}
