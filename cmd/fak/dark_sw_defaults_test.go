package main

import (
	"bytes"
	"testing"
)

func TestDarkSWDefaultsAndOptOut(t *testing.T) {
	vars := []string{
		"FAK_LOGITORACLE_FLIP_CALIB",
		"FAK_TOKENIZER_IMAGE_HEADER",
		"FAK_BENCHRUNS_GEOMEAN",
	}
	for _, name := range vars {
		t.Run(name, func(t *testing.T) {
			t.Setenv(name, "")
			if envDisabled(name) {
				t.Fatalf("%s unset should be enabled by default", name)
			}
			for _, on := range []string{"1", "true", "yes", "on"} {
				t.Setenv(name, on)
				if envDisabled(name) {
					t.Fatalf("%s=%q should be enabled", name, on)
				}
			}
			for _, off := range []string{"0", "false", "no", "off", "FALSE"} {
				t.Setenv(name, off)
				if !envDisabled(name) {
					t.Fatalf("%s=%q should disable feature", name, off)
				}
			}
		})
	}
}

func TestDoctorTelemetryFlipCalibAndImageHeaderDefaultOnAndOptOut(t *testing.T) {
	for _, tc := range []struct {
		name string
		val  string
	}{
		{name: "default-on", val: ""},
		{name: "opt-out-zero", val: "0"},
		{name: "opt-out-false", val: "false"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("FAK_LOGITORACLE_FLIP_CALIB", tc.val)
			t.Setenv("FAK_TOKENIZER_IMAGE_HEADER", tc.val)
			emptyHome := t.TempDir()
			t.Setenv("HOME", emptyHome)
			t.Setenv("USERPROFILE", emptyHome)
			var out, errBuf bytes.Buffer
			code := runDoctorTelemetry(&out, &errBuf, []string{"--json"})
			if code != 0 {
				t.Fatalf("runDoctorTelemetry code=%d stderr=%q stdout=%q", code, errBuf.String(), out.String())
			}
		})
	}
}
