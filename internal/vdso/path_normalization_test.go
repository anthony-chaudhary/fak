package vdso

import (
	"testing"
)

func TestPathNormalizationCanonicalizePath(t *testing.T) {
	cases := []struct {
		name string
		a    string
		b    string
	}{
		{name: "windows_vs_posix_drive", a: `C:\Work\Fak\pkg\Main.go`, b: `c:/work/fak/pkg/main.go`},
		{name: "dot_segments_and_slashes", a: `./pkg\sub\..\a.go`, b: `pkg/a.go`},
		{name: "redundant_slashes", a: `//work//sub/./file.txt`, b: `/work/sub/file.txt`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ca := CanonicalizePath(tc.a)
			cb := CanonicalizePath(tc.b)
			if ca == "" || ca != cb {
				t.Fatalf("CanonicalizePath(%q)=%q != CanonicalizePath(%q)=%q", tc.a, ca, tc.b, cb)
			}
		})
	}
}

func TestPathNormalizationTier2CacheHitParity(t *testing.T) {
	orig := isCaseInsensitiveOS
	isCaseInsensitiveOS = true
	defer func() { isCaseInsensitiveOS = orig }()

	v := New(64)
	v.SetGranularity(Resource)

	firstArgs := `{"file_path":"C:\\Work\\Fak\\README.md"}`
	first := roCall("Read", firstArgs)
	fillAndExpectHit(t, v, first, `ok`)

	variants := []string{
		`{"file_path":"c:/work/fak/readme.md"}`,
		`{"file_path":"c:/work/fak/./sub/../README.md"}`,
		`{"file_path":"C:\\work\\fak\\readme.md"}`,
	}
	for i, args := range variants {
		call := roCall("Read", args)
		if !hits(t, v, call) {
			t.Fatalf("variant %d (%s): expected tier-2 cache hit", i, args)
		}
		if got := v.argHashFor("Read", []byte(args)); got != v.argHashFor("Read", []byte(firstArgs)) {
			t.Fatalf("variant %d: hash %q != %q", i, got, v.argHashFor("Read", []byte(firstArgs)))
		}
	}

	// Ensure case-sensitive POSIX mode preserves distinct case when isCaseInsensitiveOS is false.
	isCaseInsensitiveOS = false
	hUpper := v.argHashFor("Read", []byte(`{"file_path":"/work/README.md"}`))
	hLower := v.argHashFor("Read", []byte(`{"file_path":"/work/readme.md"}`))
	if hUpper == hLower {
		t.Fatalf("expected distinct hashes on case-sensitive OS, both=%s", hUpper)
	}
}
