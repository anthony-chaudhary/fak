package openaibase

import (
	"errors"
	"strings"
	"testing"
)

func TestV1BaseTable(t *testing.T) {
	cases := []struct {
		name    string
		in      string
		want    string
		wantErr string
	}{
		{name: "empty", in: "", wantErr: CodeEmpty},
		{name: "blank", in: "   ", wantErr: CodeEmpty},
		{name: "bare host port", in: "http://box:8080", want: "http://box:8080/v1"},
		{name: "bare https", in: "https://api.example.com", want: "https://api.example.com/v1"},
		{name: "trailing slash", in: "http://box:8080/", want: "http://box:8080/v1"},
		{name: "spaces around", in: "  http://box:8080  ", want: "http://box:8080/v1"},
		{name: "already v1", in: "http://box:8080/v1", want: "http://box:8080/v1"},
		{name: "v1 trailing slash", in: "http://box:8080/v1/", want: "http://box:8080/v1"},
		{name: "v3 kept", in: "http://box:8080/v3", want: "http://box:8080/v3"},
		{name: "v1beta kept", in: "https://gen.example.com/v1beta", want: "https://gen.example.com/v1beta"},
		{name: "non-version prefix gets v1", in: "http://gw.example.com/proxy", want: "http://gw.example.com/proxy/v1"},
		{name: "no scheme invalid", in: "box:8080", wantErr: CodeInvalid},
		{name: "scheme no host invalid", in: "http://", wantErr: CodeInvalid},
		{name: "bad scheme invalid", in: "ftp://box/v1", wantErr: CodeInvalid},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := V1Base(tc.in)
			if tc.wantErr != "" {
				var typed *Error
				if !errors.As(err, &typed) || typed.Code != tc.wantErr {
					t.Fatalf("V1Base(%q) error = %v, want typed %s", tc.in, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("V1Base(%q) error = %v", tc.in, err)
			}
			if got != tc.want {
				t.Errorf("V1Base(%q) = %q, want %q", tc.in, got, tc.want)
			}
			again, err := V1Base(got)
			if err != nil || again != got {
				t.Errorf("V1Base not idempotent: V1Base(%q) = %q, %v", got, again, err)
			}
		})
	}
}

func TestOriginStripsV1(t *testing.T) {
	cases := map[string]string{
		"http://box:8080/v1":  "http://box:8080",
		"http://box:8080/v1/": "http://box:8080",
		"http://box:8080":     "http://box:8080",
		"http://box:8080/":    "http://box:8080",
	}
	for in, want := range cases {
		if got := Origin(in); got != want {
			t.Errorf("Origin(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestEndpointNeverDoublesV1(t *testing.T) {
	bases := []string{"http://box:8080", "http://box:8080/", "http://box:8080/v1", "http://box:8080/v1/"}
	paths := []string{"models", "/models", "chat/completions", "/chat/completions", "fak/perf/recent", "v1/models"}
	want := map[string]string{
		"models":            "http://box:8080/v1/models",
		"/models":           "http://box:8080/v1/models",
		"chat/completions":  "http://box:8080/v1/chat/completions",
		"/chat/completions": "http://box:8080/v1/chat/completions",
		"fak/perf/recent":   "http://box:8080/v1/fak/perf/recent",
		"v1/models":         "http://box:8080/v1/models",
	}
	for _, base := range bases {
		for _, p := range paths {
			got, err := Endpoint(base, p)
			if err != nil {
				t.Fatalf("Endpoint(%q, %q) error = %v", base, p, err)
			}
			if strings.Contains(got, "/v1/v1") {
				t.Errorf("Endpoint(%q, %q) = %q doubles /v1", base, p, got)
			}
			if got != want[p] {
				t.Errorf("Endpoint(%q, %q) = %q, want %q", base, p, got, want[p])
			}
		}
	}
	if _, err := Endpoint("", "models"); err == nil {
		t.Error("Endpoint(empty, models) = nil error, want typed refusal")
	}
}

func TestVersionSegmentIsStrict(t *testing.T) {
	// "v2ray" is a proxy path segment, not a version surface, so it must get /v1 appended.
	got, err := V1Base("http://h/proxy/v2ray")
	if err != nil || got != "http://h/proxy/v2ray/v1" {
		t.Errorf("V1Base(v2ray) = %q, %v; want /v1 appended", got, err)
	}
	got, err = V1Base("http://h/v2")
	if err != nil || got != "http://h/v2" {
		t.Errorf("V1Base(v2) = %q, %v; want unchanged", got, err)
	}
}

func TestOriginStripsAnyVersionSegment(t *testing.T) {
	cases := map[string]string{
		"http://box:8080/v3":         "http://box:8080",
		"https://gen.example/v1beta": "https://gen.example",
		"http://gw/proxy/v1":         "http://gw/proxy",
		"http://gw/proxy/v2ray":      "http://gw/proxy/v2ray",
		"http://v1":                  "http://v1",
	}
	for in, want := range cases {
		if got := Origin(in); got != want {
			t.Errorf("Origin(%q) = %q, want %q", in, got, want)
		}
	}
}
