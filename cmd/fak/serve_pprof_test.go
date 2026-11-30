package main

import (
	"bytes"
	"testing"
)

func TestServePprofLoopbackRefusal(t *testing.T) {
	cases := []struct {
		addr   string
		refuse bool
	}{
		{"127.0.0.1:6060", false},
		{"[::1]:6060", false},
		{"localhost:6060", false},
		{"127.0.0.2:6060", false},
		{":6060", true},
		{"0.0.0.0:6060", true},
		{"[::]:6060", true},
		{"192.168.1.10:6060", true},
		{"127.0.0.1.evil.example:6060", true},
		{"example.com:6060", true},
		{"127.0.0.1", true},
	}
	for _, c := range cases {
		got := servePprofRefusal(c.addr) != ""
		if got != c.refuse {
			t.Errorf("servePprofRefusal(%q) refused=%v, want %v", c.addr, got, c.refuse)
		}
	}
}

func TestStartServePprofUnsetIsNoop(t *testing.T) {
	var out bytes.Buffer
	stop := startServePprof(func(string) string { return "" }, &out)
	stop()
	if out.Len() != 0 {
		t.Errorf("unset FAK_SERVE_PPROF wrote output: %q", out.String())
	}
}

func TestStartServePprofRefusesNonLoopback(t *testing.T) {
	var out bytes.Buffer
	env := map[string]string{"FAK_SERVE_PPROF": "0.0.0.0:6060"}
	stop := startServePprof(func(k string) string { return env[k] }, &out)
	stop()
	if !bytes.Contains(out.Bytes(), []byte("not a loopback address")) {
		t.Errorf("expected loopback refusal on stderr, got %q", out.String())
	}
}
