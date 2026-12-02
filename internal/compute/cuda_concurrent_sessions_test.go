package compute

import "testing"

func TestConcurrentStreamsCapsAndProviderContract(t *testing.T) {
	caps := Caps{ConcurrentStreams: true}
	if !caps.ConcurrentStreams {
		t.Fatal("Caps.ConcurrentStreams must be settable")
	}
	var _ ConcurrentStreamProvider = (*concurrentSessionStub)(nil)
}

type concurrentSessionStub struct{}

func (*concurrentSessionStub) NewStream() (Backend, func(), error) {
	return Default(), func() {}, nil
}

func TestCUDASessionsLimitEnvParsing(t *testing.T) {
	cases := []struct {
		raw  string
		want int
	}{
		{"", 1},
		{"  ", 1},
		{"0", 1},
		{"1", 1},
		{"-2", 1},
		{"bad", 1},
		{"2", 2},
		{"4", 4},
	}
	for _, tc := range cases {
		if got := parseCUDAStreamConcurrencyLimit(tc.raw); got != tc.want {
			t.Errorf("parseCUDAStreamConcurrencyLimit(%q) = %d, want %d", tc.raw, got, tc.want)
		}
	}

	t.Setenv("FAK_CUDA_SESSIONS", "2")
	if got := cudaStreamConcurrencyLimit(); got != 2 {
		t.Fatalf("cudaStreamConcurrencyLimit() with FAK_CUDA_SESSIONS=2 = %d, want 2", got)
	}
}
