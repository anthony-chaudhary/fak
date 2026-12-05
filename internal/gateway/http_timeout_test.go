package gateway

import (
	"os"
	"testing"
	"time"
)

func TestDurEnv(t *testing.T) {
	const name = "FAK_HTTP_WRITE_TIMEOUT_S"
	def := 90 * time.Second
	cases := []struct {
		set  bool
		val  string
		want time.Duration
	}{
		{false, "", def},                 // unset -> default
		{true, "", def},                  // empty -> default
		{true, "600", 600 * time.Second}, // raise for a slow CPU model
		{true, "0", 0},                   // explicit opt-out (no timeout)
		{true, "-5", def},                // negative rejected -> default
		{true, "abc", def},               // unparseable -> default
	}
	for _, c := range cases {
		if c.set {
			t.Setenv(name, c.val)
		} else {
			t.Setenv(name, "")
			os.Unsetenv(name)
		}
		if got := durEnv(name, def); got != c.want {
			t.Errorf("durEnv(%q=%q) = %v, want %v", name, c.val, got, c.want)
		}
	}
}
