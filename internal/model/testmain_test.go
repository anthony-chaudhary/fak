package model

import (
	"os"
	"runtime"
	"strings"
	"testing"
)

func TestMain(m *testing.M) {
	if strings.TrimSpace(os.Getenv("FAK_WORKERS")) == "" && strings.TrimSpace(os.Getenv("FAK_BUDGET")) == "" {
		if err := SetWorkers(min(8, runtime.NumCPU())); err != nil {
			panic(err)
		}
	}
	os.Exit(m.Run())
}
