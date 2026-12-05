package main

import (
	"os"

	"github.com/anthony-chaudhary/fak/internal/enginecli"
)

func main() {
	os.Exit(enginecli.Run(os.Stdout, os.Stderr, os.Args[1:]))
}
