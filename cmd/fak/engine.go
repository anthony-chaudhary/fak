package main

import (
	"os"

	"github.com/anthony-chaudhary/fak/internal/enginecli"
)

func cmdEngineCommand(argv []string) { os.Exit(enginecli.Run(os.Stdout, os.Stderr, argv)) }
