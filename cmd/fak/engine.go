package main

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/enginecli"
)

const engineUsage = "usage: fak engine <init|gallery|selfcheck|components|reload|rollback|watch|dev|climb|witness|rsi>"

func cmdEngineCommand(argv []string) { os.Exit(runEngineCommand(os.Stdout, os.Stderr, argv)) }

func runEngineCommand(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, engineUsage)
		return 2
	}
	switch argv[0] {
	case "reload":
		return runEngineReload(stdout, stderr, argv[1:])
	case "rollback":
		return runEngineRollback(stdout, stderr, argv[1:])
	case "watch":
		return runEngineWatch(stdout, stderr, argv[1:])
	case "dev":
		return runEngineDev(stdout, stderr, argv[1:])
	case "climb":
		return runEngineClimb(stdout, stderr, argv[1:])
	case "witness":
		return runEngineWitness(stdout, stderr, argv[1:])
	case "components":
		if hasURLFlag(argv[1:]) || (len(argv) > 1 && argv[1] != "list" && argv[1] != "pin" && argv[1] != "unpin") {
			return runEngineComponents(stdout, stderr, argv[1:])
		}
		return enginecli.Run(stdout, stderr, argv)
	case "init", "gallery", "selfcheck", "rsi":
		return enginecli.Run(stdout, stderr, argv)
	default:
		return enginecli.Run(stdout, stderr, argv)
	}
}

func hasURLFlag(argv []string) bool {
	for _, a := range argv {
		if a == "--url" || a == "-url" || strings.HasPrefix(a, "--url=") || strings.HasPrefix(a, "-url=") {
			return true
		}
	}
	return false
}
