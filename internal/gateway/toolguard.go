package gateway

import (
	"fmt"
	"strings"
)

const (
	// ToolGuardOn arms the interception floor (the historical behavior).
	ToolGuardOn  = "on"
	ToolGuardOff = "off"
)

func ParseToolGuardMode(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "":
		return ToolGuardOn, nil
	case ToolGuardOn, "1", "true", "yes", "enabled":
		return ToolGuardOn, nil
	case ToolGuardOff, "0", "false", "no", "disabled", "raw":
		return ToolGuardOff, nil
	}
	return "", fmt.Errorf("unknown tool guard mode %q (want \"on\" or \"off\")", raw)
}
