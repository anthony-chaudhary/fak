package gateway

import (
	"fmt"
	"strings"
)

const (
	CtxPagingAuto = "auto"
	// CtxPagingOn pages oversize tool results regardless of client capability.
	CtxPagingOn = "on"
	// CtxPagingOff never pages: tool results reach the model byte-identical.
	CtxPagingOff = "off"

	ChatToolResultElideOn  = "on"
	ChatToolResultElideOff = "off"
)

func ParseCtxPagingMode(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "":
		return CtxPagingAuto, nil
	case CtxPagingAuto:
		return CtxPagingAuto, nil
	case CtxPagingOn, "1", "true", "yes", "enabled":
		return CtxPagingOn, nil
	case CtxPagingOff, "0", "false", "no", "disabled", "raw":
		return CtxPagingOff, nil
	}
	return "", fmt.Errorf("unknown ctx paging mode %q (want \"on\", \"off\" or \"auto\")", raw)
}

func ParseChatToolResultElideMode(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "":
		return ChatToolResultElideOn, nil
	case ChatToolResultElideOn, "1", "true", "yes", "enabled":
		return ChatToolResultElideOn, nil
	case ChatToolResultElideOff, "0", "false", "no", "disabled", "raw":
		return ChatToolResultElideOff, nil
	}
	return "", fmt.Errorf("unknown chat tool-result elide mode %q (want \"on\" or \"off\")", raw)
}

const (
	DefaultServeCtxPaging            = CtxPagingOff
	DefaultServeChatToolResultElide  = ChatToolResultElideOff
	DefaultServeCtxViewBudget        = 0
	DefaultServeCompactHistoryBudget = 0
	DefaultServeElideResultBytes     = 0
	DefaultServeElideStaleReads      = false
	DefaultServeVCacheAnchor         = false
	DefaultServeDeferColdTools       = false
)
