package gateway

func toolCallLogFinishReason(reason string) string {
	switch reason {
	case "stop", "length", "tool_calls", "function_call", "content_filter":
		return reason
	default:
		return "unknown"
	}
}
