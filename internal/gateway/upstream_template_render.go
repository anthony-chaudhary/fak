package gateway

// codeUpstreamTemplateRender is the OpenAI-style error code for a chat-template render failure.
const codeUpstreamTemplateRender = "upstream_template_render"

const templateRenderMessagePrefix = "upstream chat template rejected this request's message shape (not retryable as-is; fix the message roles/order)"

func templateRenderMessage(body string) string {
	if detail := scrubForbiddenDetail(parseUpstream400(body).Message); detail != "" {
		return templateRenderMessagePrefix + ": " + detail
	}
	return templateRenderMessagePrefix
}
