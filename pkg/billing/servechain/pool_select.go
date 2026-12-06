package servechain

import (
	"context"
	"net/url"
)

type BackendSelection struct {
	BaseURL       *url.URL
	UpstreamModel string
	Release       func(ok bool)
}

type BackendSelector func(ctx context.Context, tenantID, servedModel string, payload map[string]any) (BackendSelection, error)

type HTTPStatusError interface {
	error
	HTTPStatus() int
	ErrorCode() string
}
