package gateway

import (
	"net/http"
	"net/http/httptest"
	"sync"
)

type inProcessTransport struct {
	handler http.Handler
	closed  <-chan struct{}
}

func (t *inProcessTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	select {
	case <-t.closed:
		return nil, http.ErrServerClosed
	default:
	}
	rec := httptest.NewRecorder()
	t.handler.ServeHTTP(rec, req)
	return rec.Result(), nil
}

type EmbeddedGateway struct {
	server   *Server
	client   *http.Client
	closeOne sync.Once
	closed   chan struct{}
}

func NewEmbeddedGateway(s *Server) *EmbeddedGateway {
	closed := make(chan struct{})
	return &EmbeddedGateway{
		server: s,
		client: &http.Client{Transport: &inProcessTransport{handler: s.Handler(), closed: closed}},
		closed: closed,
	}
}

func (e *EmbeddedGateway) Client() *http.Client {
	return e.client
}

func (e *EmbeddedGateway) Server() *Server {
	return e.server
}

func (e *EmbeddedGateway) Close() error {
	e.closeOne.Do(func() {
		close(e.closed)
		if e.server != nil {
			e.server.Close()
		}
	})
	return nil
}
