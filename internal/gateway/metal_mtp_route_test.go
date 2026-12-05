package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type metalMTPRoutePlanner struct {
	agent.Planner
	coord    *model.MetalMTPCoordinator
	admitted bool
}

func (p *metalMTPRoutePlanner) MetalMTPCoordinator() *model.MetalMTPCoordinator {
	return p.coord
}

func (p *metalMTPRoutePlanner) MetalMTPAdmitted() bool { return p.admitted }

func TestOpenAICompletionMetalMTPRoute(t *testing.T) {
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	t.Setenv("FAK_INKERNEL_MAX_TOKENS", "4")

	m := model.NewSyntheticQwen38MTP()
	m.Quantize()

	localPlanner := agent.NewInKernelPlanner(m, newByteLevelTokenizer(t), "local", false, nil, false)
	coord, err := model.NewMetalMTPCoordinator(nil, model.DefaultMetalMTPConfig())
	if err != nil {
		t.Fatalf("NewMetalMTPCoordinator: %v", err)
	}
	localPlanner.SetMetalMTPCoordinator(coord)
	t.Cleanup(func() {
		localPlanner.DisableMetalMTP()
		_ = coord.Close()
	})

	proxyPlanner := agent.NewMockPlanner("remote-model")
	dual, err := NewDualPlanner(proxyPlanner, localPlanner, "local")
	if err != nil {
		t.Fatalf("NewDualPlanner: %v", err)
	}

	srv := &Server{
		model:   "remote-model",
		planner: dual,
		logf:    func(format string, args ...any) { t.Logf(format, args...) },
		k:       kernel.New("test"),
	}
	srv.metrics = newGatewayMetrics(time.Now())
	srv.SetMetalMTPCoordinator(coord)

	if !srv.isMetalMTPActive("local") {
		t.Fatal("expected isMetalMTPActive('local') == true")
	}

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	payload := `{"model":"remote-model","messages":[{"role":"user","content":"hi"}],"temperature":0}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("remote POST /v1/chat/completions: %v", err)
	}
	body, bodyErr := io.ReadAll(resp.Body)
	if bodyErr != nil {
		t.Fatalf("remote arm: read body: %v", bodyErr)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("remote arm: status = %d, want 200; body = %s", resp.StatusCode, string(body))
	}
	if got := resp.Header.Get(HeaderSpeculative); got != "" {
		t.Fatalf("remote must not inherit local Metal MTP header: %s = %q, want empty", HeaderSpeculative, got)
	}

	testMetalMTPAdmissionRoute(t, coord, true, SpeculativeMTPMetal)
}

func TestOpenAICompletionMetalMTPDeniedAdmissionStaysOrdinary(t *testing.T) {
	coord, err := model.NewMetalMTPCoordinator(nil, model.DefaultMetalMTPConfig())
	if err != nil {
		t.Fatalf("NewMetalMTPCoordinator: %v", err)
	}
	defer coord.Close()
	testMetalMTPAdmissionRoute(t, coord, false, "")
}

func testMetalMTPAdmissionRoute(t *testing.T, coord *model.MetalMTPCoordinator, admitted bool, want string) {
	t.Helper()
	planner := &metalMTPRoutePlanner{
		Planner:  agent.NewMockPlanner("local"),
		coord:    coord,
		admitted: admitted,
	}
	routeServer := &Server{
		model:   "local",
		planner: planner,
		logf:    func(format string, args ...any) { t.Logf(format, args...) },
		k:       kernel.New("test"),
	}
	routeServer.metrics = newGatewayMetrics(time.Now())
	routeHTTP := httptest.NewServer(routeServer.Handler())
	defer routeHTTP.Close()

	payload := `{"model":"local","messages":[{"role":"user","content":"hi"}],"temperature":0}`
	resp, err := http.Post(routeHTTP.URL+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200; body = %s", resp.StatusCode, body)
	}
	if got := resp.Header.Get(HeaderSpeculative); got != want {
		t.Fatalf("%s = %q, want %q", HeaderSpeculative, got, want)
	}
}
