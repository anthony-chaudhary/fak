package main

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/gatewayauth"
)

const guardRouterPreflightHelperEnv = "FAK_TEST_GUARD_ROUTER_PREFLIGHT_ARGV"

func newProofRouterServer(t *testing.T, serverKey string, legacyHealthOnly bool) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case gatewayauth.KeyProofPath:
			if legacyHealthOnly {
				http.NotFound(w, r)
				return
			}
			gatewayauth.ServeKeyProof(w, r, serverKey)
		case "/healthz":
			if serverKey != "" {
				if encoded := r.Header.Get(routerAuthChallengeHeader); encoded != "" {
					if nonce, err := base64.StdEncoding.DecodeString(encoded); err == nil && len(nonce) == 32 { //boundarylint:ignore CHANGE_DETECTOR_TEST HMAC challenge nonce is a fixed 32-byte width
						mac := hmac.New(sha256.New, []byte(serverKey))
						_, _ = mac.Write([]byte(routerAuthProofDomain))
						_, _ = mac.Write(nonce)
						w.Header().Set(routerAuthProofHeader, base64.StdEncoding.EncodeToString(mac.Sum(nil)))
					}
				}
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		default:
			http.NotFound(w, r)
		}
	}))
}

func TestGuardRouterPreflightKeyPossession(t *testing.T) {
	nodeTestRedirectConfig(t)
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	t.Setenv(guardRouterKeyEnv, "")

	for _, legacy := range []bool{false, true} {
		mode := "key_proof_route"
		if legacy {
			mode = "legacy_healthz"
		}
		t.Run(mode, func(t *testing.T) {
			keyed := newProofRouterServer(t, "correct-router-key", legacy)
			defer keyed.Close()

			t.Run("missing_key_names_env_and_flag", func(t *testing.T) {
				up, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "anthropic", baseURL: keyed.URL}, func(string) string { return "" })
				if err != nil {
					t.Fatalf("resolveGuardRouterUpstream: %v", err)
				}
				err = guardPreflightRouter(up)
				if err == nil {
					t.Fatal("expected preflight error when router holds a key and none supplied")
				}
				if !strings.Contains(err.Error(), guardRouterKeyEnv) || !strings.Contains(err.Error(), "--api-key-env") {
					t.Fatalf("error = %q, want %s and --api-key-env", err.Error(), guardRouterKeyEnv)
				}
			})

			t.Run("wrong_ambient_key_names_source", func(t *testing.T) {
				up, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "anthropic", baseURL: keyed.URL}, func(name string) string {
					if name == guardRouterKeyEnv {
						return "wrong-key"
					}
					return ""
				})
				if err != nil {
					t.Fatalf("resolveGuardRouterUpstream: %v", err)
				}
				err = guardPreflightRouter(up)
				if err == nil || !strings.Contains(err.Error(), "$"+guardRouterKeyEnv) {
					t.Fatalf("error = %v, want key source $%s", err, guardRouterKeyEnv)
				}
			})

			t.Run("wrong_explicit_flag_key_names_flag_var", func(t *testing.T) {
				up, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "anthropic", baseURL: keyed.URL, apiKeyEnv: "CUSTOM_ROUTER_KEY"}, func(name string) string {
					if name == "CUSTOM_ROUTER_KEY" {
						return "wrong-key"
					}
					return ""
				})
				if err != nil {
					t.Fatalf("resolveGuardRouterUpstream: %v", err)
				}
				err = guardPreflightRouter(up)
				if err == nil || !strings.Contains(err.Error(), "CUSTOM_ROUTER_KEY") || !strings.Contains(err.Error(), "--api-key-env") {
					t.Fatalf("error = %v, want CUSTOM_ROUTER_KEY and --api-key-env", err)
				}
			})

			t.Run("matching_key_passes", func(t *testing.T) {
				up, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "anthropic", baseURL: keyed.URL}, func(name string) string {
					if name == guardRouterKeyEnv {
						return "correct-router-key"
					}
					return ""
				})
				if err != nil {
					t.Fatalf("resolveGuardRouterUpstream: %v", err)
				}
				if err := guardPreflightRouter(up); err != nil {
					t.Fatalf("guardPreflightRouter failed with valid key: %v", err)
				}
			})
		})
	}

	t.Run("keyless_router_passes_without_key", func(t *testing.T) {
		keyless := newProofRouterServer(t, "", false)
		defer keyless.Close()
		up, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "anthropic", baseURL: keyless.URL}, func(string) string { return "" })
		if err != nil {
			t.Fatalf("resolveGuardRouterUpstream: %v", err)
		}
		if err := guardPreflightRouter(up); err != nil {
			t.Fatalf("guardPreflightRouter failed for keyless router: %v", err)
		}
	})
}

func TestGuardRouterRefusesCleartextRemoteOrigin(t *testing.T) {
	nodeTestRedirectConfig(t)
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	t.Setenv(guardRouterKeyEnv, "")

	for _, origin := range []string{
		"http://router.example.com:8080",
		"http://10.0.0.5:8080",
		"http://198.51.100.20:8080",
	} {
		t.Run("refuse_"+origin, func(t *testing.T) {
			_, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "anthropic", baseURL: origin}, func(string) string { return "" })
			if err == nil || !strings.Contains(err.Error(), "https://") {
				t.Fatalf("origin %s err = %v, want cleartext refusal mentioning https://", origin, err)
			}
		})
	}

	for _, origin := range []string{
		"https://router.example.com:8443",
		"http://127.0.0.1:8080",
		"http://localhost:8080",
		"http://[::1]:8080",
	} {
		t.Run("allow_"+origin, func(t *testing.T) {
			if _, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "anthropic", baseURL: origin}, func(string) string { return "" }); err != nil {
				t.Fatalf("origin %s unexpectedly refused: %v", origin, err)
			}
		})
	}

	t.Run("allow_flag_opt_in", func(t *testing.T) {
		if _, err := resolveGuardRouterUpstream(guardRouterInputs{
			provider:       "anthropic",
			baseURL:        "http://10.0.0.5:8080",
			allowCleartext: true,
		}, func(string) string { return "" }); err != nil {
			t.Fatalf("flag opt-in refused: %v", err)
		}
	})

	t.Run("allow_env_opt_in", func(t *testing.T) {
		if _, err := resolveGuardRouterUpstream(guardRouterInputs{
			provider: "anthropic",
			baseURL:  "http://10.0.0.5:8080",
		}, func(name string) string {
			if name == guardRouterAllowCleartextEnv {
				return "1"
			}
			return ""
		}); err != nil {
			t.Fatalf("env opt-in refused: %v", err)
		}
	})
}

func TestGuardRouterPreflightCLIExitTwoHelperProcess(t *testing.T) {
	if raw := os.Getenv(guardRouterPreflightHelperEnv); raw != "" {
		_ = os.Unsetenv(guardRouterPreflightHelperEnv)
		var argv []string
		if err := json.Unmarshal([]byte(raw), &argv); err != nil {
			t.Fatalf("unmarshal argv: %v", err)
		}
		cmdGuard(argv)
		return
	}
	if m := os.Getenv("FAK_TEST_CHILD_MARKER"); m != "" {
		_ = os.WriteFile(m, []byte("ran"), 0o600)
	}
}

func runGuardRouterPreflightCLI(t *testing.T, extraEnv map[string]string, argv ...string) (int, string) {
	t.Helper()
	packed, err := json.Marshal(argv)
	if err != nil {
		t.Fatalf("marshal argv: %v", err)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestGuardRouterPreflightCLIExitTwoHelperProcess$")
	env := append(os.Environ(), guardRouterPreflightHelperEnv+"="+string(packed))
	for k, v := range extraEnv {
		env = append(env, k+"="+v)
	}
	cmd.Env = env
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	runErr := cmd.Run()
	code := 0
	if runErr != nil {
		exitErr, ok := runErr.(*exec.ExitError)
		if !ok {
			t.Fatalf("re-exec cmdGuard: %v\n%s", runErr, out.String())
		}
		code = exitErr.ExitCode()
	}
	return code, out.String()
}

func TestGuardRouterPreflightExitsTwoBeforeSpawn(t *testing.T) {
	keyed := newProofRouterServer(t, "real-secret", false)
	defer keyed.Close()

	marker := filepath.Join(t.TempDir(), "child-ran")
	fakeClaude := os.Args[0]

	t.Run("wrong_key_exits_2", func(t *testing.T) {
		code, out := runGuardRouterPreflightCLI(t, map[string]string{
			guardRouterKeyEnv:       "wrong-secret",
			"FAK_TEST_CHILD_MARKER": marker,
		}, "--router", "--base-url", keyed.URL, "--", fakeClaude, "-test.run=^TestGuardRouterPreflightCLIExitTwoHelperProcess$")
		if code != 2 {
			t.Fatalf("exit = %d, want 2\n%s", code, out)
		}
		if !strings.Contains(out, "$"+guardRouterKeyEnv) {
			t.Fatalf("output missing key source:\n%s", out)
		}
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("child spawned despite preflight refusal")
		}
	})

	t.Run("remote_cleartext_exits_2", func(t *testing.T) {
		code, out := runGuardRouterPreflightCLI(t, map[string]string{
			guardRouterKeyEnv:       "",
			"FAK_TEST_CHILD_MARKER": marker,
		}, "--router", "--base-url", "http://198.51.100.10:8080", "--", fakeClaude, "-test.run=^TestGuardRouterPreflightCLIExitTwoHelperProcess$")
		if code != 2 {
			t.Fatalf("exit = %d, want 2\n%s", code, out)
		}
		if !strings.Contains(out, "https://") {
			t.Fatalf("output missing https guidance:\n%s", out)
		}
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("child spawned despite cleartext refusal")
		}
	})
}
