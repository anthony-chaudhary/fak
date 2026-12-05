package gateway

import (
	"bytes"
	"encoding/json"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/relay"
	"github.com/anthony-chaudhary/fak/internal/turntaxmeter"
)

const a2aReasonWebhookNotAllowlisted = "WEBHOOK_URL_NOT_ALLOWLISTED"

var a2aWebhookOverheadBudget = turntaxmeter.Budget{
	Rung:            "a2a_webhook",
	Method:          "notify",
	MaxNS:           5_000_000_000, // 5s: a single best-effort notify POST over the network
	MaxTokenDelta:   0,             // a pointer body adds no model tokens
	SubprocessBound: true,          // network-bound, like the git-spawning witness gate
}

func a2aCheckWebhookOverhead(elapsed time.Duration) (breach bool, reason string) {
	span := turntaxmeter.Span{Rung: "a2a_webhook", Method: "notify", ElapsedNS: elapsed.Nanoseconds()}
	b := a2aWebhookOverheadBudget
	if span.ElapsedNS > b.MaxNS || span.TokenDelta > b.MaxTokenDelta {
		return true, turntaxmeter.OverheadBudgetExceeded
	}
	return false, ""
}

type a2aPushNotification struct {
	// TaskID is the task whose transition triggered this notification.
	TaskID     string                 `json:"task_id"`
	RefetchURL string                 `json:"refetch_url"`
	Progress   relay.VerifiedProgress `json:"progress"`
	// SentAt is a display-only send timestamp; it is not a status a receiver consumes.
	SentAt string `json:"sent_at,omitempty"`
}

type a2aPushConfig struct {
	URL       string    `json:"url"`
	CallerID  string    `json:"caller_id,omitempty"`
	CreatedAt time.Time `json:"created_at"`
}

type a2aPushStore struct {
	mu            sync.RWMutex
	configs       map[string]a2aPushConfig // keyed by task id
	allow         map[string]bool          // allowlisted hostnames (lowercased); empty ⇒ deny all
	allowLoopback bool
	client        *http.Client
	// meter counters (atomic): deliveries fired, admission refusals, overhead breaches.
	delivered uint64
	refused   uint64
	breaches  uint64
}

func newA2APushStore() *a2aPushStore {
	return &a2aPushStore{
		configs: make(map[string]a2aPushConfig),
		allow:   make(map[string]bool),
		client:  &http.Client{Timeout: 10 * time.Second},
	}
}

var (
	a2aPushMu        sync.Mutex
	a2aPushSingleton *a2aPushStore
)

func getA2APushStore() *a2aPushStore {
	a2aPushMu.Lock()
	defer a2aPushMu.Unlock()
	if a2aPushSingleton == nil {
		a2aPushSingleton = newA2APushStore()
	}
	return a2aPushSingleton
}

func (ps *a2aPushStore) setConfig(taskID string, cfg a2aPushConfig) {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	if _, exists := ps.configs[taskID]; !exists && len(ps.configs) >= a2aMaxTasks {
		var oldestID string
		var oldestAt time.Time
		for id, c := range ps.configs {
			if oldestID == "" || c.CreatedAt.Before(oldestAt) {
				oldestID = id
				oldestAt = c.CreatedAt
			}
		}
		if oldestID != "" {
			delete(ps.configs, oldestID)
		}
	}
	ps.configs[taskID] = cfg
}

func deleteA2APushConfigIfInitialized(taskID string) {
	a2aPushMu.Lock()
	ps := a2aPushSingleton
	a2aPushMu.Unlock()
	if ps == nil {
		return
	}
	ps.mu.Lock()
	delete(ps.configs, taskID)
	ps.mu.Unlock()
}

func (s *Server) SetA2APushWebhookAllowlist(hosts []string, allowLoopback bool) {
	ps := getA2APushStore()
	ps.mu.Lock()
	defer ps.mu.Unlock()
	ps.allow = make(map[string]bool, len(hosts))
	for _, h := range hosts {
		if h = strings.ToLower(strings.TrimSpace(h)); h != "" {
			ps.allow[h] = true
		}
	}
	ps.allowLoopback = allowLoopback
}

func a2aBlockedIP(ip net.IP) bool {
	return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsUnspecified()
}

func a2aWebhookSyntacticOK(rawURL string) bool {
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || u == nil {
		return false
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return false
	}
	return u.Hostname() != ""
}

func a2aWebhookAdmit(rawURL string, allow map[string]bool, allowLoopback bool) (*url.URL, string) {
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || u == nil || u.Host == "" {
		return nil, a2aReasonWebhookNotAllowlisted
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return nil, a2aReasonWebhookNotAllowlisted
	}
	host := u.Hostname()
	if host == "" {
		return nil, a2aReasonWebhookNotAllowlisted
	}
	if len(allow) == 0 || !allow[strings.ToLower(host)] {
		return nil, a2aReasonWebhookNotAllowlisted
	}
	if ip := net.ParseIP(host); ip != nil && a2aBlockedIP(ip) && !allowLoopback {
		return nil, a2aReasonWebhookNotAllowlisted
	}
	return u, ""
}

func (ps *a2aPushStore) allowSnapshot() (allow map[string]bool, allowLoopback bool, client *http.Client) {
	ps.mu.RLock()
	defer ps.mu.RUnlock()
	allow = make(map[string]bool, len(ps.allow))
	for h := range ps.allow {
		allow[h] = true
	}
	client = ps.client
	if client == nil {
		client = &http.Client{Timeout: 10 * time.Second}
	}
	return allow, ps.allowLoopback, client
}

func (ps *a2aPushStore) deliver(taskID string, note a2aPushNotification, logf func(string, ...any)) (fired bool, reason string) {
	ps.mu.RLock()
	cfg, ok := ps.configs[taskID]
	ps.mu.RUnlock()
	if !ok {
		return false, "" // no webhook registered for this task — nothing to deliver
	}
	allow, allowLoopback, client := ps.allowSnapshot()

	u, refuse := a2aWebhookAdmit(cfg.URL, allow, allowLoopback)
	if refuse != "" {
		atomic.AddUint64(&ps.refused, 1)
		a2aPushLogf(logf, "gateway: A2A push refused task=%s reason=%s url=%q (never dialed)", taskID, refuse, cfg.URL)
		return false, refuse
	}

	body, err := json.Marshal(note)
	if err != nil {
		a2aPushLogf(logf, "gateway: A2A push marshal failed task=%s: %v", taskID, err)
		return false, ""
	}
	req, err := http.NewRequest(http.MethodPost, u.String(), bytes.NewReader(body))
	if err != nil {
		a2aPushLogf(logf, "gateway: A2A push build request failed task=%s: %v", taskID, err)
		return false, ""
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", "fak-a2a-push/1")

	start := time.Now()
	resp, err := client.Do(req)
	elapsed := time.Since(start)

	if breach, tok := a2aCheckWebhookOverhead(elapsed); breach {
		atomic.AddUint64(&ps.breaches, 1)
		a2aPushLogf(logf, "gateway: A2A push %s task=%s elapsed=%s budget=%dns", tok, taskID, elapsed, a2aWebhookOverheadBudget.MaxNS)
	}
	if err != nil {
		a2aPushLogf(logf, "gateway: A2A push delivery error task=%s url=%q: %v (best-effort, not retried)", taskID, u.String(), err)
		atomic.AddUint64(&ps.delivered, 1)
		return true, ""
	}
	// Drain+close so the connection can be reused; the body is not consumed as progress.
	if resp.Body != nil {
		_ = resp.Body.Close()
	}
	atomic.AddUint64(&ps.delivered, 1)
	return true, ""
}

// a2aPushLogf calls logf only when it is wired (a bare Server has none).
func a2aPushLogf(logf func(string, ...any), format string, args ...any) {
	if logf != nil {
		logf(format, args...)
	}
}

func (s *Server) a2aOnTaskTransition(task *a2aTask) {
	if task == nil || !a2aTerminalState(task.State) {
		return
	}
	ps := getA2APushStore()
	// Fast no-op when nothing is registered — avoid building a body for the common case.
	ps.mu.RLock()
	_, registered := ps.configs[task.TaskID]
	ps.mu.RUnlock()
	if !registered {
		return
	}
	note := a2aPushNotification{
		TaskID:     task.TaskID,
		RefetchURL: "/a2a/v1/tasks/" + task.TaskID,
		Progress:   a2aVerifiedProgress(task, nil),
		SentAt:     time.Now().UTC().Format(time.RFC3339),
	}
	ps.deliver(task.TaskID, note, s.logf)
}

type a2aSetPushRequest struct {
	URL                    string `json:"url"`
	PushNotificationConfig *struct {
		URL string `json:"url"`
	} `json:"pushNotificationConfig"`
}

func (r a2aSetPushRequest) url() string {
	if u := strings.TrimSpace(r.URL); u != "" {
		return u
	}
	if r.PushNotificationConfig != nil {
		return strings.TrimSpace(r.PushNotificationConfig.URL)
	}
	return ""
}

func (s *Server) handleA2ASetPushConfig(w http.ResponseWriter, r *http.Request, taskID string) {
	callerID := r.Header.Get("X-Caller-ID")
	if callerID == "" {
		writeErr(w, http.StatusUnauthorized, "caller identity required")
		return
	}
	store := getA2AStore()
	store.mu.RLock()
	task, exists := store.tasks[taskID]
	var owner string
	if exists {
		owner = task.CallerID
	}
	store.mu.RUnlock()
	if !exists {
		writeErr(w, http.StatusNotFound, "task not found")
		return
	}
	if owner != "" && owner != callerID {
		writeErr(w, http.StatusForbidden, "task not owned by caller")
		return
	}

	var req a2aSetPushRequest
	if !decodeRequestBody(w, r, &req) {
		return // decodeRequestBody already wrote the 400
	}
	target := req.url()
	if target == "" {
		writeErr(w, http.StatusBadRequest, "url required")
		return
	}
	if !a2aWebhookSyntacticOK(target) {
		writeErrCode(w, http.StatusBadRequest, a2aReasonWebhookNotAllowlisted, "webhook url must be a well-formed http(s) URL with a host")
		return
	}

	cfg := a2aPushConfig{URL: target, CallerID: callerID, CreatedAt: time.Now().UTC()}
	ps := getA2APushStore()
	ps.setConfig(taskID, cfg)

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"task_id":    taskID,
		"url":        cfg.URL,
		"caller_id":  cfg.CallerID,
		"created_at": cfg.CreatedAt.Format(time.RFC3339),
	})
}

func (s *Server) handleA2AGetPushConfig(w http.ResponseWriter, r *http.Request, taskID string) {
	callerID := r.Header.Get("X-Caller-ID")
	if callerID == "" {
		writeErr(w, http.StatusUnauthorized, "caller identity required")
		return
	}
	store := getA2AStore()
	store.mu.RLock()
	task, exists := store.tasks[taskID]
	var owner string
	if exists {
		owner = task.CallerID
	}
	store.mu.RUnlock()
	if !exists {
		writeErr(w, http.StatusNotFound, "task not found")
		return
	}
	if owner != "" && owner != callerID {
		writeErr(w, http.StatusForbidden, "task not owned by caller")
		return
	}

	ps := getA2APushStore()
	ps.mu.RLock()
	cfg, ok := ps.configs[taskID]
	ps.mu.RUnlock()
	if !ok {
		writeErr(w, http.StatusNotFound, "no push notification config registered for task")
		return
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"task_id":    taskID,
		"url":        cfg.URL,
		"caller_id":  cfg.CallerID,
		"created_at": cfg.CreatedAt.Format(time.RFC3339),
	})
}
