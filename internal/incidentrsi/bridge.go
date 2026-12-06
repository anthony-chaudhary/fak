package incidentrsi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"
)

type FaultSource string

const (
	SourceHook    FaultSource = "hook"
	SourceGateway FaultSource = "gateway"
)

type FaultClass string

const (
	ClassUnexpectedInternal FaultClass = "unexpected_internal"
	ClassExpectedUser       FaultClass = "expected_user"
	ClassExpectedConfig     FaultClass = "expected_config"
	ClassExpectedProvider   FaultClass = "expected_provider"
	ClassInvalid            FaultClass = "invalid"
)

type DecisionAction string

const (
	ActionLaunched     DecisionAction = "launched"
	ActionIgnored      DecisionAction = "ignored"
	ActionDebounced    DecisionAction = "debounced"
	ActionDeduplicated DecisionAction = "deduplicated"
	ActionBudgetCapped DecisionAction = "budget_capped"
)

var (
	ErrExpectedUser     = errors.New("expected user error")
	ErrExpectedConfig   = errors.New("expected config error")
	ErrExpectedProvider = errors.New("expected provider error")
)

type ClassifiedError interface {
	error
	FaultClass() FaultClass
}

type OpenIncidentStore interface {
	IsOpen(fingerprint string) (incidentID string, open bool)
}

type FaultEvent struct {
	Source     FaultSource
	Component  string
	Operation  string
	Code       string
	Err        error
	Message    string
	Panic      bool
	HTTPStatus int
	Timestamp  time.Time
	Metadata   map[string]string
}

type Config struct {
	Cooldown         time.Duration
	MaxLaunches      int
	MaxSummaryBytes  int
	MaxMetadataKeys  int
	MaxMetadataBytes int
	OpenStore        OpenIncidentStore
	Now              func() time.Time
}

func DefaultConfig() Config {
	return Config{
		Cooldown:         5 * time.Minute,
		MaxLaunches:      64,
		MaxSummaryBytes:  256,
		MaxMetadataKeys:  8,
		MaxMetadataBytes: 128,
		Now:              time.Now,
	}
}

type LaunchReceipt struct {
	ReceiptID   string
	Fingerprint string
	Source      FaultSource
	Component   string
	Operation   string
	Code        string
	Summary     string
	LaunchedAt  time.Time
	Metadata    map[string]string
	Status      string
}

type Decision struct {
	Action             DecisionAction
	Class              FaultClass
	Fingerprint        string
	Reason             string
	ExistingIncidentID string
	SuppressedCount    int
	Receipt            *LaunchReceipt
}

type IncidentBridge struct {
	mu           sync.Mutex
	cfg          Config
	lastEmitted  map[string]time.Time
	burstCounts  map[string]int
	openIncident map[string]string
	launchCount  int
	receipts     []LaunchReceipt
}

func NewIncidentBridge(cfg Config) *IncidentBridge {
	def := DefaultConfig()
	if cfg.Cooldown < 0 {
		cfg.Cooldown = def.Cooldown
	}
	if cfg.MaxSummaryBytes <= 0 {
		cfg.MaxSummaryBytes = def.MaxSummaryBytes
	}
	if cfg.MaxMetadataKeys <= 0 {
		cfg.MaxMetadataKeys = def.MaxMetadataKeys
	}
	if cfg.MaxMetadataBytes <= 0 {
		cfg.MaxMetadataBytes = def.MaxMetadataBytes
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	return &IncidentBridge{
		cfg:          cfg,
		lastEmitted:  make(map[string]time.Time),
		burstCounts:  make(map[string]int),
		openIncident: make(map[string]string),
	}
}

func (b *IncidentBridge) RegisterOpenIncident(fingerprint, incidentID string) {
	if fingerprint == "" {
		return
	}
	if incidentID == "" {
		incidentID = "open-" + shortFingerprint(fingerprint)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.openIncident[fingerprint] = incidentID
}

func (b *IncidentBridge) ResolveIncident(fingerprint string) {
	if fingerprint == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	delete(b.openIncident, fingerprint)
}

func (b *IncidentBridge) Receipts() []LaunchReceipt {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]LaunchReceipt, len(b.receipts))
	copy(out, b.receipts)
	return out
}

func (b *IncidentBridge) Process(ev FaultEvent) Decision {
	class := ClassifyFault(ev)
	if class != ClassUnexpectedInternal {
		return Decision{
			Action: ActionIgnored,
			Class:  class,
			Reason: string(class),
		}
	}

	fp := Fingerprint(ev)

	b.mu.Lock()
	defer b.mu.Unlock()

	now := ev.Timestamp
	if now.IsZero() {
		now = b.cfg.Now()
	}

	if b.cfg.OpenStore != nil {
		if id, open := b.cfg.OpenStore.IsOpen(fp); open {
			b.burstCounts[fp]++
			return Decision{
				Action:             ActionDeduplicated,
				Class:              class,
				Fingerprint:        fp,
				Reason:             "known_open_incident",
				ExistingIncidentID: id,
				SuppressedCount:    b.burstCounts[fp],
			}
		}
	}

	if id, open := b.openIncident[fp]; open {
		if last, ok := b.lastEmitted[fp]; ok && b.cfg.Cooldown > 0 && now.Sub(last) < b.cfg.Cooldown {
			b.burstCounts[fp]++
			return Decision{
				Action:             ActionDebounced,
				Class:              class,
				Fingerprint:        fp,
				Reason:             "cooldown_active",
				ExistingIncidentID: id,
				SuppressedCount:    b.burstCounts[fp],
			}
		}
		b.burstCounts[fp]++
		return Decision{
			Action:             ActionDeduplicated,
			Class:              class,
			Fingerprint:        fp,
			Reason:             "known_open_incident",
			ExistingIncidentID: id,
			SuppressedCount:    b.burstCounts[fp],
		}
	}

	if last, ok := b.lastEmitted[fp]; ok && b.cfg.Cooldown > 0 && now.Sub(last) < b.cfg.Cooldown {
		b.burstCounts[fp]++
		return Decision{
			Action:          ActionDebounced,
			Class:           class,
			Fingerprint:     fp,
			Reason:          "cooldown_active",
			SuppressedCount: b.burstCounts[fp],
		}
	}

	if b.cfg.MaxLaunches > 0 && b.launchCount >= b.cfg.MaxLaunches {
		return Decision{
			Action:      ActionBudgetCapped,
			Class:       class,
			Fingerprint: fp,
			Reason:      "max_launches_reached",
		}
	}

	receiptID := fmt.Sprintf("rsi-%s-%d", shortFingerprint(fp), b.launchCount+1)
	receipt := LaunchReceipt{
		ReceiptID:   receiptID,
		Fingerprint: fp,
		Source:      ev.Source,
		Component:   strings.TrimSpace(ev.Component),
		Operation:   strings.TrimSpace(ev.Operation),
		Code:        normalizeCode(ev.Code),
		Summary:     truncateUTF8(faultMessage(ev), b.cfg.MaxSummaryBytes),
		LaunchedAt:  now,
		Metadata:    boundMetadata(ev.Metadata, b.cfg.MaxMetadataKeys, b.cfg.MaxMetadataBytes),
		Status:      "launched",
	}

	b.lastEmitted[fp] = now
	b.burstCounts[fp] = 0
	b.openIncident[fp] = receiptID
	b.launchCount++
	b.receipts = append(b.receipts, receipt)

	return Decision{
		Action:      ActionLaunched,
		Class:       class,
		Fingerprint: fp,
		Reason:      "unexpected_internal_fault",
		Receipt:     &receipt,
	}
}

func ClassifyFault(ev FaultEvent) FaultClass {
	if ev.Source != SourceHook && ev.Source != SourceGateway {
		return ClassInvalid
	}
	if ev.Err == nil && strings.TrimSpace(ev.Message) == "" && !ev.Panic {
		return ClassInvalid
	}
	if ev.Panic {
		return ClassUnexpectedInternal
	}
	if ev.Err != nil {
		var classified ClassifiedError
		if errors.As(ev.Err, &classified) {
			c := classified.FaultClass()
			if c != "" {
				return c
			}
		}
		if errors.Is(ev.Err, ErrExpectedUser) || errors.Is(ev.Err, context.Canceled) {
			return ClassExpectedUser
		}
		if errors.Is(ev.Err, ErrExpectedConfig) {
			return ClassExpectedConfig
		}
		if errors.Is(ev.Err, ErrExpectedProvider) {
			return ClassExpectedProvider
		}
	}

	switch normalizeCode(ev.Code) {
	case "USER_ABORT", "USER_CANCEL", "INVALID_INPUT", "INVALID_REQUEST", "UNAUTHORIZED", "FORBIDDEN", "POLICY_BLOCK", "BAD_ARGS":
		return ClassExpectedUser
	case "BAD_CONFIG", "CONFIG_ERROR", "MISSING_CONFIG", "MISSING_API_KEY", "INVALID_CONFIG", "UNCONFIGURED":
		return ClassExpectedConfig
	case "PROVIDER_ERROR", "PROVIDER_TIMEOUT", "PROVIDER_UNAVAILABLE", "RATE_LIMIT", "QUOTA_EXCEEDED", "UPSTREAM_5XX", "UPSTREAM_TIMEOUT":
		return ClassExpectedProvider
	}

	switch ev.HTTPStatus {
	case 400, 401, 403, 404, 409, 422:
		return ClassExpectedUser
	case 429, 502, 503, 504:
		return ClassExpectedProvider
	case 500:
		return ClassUnexpectedInternal
	}

	msg := strings.ToLower(faultMessage(ev))
	if containsAny(msg, "missing config", "invalid config", "bad config", "config not found", "missing api key", "not configured") {
		return ClassExpectedConfig
	}
	if containsAny(msg, "rate limit", "too many requests", "quota exceeded", "upstream unavailable", "provider timeout", "502 bad gateway", "503 service unavailable", "504 gateway timeout") {
		return ClassExpectedProvider
	}
	if containsAny(msg, "context canceled", "canceled by user", "invalid argument", "permission denied", "policy block", "unauthorized") {
		return ClassExpectedUser
	}

	return ClassUnexpectedInternal
}

func Fingerprint(ev FaultEvent) string {
	h := sha256.New()
	writeField := func(s string) {
		h.Write([]byte(s))
		h.Write([]byte{0})
	}
	writeField(string(ev.Source))
	writeField(strings.TrimSpace(ev.Component))
	writeField(strings.TrimSpace(ev.Operation))
	writeField(normalizeCode(ev.Code))
	if ev.Panic {
		writeField("panic=true")
	} else {
		writeField("panic=false")
	}
	writeField(normalizeMessage(faultMessage(ev)))
	return hex.EncodeToString(h.Sum(nil))
}

func faultMessage(ev FaultEvent) string {
	if ev.Err != nil {
		if msg := strings.TrimSpace(ev.Err.Error()); msg != "" {
			return msg
		}
	}
	if msg := strings.TrimSpace(ev.Message); msg != "" {
		return msg
	}
	if ev.Panic {
		return "panic"
	}
	return ""
}

func normalizeCode(code string) string {
	return strings.ToUpper(strings.TrimSpace(code))
}

func normalizeMessage(msg string) string {
	fields := strings.Fields(strings.TrimSpace(msg))
	for i, f := range fields {
		if strings.HasPrefix(f, "0x") || strings.HasPrefix(f, "0X") {
			if isHexToken(f[2:]) {
				fields[i] = "<addr>"
			}
		}
	}
	return strings.Join(fields, " ")
}

func isHexToken(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isHex := (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
		if !isHex {
			return false
		}
	}
	return true
}

func containsAny(s string, needles ...string) bool {
	for _, n := range needles {
		if strings.Contains(s, n) {
			return true
		}
	}
	return false
}

func shortFingerprint(fp string) string {
	if len(fp) <= 12 {
		return fp
	}
	return fp[:12]
}

func truncateUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 || len(s) <= maxBytes {
		return s
	}
	n := maxBytes
	for n > 0 && (s[n]&0xC0) == 0x80 {
		n--
	}
	return s[:n]
}

func boundMetadata(in map[string]string, maxKeys, maxBytes int) map[string]string {
	if len(in) == 0 || maxKeys <= 0 {
		return nil
	}
	keys := make([]string, 0, len(in))
	for k := range in {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	if len(keys) > maxKeys {
		keys = keys[:maxKeys]
	}
	out := make(map[string]string, len(keys))
	for _, k := range keys {
		bk := truncateUTF8(strings.TrimSpace(k), maxBytes)
		if bk == "" {
			continue
		}
		out[bk] = truncateUTF8(strings.TrimSpace(in[k]), maxBytes)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}
