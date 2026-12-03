package oci

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/netip"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultEgressIdleTimeout = 300 * time.Second
	defaultEgressHeadMax     = 64 << 10
	defaultTLSRecordMax      = 5 + 16384
)

// EgressProxyConfig configures a default-deny egress proxy with TLS SNI
// inspection and public-address-only resolution.
type EgressProxyConfig struct {
	// Allow lists permitted hostnames. Exact names ("pypi.org") match only that
	// host; wildcard prefixes ("*.pythonhosted.org") match subdomains only.
	// IP literals never match.
	Allow []string

	// Ports lists permitted destination ports. Defaults to [80, 443] when empty.
	Ports []int

	// IdleTimeout closes connections with no traffic in either direction.
	// Defaults to 300s when <= 0.
	IdleTimeout time.Duration

	// Log receives one JSON line per handled connection when non-nil.
	Log io.Writer

	// LookupIP resolves a hostname to IP addresses. Defaults to net.DefaultResolver.
	LookupIP func(ctx context.Context, host string) ([]net.IP, error)

	// Dial dials a resolved IP and port. Defaults to net.Dialer.DialContext.
	Dial func(ctx context.Context, network, addr string) (net.Conn, error)
}

// EgressLogRecord is emitted as one JSON line per connection handled by EgressProxy.
type EgressLogRecord struct {
	Timestamp    float64 `json:"t"`
	Method       string  `json:"method,omitempty"`
	Host         string  `json:"host,omitempty"`
	Port         int     `json:"port,omitempty"`
	Addr         string  `json:"addr,omitempty"`
	SNI          string  `json:"sni,omitempty"`
	Decision     string  `json:"decision"`
	Reason       string  `json:"reason,omitempty"`
	BytesOut     int64   `json:"bytes_out,omitempty"`
	BytesIn      int64   `json:"bytes_in,omitempty"`
	DurationSecs float64 `json:"secs"`
	ConnectError string  `json:"connect_error,omitempty"`
	Error        string  `json:"error,omitempty"`
}

// EgressProxy is a default-deny HTTP/CONNECT proxy that enforces host allowlisting,
// public-only DNS resolution, TLS ClientHello SNI re-checking, and plain-HTTP
// GET/HEAD Host pinning.
type EgressProxy struct {
	allow       []string
	ports       map[int]struct{}
	idleTimeout time.Duration
	log         io.Writer
	logMu       sync.Mutex
	lookupIP    func(ctx context.Context, host string) ([]net.IP, error)
	dial        func(ctx context.Context, network, addr string) (net.Conn, error)
}

// NewEgressProxy constructs an EgressProxy from cfg.
func NewEgressProxy(cfg EgressProxyConfig) *EgressProxy {
	allow := make([]string, 0, len(cfg.Allow))
	for _, h := range cfg.Allow {
		h = strings.ToLower(strings.TrimSpace(h))
		if h != "" {
			allow = append(allow, h)
		}
	}

	ports := make(map[int]struct{})
	if len(cfg.Ports) == 0 {
		ports[80] = struct{}{}
		ports[443] = struct{}{}
	} else {
		for _, p := range cfg.Ports {
			if p > 0 {
				ports[p] = struct{}{}
			}
		}
	}

	idle := cfg.IdleTimeout
	if idle <= 0 {
		idle = defaultEgressIdleTimeout
	}

	lookup := cfg.LookupIP
	if lookup == nil {
		lookup = func(ctx context.Context, host string) ([]net.IP, error) {
			addrs, err := net.DefaultResolver.LookupIPAddr(ctx, host)
			if err != nil {
				return nil, err
			}
			ips := make([]net.IP, 0, len(addrs))
			for _, a := range addrs {
				ips = append(ips, a.IP)
			}
			return ips, nil
		}
	}

	dial := cfg.Dial
	if dial == nil {
		d := &net.Dialer{Timeout: 15 * time.Second}
		dial = d.DialContext
	}

	return &EgressProxy{
		allow:       allow,
		ports:       ports,
		idleTimeout: idle,
		log:         cfg.Log,
		lookupIP:    lookup,
		dial:        dial,
	}
}

// HostAllowed reports whether host matches any entry in allow.
// IP literals never match, and wildcard patterns ("*.example.com") match
// subdomains only.
func HostAllowed(host string, allow []string) bool {
	host = strings.TrimSuffix(strings.ToLower(strings.TrimSpace(host)), ".")
	if host == "" {
		return false
	}
	stripped := strings.Trim(host, "[]")
	if _, err := netip.ParseAddr(stripped); err == nil {
		return false
	}
	for _, pat := range allow {
		pat = strings.ToLower(strings.TrimSpace(pat))
		if pat == "" {
			continue
		}
		if strings.HasPrefix(pat, "*.") {
			if strings.HasSuffix(host, pat[1:]) {
				return true
			}
		} else if host == pat {
			return true
		}
	}
	return false
}

// IsPublicIP reports whether ip is a globally routable unicast address
// (rejecting loopback, private, link-local, multicast, unspecified, and CGNAT).
func IsPublicIP(ip net.IP) bool {
	if ip == nil {
		return false
	}
	if v4 := ip.To4(); v4 != nil {
		ip = v4
		// Reject RFC 6598 CGNAT 100.64.0.0/10.
		if v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127 {
			return false
		}
	}
	if ip.IsUnspecified() || ip.IsLoopback() || ip.IsPrivate() ||
		ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() ||
		ip.IsInterfaceLocalMulticast() || ip.IsMulticast() {
		return false
	}
	return ip.IsGlobalUnicast()
}

// PublicAddrs resolves host via lookup and returns its IPs only if every
// resolved address is public.
func PublicAddrs(ctx context.Context, host string, lookup func(context.Context, string) ([]net.IP, error)) ([]net.IP, error) {
	ips, err := lookup(ctx, host)
	if err != nil {
		return nil, err
	}
	if len(ips) == 0 {
		return nil, fmt.Errorf("%s does not resolve", host)
	}
	for _, ip := range ips {
		if !IsPublicIP(ip) {
			return nil, fmt.Errorf("%s resolves to a non-public address %s", host, ip.String())
		}
	}
	return ips, nil
}

// ExtractTLSSNI extracts the lowercase SNI hostname from a TLS ClientHello
// record, returning "" if the bytes are not a valid ClientHello with SNI.
func ExtractTLSSNI(hello []byte) string {
	if len(hello) < 5 || hello[0] != 0x16 {
		return ""
	}
	recLen := int(binary.BigEndian.Uint16(hello[3:5]))
	if len(hello) < 5+recLen || recLen < 4 {
		return ""
	}
	h := hello[5 : 5+recLen]
	if h[0] != 0x01 {
		return ""
	}
	// Handshake header (4) + legacy_version (2) + random (32) = 38.
	p := 38
	if p >= len(h) {
		return ""
	}
	sessLen := int(h[p])
	p += 1 + sessLen
	if p+2 > len(h) {
		return ""
	}
	csLen := int(binary.BigEndian.Uint16(h[p : p+2]))
	p += 2 + csLen
	if p >= len(h) {
		return ""
	}
	compLen := int(h[p])
	p += 1 + compLen
	if p+2 > len(h) {
		return ""
	}
	extLen := int(binary.BigEndian.Uint16(h[p : p+2]))
	p += 2
	end := p + extLen
	if end > len(h) {
		return ""
	}
	for p+4 <= end {
		typ := binary.BigEndian.Uint16(h[p : p+2])
		ln := int(binary.BigEndian.Uint16(h[p+2 : p+4]))
		p += 4
		if p+ln > end {
			return ""
		}
		if typ == 0 { // server_name extension
			if ln < 5 {
				return ""
			}
			// list_len (2) + name_type (1) + name_len (2)
			if h[p+2] != 0 {
				return ""
			}
			nameLen := int(binary.BigEndian.Uint16(h[p+3 : p+5]))
			if 5+nameLen > ln {
				return ""
			}
			return strings.ToLower(string(h[p+5 : p+5+nameLen]))
		}
		p += ln
	}
	return ""
}

// Serve accepts connections on ln until ln returns an error or ctx is canceled.
func (p *EgressProxy) Serve(ctx context.Context, ln net.Listener) error {
	go func() {
		<-ctx.Done()
		_ = ln.Close()
	}()
	for {
		c, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return err
		}
		go p.HandleConn(ctx, c)
	}
}

// HandleConn processes a single client proxy connection and closes it.
func (p *EgressProxy) HandleConn(ctx context.Context, c net.Conn) {
	defer func() { _ = c.Close() }()
	t0 := time.Now()
	rec := EgressLogRecord{
		Timestamp: float64(t0.UnixMilli()) / 1000.0,
	}
	var up net.Conn
	defer func() {
		if up != nil {
			_ = up.Close()
		}
		if rec.Decision == "" {
			rec.Decision = "error"
		}
		rec.DurationSecs = float64(time.Since(t0).Milliseconds()) / 1000.0
		p.writeLog(rec)
	}()

	_ = c.SetDeadline(time.Now().Add(30 * time.Second))
	head, trailing, err := readHTTPHead(c, defaultEgressHeadMax)
	if err != nil {
		if errors.Is(err, errHeadTooLarge) {
			p.deny(c, &rec, "request head too large")
			return
		}
		rec.Error = err.Error()
		return
	}

	method, host, port, target, ok := parseProxyTarget(head)
	if !ok {
		p.deny(c, &rec, "not an HTTP proxy request")
		return
	}
	if method == "" {
		p.deny(c, &rec, "only CONNECT and plain http:// requests are proxied")
		return
	}
	rec.Method = method
	rec.Host = host
	rec.Port = port

	if _, allowedPort := p.ports[port]; !allowedPort {
		p.deny(c, &rec, fmt.Sprintf("port %d is not allowed", port))
		return
	}
	if !HostAllowed(host, p.allow) {
		p.deny(c, &rec, fmt.Sprintf("host %s is not on the allowlist", host))
		return
	}

	addrs, err := PublicAddrs(ctx, host, p.lookupIP)
	if err != nil {
		p.deny(c, &rec, err.Error())
		return
	}

	for _, ip := range addrs {
		dialAddr := net.JoinHostPort(ip.String(), strconv.Itoa(port))
		conn, dialErr := p.dial(ctx, "tcp", dialAddr)
		if dialErr == nil {
			up = conn
			rec.Addr = ip.String()
			break
		}
		rec.ConnectError = dialErr.Error()
	}
	if up == nil {
		rec.Decision = "unreachable"
		_, _ = io.WriteString(c, "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
		return
	}

	if method == "CONNECT" {
		if _, err := io.WriteString(c, "HTTP/1.1 200 Connection established\r\n\r\n"); err != nil {
			rec.Error = err.Error()
			return
		}
		hello, err := readTLSRecord(c, trailing)
		if err != nil || len(hello) < 5 || hello[0] != 0x16 {
			p.deny(c, &rec, "CONNECT is for TLS only")
			return
		}
		sni := ExtractTLSSNI(hello)
		rec.SNI = sni
		if sni == "" || !HostAllowed(sni, p.allow) {
			p.deny(c, &rec, fmt.Sprintf("TLS server name %q is not on the allowlist", sni))
			return
		}
		if _, err := up.Write(hello); err != nil {
			rec.Error = err.Error()
			return
		}
		_ = c.SetDeadline(time.Time{})
		_ = up.SetDeadline(time.Time{})
		outBytes, inBytes := spliceConns(c, up, p.idleTimeout)
		rec.Decision = "allow"
		rec.BytesOut = outBytes + int64(len(hello))
		rec.BytesIn = inBytes
		return
	}

	reqBytes, denyReason := buildPlainHTTPRequest(head, method, target, host, port)
	if denyReason != "" {
		p.deny(c, &rec, denyReason)
		return
	}
	if _, err := up.Write(reqBytes); err != nil {
		rec.Error = err.Error()
		return
	}
	_ = c.SetDeadline(time.Time{})
	_ = up.SetDeadline(time.Now().Add(p.idleTimeout))
	inBytes, _ := io.Copy(c, up)
	rec.Decision = "allow"
	rec.BytesOut = int64(len(reqBytes))
	rec.BytesIn = inBytes
}

func (p *EgressProxy) deny(c net.Conn, rec *EgressLogRecord, msg string) {
	rec.Decision = "deny"
	rec.Reason = msg
	body := fmt.Sprintf("egress refused: %s. This sandbox can reach only these hosts: %s\n",
		msg, strings.Join(p.allow, ", "))
	resp := fmt.Sprintf(
		"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\nContent-Length: %d\r\n\r\n%s",
		len(body), body,
	)
	_, _ = io.WriteString(c, resp)
}

func (p *EgressProxy) writeLog(rec EgressLogRecord) {
	if p.log == nil {
		return
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return
	}
	p.logMu.Lock()
	defer p.logMu.Unlock()
	_, _ = p.log.Write(append(b, '\n'))
}

var errHeadTooLarge = errors.New("request head too large")

func readHTTPHead(c net.Conn, maxBytes int) (head []byte, trailing []byte, err error) {
	buf := make([]byte, 0, 4096)
	tmp := make([]byte, 4096)
	sep := []byte("\r\n\r\n")
	for {
		if idx := indexBytes(buf, sep); idx >= 0 {
			return buf[:idx], buf[idx+4:], nil
		}
		if len(buf) >= maxBytes {
			return nil, nil, errHeadTooLarge
		}
		n, rerr := c.Read(tmp)
		if n > 0 {
			buf = append(buf, tmp[:n]...)
			if len(buf) > maxBytes {
				return nil, nil, errHeadTooLarge
			}
		}
		if rerr != nil {
			if idx := indexBytes(buf, sep); idx >= 0 {
				return buf[:idx], buf[idx+4:], nil
			}
			return nil, nil, rerr
		}
	}
}

func indexBytes(haystack, needle []byte) int {
	return strings.Index(string(haystack), string(needle))
}

func parseProxyTarget(head []byte) (method, host string, port int, target string, validHTTP bool) {
	headStr := string(head)
	firstLine, _, _ := strings.Cut(headStr, "\r\n")
	parts := strings.Fields(firstLine)
	if len(parts) != 3 {
		return "", "", 0, "", false
	}
	method = strings.ToUpper(parts[0])
	target = parts[1]

	if method == "CONNECT" {
		h, pStr, err := net.SplitHostPort(target)
		if err != nil {
			return method, target, 0, target, true
		}
		p, err := strconv.Atoi(pStr)
		if err != nil || p <= 0 {
			p = 0
		}
		return method, strings.Trim(h, "[]"), p, target, true
	}

	if strings.HasPrefix(strings.ToLower(target), "http://") {
		rest := target[7:]
		authority, _, _ := strings.Cut(rest, "/")
		if at := strings.LastIndex(authority, "@"); at >= 0 {
			authority = authority[at+1:]
		}
		if h, pStr, err := net.SplitHostPort(authority); err == nil {
			p, perr := strconv.Atoi(pStr)
			if perr != nil || p <= 0 {
				p = 0
			}
			return method, strings.Trim(h, "[]"), p, target, true
		}
		return method, strings.Trim(authority, "[]"), 80, target, true
	}

	return "", "", 0, target, true
}

func buildPlainHTTPRequest(head []byte, method, target, host string, port int) ([]byte, string) {
	if method != "GET" && method != "HEAD" {
		return nil, "plain HTTP allows GET and HEAD only"
	}
	rest := target[7:]
	path := "/"
	if _, after, ok := strings.Cut(rest, "/"); ok {
		path = "/" + after
	}
	pinnedHost := host
	if port != 80 {
		pinnedHost = net.JoinHostPort(host, strconv.Itoa(port))
	}

	lines := strings.Split(string(head), "\r\n")
	out := make([]string, 0, len(lines)+2)
	out = append(out, fmt.Sprintf("%s %s HTTP/1.1", method, path))
	out = append(out, "Host: "+pinnedHost)

	lowerHost := strings.ToLower(host)
	lowerHostPort := fmt.Sprintf("%s:%d", lowerHost, port)

	for _, ln := range lines[1:] {
		k, v, ok := strings.Cut(ln, ":")
		if !ok {
			continue
		}
		kl := strings.ToLower(strings.TrimSpace(k))
		vl := strings.TrimSpace(v)
		if kl == "host" {
			hl := strings.TrimSuffix(strings.ToLower(vl), ".")
			if hl != lowerHost && hl != lowerHostPort {
				return nil, fmt.Sprintf("Host header %s does not match the requested host %s", vl, host)
			}
			continue
		}
		switch kl {
		case "connection", "keep-alive", "proxy-connection", "proxy-authorization",
			"te", "upgrade", "transfer-encoding", "content-length":
			continue
		}
		out = append(out, ln)
	}
	out = append(out, "Connection: close")
	return []byte(strings.Join(out, "\r\n") + "\r\n\r\n"), ""
}

func readTLSRecord(c net.Conn, initial []byte) ([]byte, error) {
	buf := append([]byte(nil), initial...)
	for len(buf) < 5 {
		tmp := make([]byte, 5-len(buf))
		n, err := c.Read(tmp)
		if n > 0 {
			buf = append(buf, tmp[:n]...)
		}
		if err != nil {
			return buf, err
		}
	}
	recLen := int(binary.BigEndian.Uint16(buf[3:5]))
	need := 5 + recLen
	if need > defaultTLSRecordMax {
		need = defaultTLSRecordMax
	}
	for len(buf) < need {
		tmp := make([]byte, need-len(buf))
		n, err := c.Read(tmp)
		if n > 0 {
			buf = append(buf, tmp[:n]...)
		}
		if err != nil {
			break
		}
	}
	return buf, nil
}

func spliceConns(a, b net.Conn, idle time.Duration) (aToB, bToA int64) {
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		bToA = pumpIdle(b, a, idle)
		closeWrite(a)
	}()
	aToB = pumpIdle(a, b, idle)
	closeWrite(b)
	wg.Wait()
	return aToB, bToA
}

func pumpIdle(src, dst net.Conn, idle time.Duration) int64 {
	buf := make([]byte, 64*1024)
	var total int64
	for {
		if idle > 0 {
			_ = src.SetReadDeadline(time.Now().Add(idle))
		}
		n, err := src.Read(buf)
		if n > 0 {
			if idle > 0 {
				_ = dst.SetWriteDeadline(time.Now().Add(idle))
			}
			nw, werr := dst.Write(buf[:n])
			total += int64(nw)
			if werr != nil {
				return total
			}
		}
		if err != nil {
			return total
		}
	}
}

func closeWrite(c net.Conn) {
	type halfCloser interface {
		CloseWrite() error
	}
	if hc, ok := c.(halfCloser); ok {
		_ = hc.CloseWrite()
		return
	}
	_ = c.Close()
}
