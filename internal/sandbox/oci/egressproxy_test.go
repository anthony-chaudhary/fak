package oci

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"net"
	"strings"
	"testing"
	"time"
)

func buildTestClientHello(sni string) []byte {
	var exts []byte
	if sni != "" {
		nameBytes := []byte(sni)
		// server_name list: list_len(2) + type(1)=0 + name_len(2) + name
		listLen := 1 + 2 + len(nameBytes)
		extPayload := make([]byte, 2+listLen)
		binary.BigEndian.PutUint16(extPayload[0:2], uint16(listLen))
		extPayload[2] = 0
		binary.BigEndian.PutUint16(extPayload[3:5], uint16(len(nameBytes)))
		copy(extPayload[5:], nameBytes)

		exts = make([]byte, 4+len(extPayload))
		binary.BigEndian.PutUint16(exts[0:2], 0) // server_name extension type
		binary.BigEndian.PutUint16(exts[2:4], uint16(len(extPayload)))
		copy(exts[4:], extPayload)
	}

	var body []byte
	body = append(body, 0x03, 0x03) // TLS 1.2 legacy version
	body = append(body, make([]byte, 32)...)
	body = append(body, 0x00)       // session_id len
	body = append(body, 0x00, 0x02) // cipher_suites len
	body = append(body, 0x13, 0x01) // TLS_AES_128_GCM_SHA256
	body = append(body, 0x01, 0x00) // compression methods

	extLenBuf := make([]byte, 2)
	binary.BigEndian.PutUint16(extLenBuf, uint16(len(exts)))
	body = append(body, extLenBuf...)
	body = append(body, exts...)

	hs := make([]byte, 4+len(body))
	hs[0] = 0x01 // ClientHello
	hs[1] = byte(len(body) >> 16)
	hs[2] = byte(len(body) >> 8)
	hs[3] = byte(len(body))
	copy(hs[4:], body)

	rec := make([]byte, 5+len(hs))
	rec[0] = 0x16 // Handshake
	rec[1] = 0x03
	rec[2] = 0x01
	binary.BigEndian.PutUint16(rec[3:5], uint16(len(hs)))
	copy(rec[5:], hs)
	return rec
}

func TestEgressProxyHostAllowed(t *testing.T) {
	allow := []string{"pypi.org", "*.pythonhosted.org", "127.0.0.1", "::1"}
	cases := []struct {
		host string
		want bool
	}{
		{"pypi.org", true},
		{"PYPI.ORG.", true},
		{"files.pythonhosted.org", true},
		{"a.b.pythonhosted.org", true},
		{"pythonhosted.org", false},
		{"evil.com", false},
		{"127.0.0.1", false},
		{"[::1]", false},
		{"::1", false},
		{"93.184.216.34", false},
		{"", false},
	}
	for _, tc := range cases {
		if got := HostAllowed(tc.host, allow); got != tc.want {
			t.Errorf("HostAllowed(%q) = %v, want %v", tc.host, got, tc.want)
		}
	}
}

func TestEgressProxyPublicAddrs(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		name    string
		ips     []net.IP
		wantErr bool
	}{
		{"public_v4", []net.IP{net.ParseIP("93.184.216.34")}, false},
		{"loopback_v4", []net.IP{net.ParseIP("127.0.0.1")}, true},
		{"loopback_v6", []net.IP{net.ParseIP("::1")}, true},
		{"private_rfc1918", []net.IP{net.ParseIP("10.0.0.5")}, true},
		{"link_local_metadata", []net.IP{net.ParseIP("169.254.169.254")}, true},
		{"cgnat", []net.IP{net.ParseIP("100.64.0.1")}, true},
		{"mixed_public_and_private", []net.IP{net.ParseIP("93.184.216.34"), net.ParseIP("192.168.1.1")}, true},
		{"empty", nil, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := PublicAddrs(ctx, "example.org", func(context.Context, string) ([]net.IP, error) {
				return tc.ips, nil
			})
			if (err != nil) != tc.wantErr {
				t.Fatalf("PublicAddrs() err = %v, wantErr=%v", err, tc.wantErr)
			}
		})
	}
}

func TestEgressProxyExtractTLSSNI(t *testing.T) {
	hello := buildTestClientHello("Files.PythonHosted.org")
	if got := ExtractTLSSNI(hello); got != "files.pythonhosted.org" {
		t.Fatalf("ExtractTLSSNI() = %q, want files.pythonhosted.org", got)
	}
	if got := ExtractTLSSNI(buildTestClientHello("")); got != "" {
		t.Fatalf("ExtractTLSSNI(no-sni) = %q, want empty", got)
	}
	if got := ExtractTLSSNI([]byte("GET / HTTP/1.1\r\n\r\n")); got != "" {
		t.Fatalf("ExtractTLSSNI(http) = %q, want empty", got)
	}
	if got := ExtractTLSSNI(hello[:10]); got != "" {
		t.Fatalf("ExtractTLSSNI(truncated) = %q, want empty", got)
	}
}

func TestEgressProxyConnectSNI(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	var logBuf bytes.Buffer
	var upstreamReceived []byte

	proxy := NewEgressProxy(EgressProxyConfig{
		Allow: []string{"pypi.org", "*.pythonhosted.org"},
		Log:   &logBuf,
		LookupIP: func(context.Context, string) ([]net.IP, error) {
			return []net.IP{net.ParseIP("93.184.216.34")}, nil
		},
		Dial: func(context.Context, string, string) (net.Conn, error) {
			cSide, sSide := net.Pipe()
			go func() {
				defer sSide.Close()
				buf := make([]byte, 4096)
				n, _ := sSide.Read(buf)
				upstreamReceived = append([]byte(nil), buf[:n]...)
				_, _ = sSide.Write([]byte("SERVER_OK"))
			}()
			return cSide, nil
		},
	})

	t.Run("allow_matching_sni", func(t *testing.T) {
		logBuf.Reset()
		upstreamReceived = nil
		clientConn, serverConn := net.Pipe()
		done := make(chan struct{})
		go func() {
			defer close(done)
			proxy.HandleConn(ctx, serverConn)
		}()

		_, _ = io.WriteString(clientConn, "CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n")
		respBuf := make([]byte, 64)
		n, err := clientConn.Read(respBuf)
		if err != nil {
			t.Fatalf("read CONNECT response: %v", err)
		}
		if !strings.Contains(string(respBuf[:n]), "200 Connection established") {
			t.Fatalf("unexpected CONNECT response: %q", string(respBuf[:n]))
		}
		hello := buildTestClientHello("pypi.org")
		_, _ = clientConn.Write(hello)

		out, _ := io.ReadAll(clientConn)
		_ = clientConn.Close()
		<-done

		if string(out) != "SERVER_OK" {
			t.Fatalf("relayed payload = %q, want SERVER_OK", string(out))
		}
		if !bytes.Equal(upstreamReceived, hello) {
			t.Fatalf("upstream did not receive ClientHello")
		}
		var rec EgressLogRecord
		if err := json.Unmarshal(bytes.TrimSpace(logBuf.Bytes()), &rec); err != nil {
			t.Fatalf("unmarshal log: %v (%q)", err, logBuf.String())
		}
		if rec.Decision != "allow" || rec.SNI != "pypi.org" || rec.Host != "pypi.org" {
			t.Fatalf("unexpected log record: %+v", rec)
		}
	})

	t.Run("deny_mismatched_sni_fronting", func(t *testing.T) {
		logBuf.Reset()
		upstreamReceived = nil
		clientConn, serverConn := net.Pipe()
		done := make(chan struct{})
		go func() {
			defer close(done)
			proxy.HandleConn(ctx, serverConn)
		}()

		_, _ = io.WriteString(clientConn, "CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n")
		respBuf := make([]byte, 64)
		_, _ = clientConn.Read(respBuf)
		_, _ = clientConn.Write(buildTestClientHello("evil.example.com"))
		resp, _ := io.ReadAll(clientConn)
		_ = clientConn.Close()
		<-done

		if !strings.Contains(string(resp), "403 Forbidden") {
			t.Fatalf("expected 403 Forbidden on SNI mismatch, got %q", string(resp))
		}
		if len(upstreamReceived) != 0 {
			t.Fatalf("upstream should not receive ClientHello on SNI deny")
		}
	})

	t.Run("deny_disallowed_host_and_port", func(t *testing.T) {
		for _, req := range []string{
			"CONNECT evil.com:443 HTTP/1.1\r\nHost: evil.com:443\r\n\r\n",
			"CONNECT pypi.org:22 HTTP/1.1\r\nHost: pypi.org:22\r\n\r\n",
			"CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1:443\r\n\r\n",
		} {
			clientConn, serverConn := net.Pipe()
			done := make(chan struct{})
			go func() {
				defer close(done)
				proxy.HandleConn(ctx, serverConn)
			}()
			_, _ = io.WriteString(clientConn, req)
			resp, _ := io.ReadAll(clientConn)
			_ = clientConn.Close()
			<-done
			if !strings.Contains(string(resp), "403 Forbidden") {
				t.Fatalf("expected 403 Forbidden for %q, got %q", req, string(resp))
			}
		}
	})
}

func TestEgressProxyPlainHTTP(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	var logBuf bytes.Buffer
	var sentReq string

	proxy := NewEgressProxy(EgressProxyConfig{
		Allow: []string{"deb.debian.org"},
		Log:   &logBuf,
		LookupIP: func(context.Context, string) ([]net.IP, error) {
			return []net.IP{net.ParseIP("151.101.0.204")}, nil
		},
		Dial: func(context.Context, string, string) (net.Conn, error) {
			cSide, sSide := net.Pipe()
			go func() {
				defer sSide.Close()
				buf := make([]byte, 4096)
				n, _ := sSide.Read(buf)
				sentReq = string(buf[:n])
				_, _ = io.WriteString(sSide, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
			}()
			return cSide, nil
		},
	})

	t.Run("allow_get_with_pinned_host_and_connection_close", func(t *testing.T) {
		logBuf.Reset()
		sentReq = ""
		clientConn, serverConn := net.Pipe()
		done := make(chan struct{})
		go func() {
			defer close(done)
			proxy.HandleConn(ctx, serverConn)
		}()

		_, _ = io.WriteString(clientConn,
			"GET http://deb.debian.org/debian/InRelease HTTP/1.1\r\n"+
				"Host: deb.debian.org\r\n"+
				"Proxy-Connection: keep-alive\r\n"+
				"Connection: keep-alive\r\n"+
				"User-Agent: apt/2.6\r\n\r\n")
		resp, _ := io.ReadAll(clientConn)
		_ = clientConn.Close()
		<-done

		if !strings.Contains(string(resp), "200 OK") {
			t.Fatalf("unexpected response: %q", string(resp))
		}
		if !strings.HasPrefix(sentReq, "GET /debian/InRelease HTTP/1.1\r\nHost: deb.debian.org\r\n") {
			t.Fatalf("unexpected rewritten request: %q", sentReq)
		}
		if !strings.Contains(sentReq, "Connection: close\r\n") || strings.Contains(sentReq, "Proxy-Connection") {
			t.Fatalf("expected Connection: close and stripped hop-by-hop headers, got: %q", sentReq)
		}
	})

	t.Run("deny_post_and_mismatched_host", func(t *testing.T) {
		for _, req := range []string{
			"POST http://deb.debian.org/upload HTTP/1.1\r\nHost: deb.debian.org\r\n\r\n",
			"GET http://deb.debian.org/ HTTP/1.1\r\nHost: evil.com\r\n\r\n",
		} {
			clientConn, serverConn := net.Pipe()
			done := make(chan struct{})
			go func() {
				defer close(done)
				proxy.HandleConn(ctx, serverConn)
			}()
			_, _ = io.WriteString(clientConn, req)
			resp, _ := io.ReadAll(clientConn)
			_ = clientConn.Close()
			<-done
			if !strings.Contains(string(resp), "403 Forbidden") {
				t.Fatalf("expected 403 Forbidden for %q, got %q", req, string(resp))
			}
		}
	})
}
