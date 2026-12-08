use crate::json::JsonValue;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DEFAULT_ROUTER_URL: &str = "http://127.0.0.1:18101";
pub const DEFAULT_INKLING_MODEL: &str = "aegis/inkling2-mini";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterConfig {
    pub base_url: String,
    pub model: String,
    pub key_file: Option<PathBuf>,
    pub timeout_secs: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatResult {
    pub content: String,
    pub model: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttpUrl {
    pub host_port: String,
    pub base_path: String,
}

pub fn resolve_base_url(explicit: Option<&str>) -> String {
    if let Some(val) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return val.trim_end_matches('/').to_string();
    }
    if let Ok(val) = env::var("FAK_ROUTER_URL") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return trimmed.trim_end_matches('/').to_string();
        }
    }
    if let Some(home) = home_dir() {
        let path = home.join(".fak").join("router").join("base_url");
        if let Ok(raw) = fs::read_to_string(path) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return trimmed.trim_end_matches('/').to_string();
            }
        }
    }
    DEFAULT_ROUTER_URL.to_string()
}

pub fn probe_tcp(base_url: &str, timeout: Duration) -> bool {
    let Ok(parsed) = parse_http_url(base_url) else {
        return false;
    };
    let Ok(addrs) = parsed.host_port.to_socket_addrs() else {
        return false;
    };
    for addr in addrs {
        if TcpStream::connect_timeout(&addr, timeout).is_ok() {
            return true;
        }
    }
    false
}

pub fn auto_discover_router(
    explicit_url: Option<&str>,
    explicit_key_file: Option<&Path>,
    explicit_model: Option<&str>,
) -> Option<RouterConfig> {
    let timeout = Duration::from_millis(450);
    if let Some(url) = explicit_url.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(RouterConfig {
            base_url: url.trim_end_matches('/').to_string(),
            model: explicit_model.unwrap_or(DEFAULT_INKLING_MODEL).to_string(),
            key_file: explicit_key_file.map(Path::to_path_buf),
            timeout_secs: 60,
        });
    }
    if let Ok(val) = env::var("FAK_ROUTER_URL") {
        let trimmed = val.trim().trim_end_matches('/');
        if !trimmed.is_empty() && probe_tcp(trimmed, timeout) {
            return Some(RouterConfig {
                base_url: trimmed.to_string(),
                model: explicit_model.unwrap_or(DEFAULT_INKLING_MODEL).to_string(),
                key_file: explicit_key_file.map(Path::to_path_buf),
                timeout_secs: 60,
            });
        }
    }
    if let Some(home) = home_dir() {
        let base_path = home.join(".fak").join("router").join("base_url");
        if let Ok(raw) = fs::read_to_string(base_path) {
            let trimmed = raw.trim().trim_end_matches('/');
            if !trimmed.is_empty() && probe_tcp(trimmed, timeout) {
                return Some(RouterConfig {
                    base_url: trimmed.to_string(),
                    model: explicit_model.unwrap_or(DEFAULT_INKLING_MODEL).to_string(),
                    key_file: explicit_key_file.map(Path::to_path_buf),
                    timeout_secs: 60,
                });
            }
        }
        let aegis_key = home.join(".fak").join("aegis3-inkling.key");
        if aegis_key.is_file() && probe_tcp("http://aegis3-fak:8081", timeout) {
            return Some(RouterConfig {
                base_url: "http://aegis3-fak:8081".to_string(),
                model: explicit_model.unwrap_or("inkling2-mini").to_string(),
                key_file: Some(explicit_key_file.map(Path::to_path_buf).unwrap_or(aegis_key)),
                timeout_secs: 60,
            });
        }
    }
    if probe_tcp(DEFAULT_ROUTER_URL, timeout) {
        return Some(RouterConfig {
            base_url: DEFAULT_ROUTER_URL.to_string(),
            model: explicit_model.unwrap_or(DEFAULT_INKLING_MODEL).to_string(),
            key_file: explicit_key_file.map(Path::to_path_buf),
            timeout_secs: 60,
        });
    }
    for candidate in ["http://127.0.0.1:18120", "http://127.0.0.1:8080"] {
        if probe_tcp(candidate, timeout) {
            return Some(RouterConfig {
                base_url: candidate.to_string(),
                model: explicit_model.unwrap_or(DEFAULT_INKLING_MODEL).to_string(),
                key_file: explicit_key_file.map(Path::to_path_buf),
                timeout_secs: 60,
            });
        }
    }
    None
}

pub fn resolve_bearer_key(explicit_file: Option<&Path>) -> Option<String> {
    if let Ok(val) = env::var("FAK_ROUTER_KEY") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Ok(path) = env::var("FAK_ROUTER_KEY_FILE") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            if let Ok(raw) = fs::read_to_string(trimmed) {
                let k = raw.trim();
                if !k.is_empty() {
                    return Some(k.to_string());
                }
            }
        }
    }
    if let Some(path) = explicit_file {
        if let Ok(raw) = fs::read_to_string(path) {
            let k = raw.trim();
            if !k.is_empty() {
                return Some(k.to_string());
            }
        }
    }
    if let Some(home) = home_dir() {
        let path = home.join(".fak").join("router").join("gateway.key");
        if let Ok(raw) = fs::read_to_string(path) {
            let k = raw.trim();
            if !k.is_empty() {
                return Some(k.to_string());
            }
        }
    }
    None
}

fn home_dir() -> Option<PathBuf> {
    env::var_os("USERPROFILE")
        .or_else(|| env::var_os("HOME"))
        .map(PathBuf::from)
}

pub fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported (got {:?})", raw))?;
    let (authority, path) = match rest.split_once('/') {
        Some((a, p)) => (a, format!("/{}", p.trim_matches('/'))),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        return Err(format!("missing host in URL {:?}", raw));
    }
    let host_port = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{}:80", authority)
    };
    Ok(ParsedHttpUrl {
        host_port,
        base_path: path,
    })
}

pub fn chat_completion(
    cfg: &RouterConfig,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u64,
) -> Result<ChatResult, String> {
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: system_prompt.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: user_prompt.to_string(),
        },
    ];
    chat_completion_messages(cfg, &messages, max_tokens)
}

pub fn chat_completion_messages(
    cfg: &RouterConfig,
    messages: &[ChatMessage],
    max_tokens: u64,
) -> Result<ChatResult, String> {
    let parsed = parse_http_url(&cfg.base_url)?;
    let endpoint_path = if parsed.base_path.is_empty() {
        "/v1/chat/completions".to_string()
    } else if parsed.base_path.ends_with("/v1") {
        format!("{}/chat/completions", parsed.base_path)
    } else {
        format!("{}/v1/chat/completions", parsed.base_path)
    };

    let msg_json: Vec<JsonValue> = messages
        .iter()
        .map(|m| {
            JsonValue::obj(vec![
                ("role", JsonValue::Str(m.role.clone())),
                ("content", JsonValue::Str(m.content.clone())),
            ])
        })
        .collect();

    let payload = JsonValue::obj(vec![
        ("model", JsonValue::Str(cfg.model.clone())),
        ("stream", JsonValue::Bool(false)),
        ("max_tokens", JsonValue::UInt(max_tokens)),
        ("messages", JsonValue::Array(msg_json)),
    ])
    .to_compact_string();

    let key = resolve_bearer_key(cfg.key_file.as_deref());
    let mut req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        endpoint_path,
        parsed.host_port,
        payload.len()
    );
    if let Some(token) = key {
        req.push_str(&format!("Authorization: Bearer {}\r\n", token));
    }
    req.push_str("\r\n");
    req.push_str(&payload);

    let start = Instant::now();
    let mut stream = TcpStream::connect(&parsed.host_port)
        .map_err(|e| format!("connect {}: {}", parsed.host_port, e))?;
    let timeout = Duration::from_secs(cfg.timeout_secs.max(1));
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write request: {}", e))?;
    stream.flush().map_err(|e| format!("flush request: {}", e))?;

    let (status, chunked, content_len, body_bytes) = read_http_response(stream)?;
    let elapsed_ms = start.elapsed().as_millis() as u64;
    let body_raw = if chunked {
        decode_chunked(&body_bytes)?
    } else if let Some(len) = content_len {
        body_bytes[..body_bytes.len().min(len)].to_vec()
    } else {
        body_bytes
    };
    let body_text = String::from_utf8_lossy(&body_raw).to_string();
    if !(200..300).contains(&status) {
        let preview: String = body_text.chars().take(160).collect();
        return Err(format!("router HTTP {}: {}", status, preview));
    }

    let json = JsonValue::parse(&body_text).map_err(|e| format!("invalid router JSON: {}", e))?;
    let msg = json
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            msg.and_then(|m| m.get("reasoning_content"))
                .and_then(|s| s.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .ok_or_else(|| "router response missing choices[0].message.content".to_string())?;

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&cfg.model)
        .to_string();
    let prompt_tokens = json
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|n| n.as_u64())
        .unwrap_or(0);
    let completion_tokens = json
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|n| n.as_u64())
        .unwrap_or(0);

    Ok(ChatResult {
        content,
        model,
        prompt_tokens,
        completion_tokens,
        elapsed_ms,
    })
}

fn read_http_response(stream: TcpStream) -> Result<(u16, bool, Option<usize>, Vec<u8>), String> {
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read status: {}", e))?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("malformed HTTP status {:?}", status_line))?;

    let mut chunked = false;
    let mut content_len: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {}", e))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            } else if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().ok();
            }
        }
    }

    let mut body = Vec::new();
    reader
        .read_to_end(&mut body)
        .map_err(|e| format!("read body: {}", e))?;
    Ok((status, chunked, content_len, body))
}

fn decode_chunked(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < raw.len() {
        let line_end = raw[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "malformed chunked header".to_string())?;
        let size_str = std::str::from_utf8(&raw[pos..pos + line_end])
            .map_err(|_| "invalid utf8 in chunk size".to_string())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("invalid chunk size {:?}", size_str))?;
        pos += line_end + 2;
        if size == 0 {
            break;
        }
        if pos + size > raw.len() {
            return Err("truncated chunk body".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size;
        if raw[pos..].starts_with(b"\r\n") {
            pos += 2;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn parse_url_handles_port_and_v1_prefix() {
        let a = parse_http_url("http://127.0.0.1:18101").unwrap();
        assert_eq!(a.host_port, "127.0.0.1:18101");
        assert_eq!(a.base_path, "");

        let b = parse_http_url("http://localhost:8080/v1/").unwrap();
        assert_eq!(b.host_port, "localhost:8080");
        assert_eq!(b.base_path, "/v1");
    }

    #[test]
    fn decode_chunked_combines_chunks() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let decoded = decode_chunked(raw).unwrap();
        assert_eq!(decoded, b"hello world");
    }

    #[test]
    fn chat_completion_talks_to_loopback_openai_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let resp_body = r#"{"id":"cmpl-1","model":"aegis/inkling2-mini","choices":[{"index":0,"message":{"role":"assistant","content":"mapped 2 seams"}}],"usage":{"prompt_tokens":12,"completion_tokens":4}}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let cfg = RouterConfig {
            base_url: format!("http://{}", addr),
            model: "aegis/inkling2-mini".into(),
            key_file: None,
            timeout_secs: 5,
        };
        let res = chat_completion(&cfg, "You are scout.", "Map seams", 128).unwrap();
        assert_eq!(res.content, "mapped 2 seams");
        assert_eq!(res.prompt_tokens, 12);
        assert_eq!(res.completion_tokens, 4);
        handle.join().unwrap();
    }

    #[test]
    fn probe_tcp_connects_to_loopback_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{}", addr);
        assert!(probe_tcp(&url, Duration::from_millis(300)));
        drop(listener);
        assert!(!probe_tcp("http://127.0.0.1:1", Duration::from_millis(100)));
    }

    #[test]
    fn auto_discover_prefers_explicit_url() {
        let cfg = auto_discover_router(Some("http://127.0.0.1:19999/"), None, Some("custom-m"))
            .expect("explicit URL should return RouterConfig");
        assert_eq!(cfg.base_url, "http://127.0.0.1:19999");
        assert_eq!(cfg.model, "custom-m");
    }
}
