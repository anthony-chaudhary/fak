use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn obj(fields: Vec<(&str, JsonValue)>) -> Self {
        JsonValue::Object(
            fields
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::UInt(n) => Some(*n),
            JsonValue::Int(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(map) => Some(map.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()
            .and_then(|entries| entries.iter().find(|(k, _)| k == key).map(|(_, v)| v))
    }

    pub fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out, Some(0));
        out.push('\n');
        out
    }

    pub fn to_compact_string(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out, None);
        out
    }

    pub fn parse(input: &str) -> Result<Self, JsonError> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos < parser.bytes.len() {
            return Err(JsonError::new(
                parser.pos,
                "trailing characters after JSON value",
            ));
        }
        Ok(val)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub offset: usize,
    pub message: String,
}

impl JsonError {
    fn new(offset: usize, message: impl Into<String>) -> Self {
        Self {
            offset,
            message: message.into(),
        }
    }
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "json error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for JsonError {}

fn write_json(val: &JsonValue, out: &mut String, indent: Option<usize>) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(n) => out.push_str(&n.to_string()),
        JsonValue::UInt(n) => out.push_str(&n.to_string()),
        JsonValue::Str(s) => write_escaped_str(s, out),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(level) = indent {
                    out.push('\n');
                    push_indent(out, level + 1);
                    write_json(item, out, Some(level + 1));
                } else {
                    write_json(item, out, None);
                }
            }
            if let Some(level) = indent {
                out.push('\n');
                push_indent(out, level);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(level) = indent {
                    out.push('\n');
                    push_indent(out, level + 1);
                    write_escaped_str(k, out);
                    out.push_str(": ");
                    write_json(v, out, Some(level + 1));
                } else {
                    write_escaped_str(k, out);
                    out.push(':');
                    write_json(v, out, None);
                }
            }
            if let Some(level) = indent {
                out.push('\n');
                push_indent(out, level);
            }
            out.push('}');
        }
    }
}

fn push_indent(out: &mut String, level: usize) {
    for _ in 0..level {
        out.push_str("  ");
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn expect(&mut self, expected: u8) -> Result<(), JsonError> {
        match self.next() {
            Some(b) if b == expected => Ok(()),
            Some(b) => Err(JsonError::new(
                self.pos - 1,
                format!("expected '{}', found '{}'", expected as char, b as char),
            )),
            None => Err(JsonError::new(
                self.pos,
                format!("unexpected EOF, expected '{}'", expected as char),
            )),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(JsonError::new(
                self.pos,
                format!("unexpected byte '{}'", b as char),
            )),
            None => Err(JsonError::new(self.pos, "unexpected EOF")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(JsonError::new(self.pos, "invalid literal"))
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .next()
                        .ok_or_else(|| JsonError::new(self.pos, "unterminated escape"))?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let cp = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&cp) {
                                if self.bytes[self.pos..].starts_with(b"\\u") {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err(JsonError::new(
                                            self.pos,
                                            "invalid unicode surrogate",
                                        ));
                                    }
                                    let combined = 0x10000
                                        + (((cp as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    let ch = char::from_u32(combined).ok_or_else(|| {
                                        JsonError::new(self.pos, "invalid unicode codepoint")
                                    })?;
                                    out.push(ch);
                                } else {
                                    return Err(JsonError::new(
                                        self.pos,
                                        "unpaired high surrogate",
                                    ));
                                }
                            } else {
                                let ch = char::from_u32(cp as u32).ok_or_else(|| {
                                    JsonError::new(self.pos, "invalid unicode codepoint")
                                })?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(JsonError::new(
                                self.pos - 1,
                                format!("invalid escape '\\{}'", other as char),
                            ))
                        }
                    }
                }
                b if b < 0x20 => {
                    return Err(JsonError::new(self.pos - 1, "unescaped control character"))
                }
                _ => {
                    let start = self.pos - 1;
                    let rest = &self.bytes[start..];
                    let s = std::str::from_utf8(rest).unwrap_or_else(|e| {
                        let valid = e.valid_up_to().max(1);
                        std::str::from_utf8(&rest[..valid]).unwrap_or("")
                    });
                    if let Some(ch) = s.chars().next() {
                        out.push(ch);
                        self.pos = start + ch.len_utf8();
                    } else {
                        return Err(JsonError::new(start, "invalid UTF-8 in string"));
                    }
                }
            }
        }
        Err(JsonError::new(self.pos, "unterminated string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(JsonError::new(self.pos, "truncated \\u escape"));
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| JsonError::new(self.pos, "invalid \\u escape"))?;
        self.pos += 4;
        u16::from_str_radix(hex, 16)
            .map_err(|_| JsonError::new(self.pos - 4, "invalid hex in \\u escape"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(JsonError::new(start, "invalid number"));
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            if self.peek() == Some(b'.') {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| JsonError::new(start, "invalid number"))?;
            let f: f64 = raw
                .parse()
                .map_err(|_| JsonError::new(start, "invalid float"))?;
            return Ok(JsonValue::Int(f as i64));
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsonError::new(start, "invalid number"))?;
        if raw.starts_with('-') {
            let n: i64 = raw
                .parse()
                .map_err(|_| JsonError::new(start, "integer overflow"))?;
            Ok(JsonValue::Int(n))
        } else {
            let n: u64 = raw
                .parse()
                .map_err(|_| JsonError::new(start, "integer overflow"))?;
            Ok(JsonValue::UInt(n))
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, JsonError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(JsonError::new(
                        self.pos,
                        "expected ',' or ']' in array",
                    ))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, JsonError> {
        self.expect(b'{')?;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(JsonError::new(
                        self.pos,
                        "expected ',' or '}' in object",
                    ))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_nested_json() {
        let val = JsonValue::obj(vec![
            ("schema", JsonValue::Str("fak.ultracode.swarm.v1".into())),
            ("next_seq", JsonValue::UInt(3)),
            ("active", JsonValue::Bool(true)),
            ("items", JsonValue::Array(vec![JsonValue::Str("a\nb\"c".into())])),
        ]);
        let encoded = val.to_pretty_string();
        let decoded = JsonValue::parse(&encoded).expect("parse");
        assert_eq!(val, decoded);
    }
}
