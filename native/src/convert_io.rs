//! Converter file formats outside safetensors: NumPy `.npy` calibration rows, and JSON
//! parsed with its key order and re-emitted exactly as Python's `json.dumps(indent=2)`.
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

/// `.npy` header: element type and C-order shape.
#[derive(Debug, PartialEq, Eq)]
pub struct NpyHeader {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
}

fn header_field<'a>(header: &'a str, name: &str) -> Result<&'a str> {
    let key = format!("'{name}':");
    let start = header.find(&key).context("missing .npy header field")? + key.len();
    Ok(header[start..].trim_start())
}

/// Parse a NumPy format 1.0–3.0 header (`np.save` without pickles).
pub fn parse_npy_header(bytes: &[u8]) -> Result<NpyHeader> {
    ensure!(
        bytes.len() >= 10 && bytes.starts_with(b"\x93NUMPY"),
        "not a .npy file"
    );
    let (length, start) = match bytes[6] {
        1 => (
            usize::from(u16::from_le_bytes([bytes[8], bytes[9]])),
            10usize,
        ),
        2 | 3 => {
            ensure!(bytes.len() >= 12, "truncated .npy header");
            let length = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            (usize::try_from(length)?, 12)
        }
        version => bail!("unsupported .npy version {version}"),
    };
    let end = start.checked_add(length).context(".npy header overflow")?;
    ensure!(bytes.len() >= end, "truncated .npy header");
    let header = std::str::from_utf8(&bytes[start..end]).context("non UTF-8 .npy header")?;
    let descr = header_field(header, "descr")?;
    let descr = descr
        .strip_prefix('\'')
        .and_then(|rest| rest.split_once('\''))
        .context("invalid .npy descr")?
        .0
        .to_owned();
    ensure!(
        header_field(header, "fortran_order")?.starts_with("False"),
        "Fortran-ordered .npy arrays are not supported"
    );
    let shape = header_field(header, "shape")?
        .strip_prefix('(')
        .and_then(|rest| rest.split_once(')'))
        .context("invalid .npy shape")?
        .0;
    let shape = shape
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<usize>().context("invalid .npy dimension"))
        .collect::<Result<Vec<_>>>()?;
    Ok(NpyHeader {
        descr,
        shape,
        data_offset: end as u64,
    })
}

pub fn read_npy_header(path: &Path) -> Result<NpyHeader> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    // Headers are padded to 64 bytes; 64 KiB bounds any `np.save` output.
    file.by_ref().take(65_536).read_to_end(&mut bytes)?;
    parse_npy_header(&bytes)
}

/// A C-order FP16 or FP32 `.npy` matrix as FP32 values and its shape.
pub fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(path)?;
    let header = parse_npy_header(&bytes)?;
    let width = match header.descr.as_str() {
        "<f2" => 2,
        "<f4" => 4,
        other => bail!("unsupported .npy dtype {other}"),
    };
    let count = header
        .shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .context(".npy size overflow")?;
    let data = &bytes[usize::try_from(header.data_offset)?..];
    ensure!(
        count.checked_mul(width) == Some(data.len()),
        ".npy payload does not match its shape"
    );
    let values = if width == 2 {
        data.as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect()
    } else {
        data.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    Ok((header.shape, values))
}

/// JSON with object key order kept and numbers kept as Python sees them.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// An integer literal, normalised as Python's `str(int(...))`.
    Int(String),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self
            .text
            .get(self.at)
            .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.at += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> Result<()> {
        self.space();
        ensure!(
            self.text.get(self.at) == Some(&byte),
            "invalid JSON at byte {}",
            self.at
        );
        self.at += 1;
        Ok(())
    }

    fn value(&mut self, depth: usize) -> Result<Json> {
        ensure!(depth < 128, "JSON nesting too deep");
        self.space();
        let rest = &self.text[self.at..];
        match rest.first().context("unexpected end of JSON")? {
            b'{' => {
                self.at += 1;
                let mut members: Vec<(String, Json)> = Vec::new();
                self.space();
                if self.text.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Object(members));
                }
                loop {
                    self.space();
                    let key = self.string()?;
                    self.eat(b':')?;
                    let value = self.value(depth + 1)?;
                    ensure!(
                        !members.iter().any(|(k, _)| *k == key),
                        "duplicate JSON key {key:?}"
                    );
                    members.push((key, value));
                    self.space();
                    match self.text.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Object(members));
                        }
                        _ => bail!("invalid JSON object at byte {}", self.at),
                    }
                }
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.text.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.space();
                    match self.text.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => bail!("invalid JSON array at byte {}", self.at),
                    }
                }
            }
            b'"' => Ok(Json::Str(self.string()?)),
            _ if rest.starts_with(b"true") => {
                self.at += 4;
                Ok(Json::Bool(true))
            }
            _ if rest.starts_with(b"false") => {
                self.at += 5;
                Ok(Json::Bool(false))
            }
            _ if rest.starts_with(b"null") => {
                self.at += 4;
                Ok(Json::Null)
            }
            _ => self.number(),
        }
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.at;
        if self.text.get(self.at) == Some(&b'-') {
            self.at += 1;
        }
        let digits = |p: &mut Self| {
            let begin = p.at;
            while p.text.get(p.at).is_some_and(u8::is_ascii_digit) {
                p.at += 1;
            }
            p.at - begin
        };
        let whole = digits(self);
        ensure!(
            whole > 0 && !(whole > 1 && self.text[self.at - whole] == b'0'),
            "invalid JSON number at byte {start}"
        );
        let mut float = false;
        if self.text.get(self.at) == Some(&b'.') {
            self.at += 1;
            float = true;
            ensure!(digits(self) > 0, "invalid JSON fraction at byte {start}");
        }
        if matches!(self.text.get(self.at), Some(b'e' | b'E')) {
            self.at += 1;
            float = true;
            if matches!(self.text.get(self.at), Some(b'+' | b'-')) {
                self.at += 1;
            }
            ensure!(digits(self) > 0, "invalid JSON exponent at byte {start}");
        }
        let literal = std::str::from_utf8(&self.text[start..self.at])?;
        if float {
            let value: f64 = literal.parse()?;
            ensure!(value.is_finite(), "JSON number overflows a float");
            Ok(Json::Float(value))
        } else {
            let normal = if literal == "-0" { "0" } else { literal };
            Ok(Json::Int(normal.to_owned()))
        }
    }

    fn string(&mut self) -> Result<String> {
        ensure!(
            self.text.get(self.at) == Some(&b'"'),
            "expected a JSON string at byte {}",
            self.at
        );
        self.at += 1;
        let mut out = String::new();
        loop {
            let byte = *self.text.get(self.at).context("unterminated JSON string")?;
            match byte {
                b'"' => {
                    self.at += 1;
                    return Ok(out);
                }
                b'\\' => {
                    let escape = *self.text.get(self.at + 1).context("bad JSON escape")?;
                    self.at += 2;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.hex()?;
                            let code = if (0xD800..0xDC00).contains(&first) {
                                ensure!(
                                    self.text.get(self.at..self.at + 2) == Some(b"\\u"),
                                    "lone JSON surrogate"
                                );
                                self.at += 2;
                                let second = self.hex()?;
                                ensure!((0xDC00..0xE000).contains(&second), "lone JSON surrogate");
                                0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
                            } else {
                                first
                            };
                            out.push(char::from_u32(code).context("lone JSON surrogate")?);
                        }
                        _ => bail!("bad JSON escape"),
                    }
                }
                0..0x20 => bail!("control character in JSON string"),
                _ => {
                    let width = match byte {
                        0..0x80 => 1,
                        0xC0..0xE0 => 2,
                        0xE0..0xF0 => 3,
                        _ => 4,
                    };
                    let end = (self.at + width).min(self.text.len());
                    out.push_str(std::str::from_utf8(&self.text[self.at..end])?);
                    self.at = end;
                }
            }
        }
    }

    fn hex(&mut self) -> Result<u32> {
        let digits = self
            .text
            .get(self.at..self.at + 4)
            .context("bad \\u escape")?;
        self.at += 4;
        Ok(u32::from_str_radix(std::str::from_utf8(digits)?, 16)?)
    }
}

/// `json.loads` for the subset Python and JSON share (no NaN/Infinity literals).
pub fn parse_json(text: &str) -> Result<Json> {
    let mut parser = Parser {
        text: text.as_bytes(),
        at: 0,
    };
    let value = parser.value(0)?;
    parser.space();
    ensure!(parser.at == text.len(), "trailing data after JSON value");
    Ok(value)
}

/// `repr(float)` (shortest round-trip digits; exponent form outside 1e-4 <= |x| < 1e16).
pub fn python_float(value: f64) -> Result<String> {
    ensure!(value.is_finite(), "non-finite float in JSON output");
    if value == 0.0 {
        return Ok(if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned());
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').context("float format")?;
    let exponent: i32 = exponent.parse()?;
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let point = exponent + 1;
    let mut out = String::from(if negative { "-" } else { "" });
    if -4 < point && point <= 16 {
        let count = digits.len() as i32;
        if point <= 0 {
            out += "0.";
            out += &"0".repeat((-point) as usize);
            out += &digits;
        } else if point >= count {
            out += &digits;
            out += &"0".repeat((point - count) as usize);
            out += ".0";
        } else {
            out += &digits[..point as usize];
            out.push('.');
            out += &digits[point as usize..];
        }
    } else {
        out += &digits[..1];
        if digits.len() > 1 {
            out.push('.');
            out += &digits[1..];
        }
        let shown = point - 1;
        out += &format!("e{}{:02}", if shown < 0 { '-' } else { '+' }, shown.abs());
    }
    Ok(out)
}

fn python_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

fn write(value: &Json, depth: usize, out: &mut String) -> Result<()> {
    let indent = |out: &mut String, level: usize| {
        out.push('\n');
        out.push_str(&"  ".repeat(level));
    };
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(literal) => out.push_str(literal),
        Json::Float(x) => out.push_str(&python_float(*x)?),
        Json::Str(text) => python_string(text, out),
        Json::Array(items) if items.is_empty() => out.push_str("[]"),
        Json::Object(members) if members.is_empty() => out.push_str("{}"),
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                indent(out, depth + 1);
                write(item, depth + 1, out)?;
            }
            indent(out, depth);
            out.push(']');
        }
        Json::Object(members) => {
            out.push('{');
            for (index, (key, item)) in members.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                indent(out, depth + 1);
                python_string(key, out);
                out.push_str(": ");
                write(item, depth + 1, out)?;
            }
            indent(out, depth);
            out.push('}');
        }
    }
    Ok(())
}

/// `json.dumps(value, indent=2)` (ASCII-escaped, key order as given).
pub fn python_dumps(value: &Json) -> Result<String> {
    let mut out = String::new();
    write(value, 0, &mut out)?;
    Ok(out)
}

/// A `serde_json` value in its (sorted) key order.
pub fn from_value(value: &serde_json::Value) -> Json {
    match value {
        serde_json::Value::Null => Json::Null,
        serde_json::Value::Bool(b) => Json::Bool(*b),
        serde_json::Value::Number(n) if n.is_f64() => Json::Float(n.as_f64().unwrap_or(f64::NAN)),
        serde_json::Value::Number(n) => Json::Int(n.to_string()),
        serde_json::Value::String(s) => Json::Str(s.clone()),
        serde_json::Value::Array(items) => Json::Array(items.iter().map(from_value).collect()),
        serde_json::Value::Object(map) => Json::Object(
            map.iter()
                .map(|(key, item)| (key.clone(), from_value(item)))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_repr() {
        // Values printed by CPython 3.12 `repr`.
        for (value, text) in [
            (1e-5, "1e-05"),
            (1.5e-5, "1.5e-05"),
            (1e-4, "0.0001"),
            (0.1, "0.1"),
            (4.0, "4.0"),
            (123.456, "123.456"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.25e17, "1.25e+17"),
            (-2.5e-7, "-2.5e-07"),
            (1e100, "1e+100"),
            (-0.0, "-0.0"),
            (1_000_000.0, "1000000.0"),
            (0.3333333333333333, "0.3333333333333333"),
        ] {
            assert_eq!(python_float(value).unwrap(), text, "{value}");
        }
    }

    #[test]
    fn python_dumps_keeps_order_and_escapes() {
        let text = r#"{"z": 1, "a": [1.0, 1e-06, {}, []], "é\u0001": "x\"\\€😀", "n": null, "t": true, "m": -0}"#;
        let value = parse_json(text).unwrap();
        // `json.dumps(json.loads(text), indent=2)` in CPython 3.12.
        let expected = "{\n  \"z\": 1,\n  \"a\": [\n    1.0,\n    1e-06,\n    {},\n    []\n  ],\n  \"\\u00e9\\u0001\": \"x\\\"\\\\\\u20ac\\ud83d\\ude00\",\n  \"n\": null,\n  \"t\": true,\n  \"m\": 0\n}";
        assert_eq!(python_dumps(&value).unwrap(), expected);
        assert!(parse_json(r#"{"a": 1, "a": 2}"#).is_err());
        assert!(parse_json("[01]").is_err());
        assert!(parse_json("[NaN]").is_err());
        assert!(parse_json("[1] x").is_err());
    }

    #[test]
    fn npy_headers() {
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        let header = "{'descr': '<f2', 'fortran_order': False, 'shape': (3, 4), }";
        let padded = format!("{header:<54}\n");
        bytes.extend((padded.len() as u16).to_le_bytes());
        bytes.extend(padded.as_bytes());
        let parsed = parse_npy_header(&bytes).unwrap();
        assert_eq!(parsed.descr, "<f2");
        assert_eq!(parsed.shape, [3, 4]);
        assert_eq!(parsed.data_offset as usize, 10 + padded.len());
        let at = bytes.windows(5).position(|w| w == b"False").unwrap();
        let mut fortran = bytes.clone();
        fortran[at..at + 5].copy_from_slice(b"True ");
        assert!(parse_npy_header(&fortran).is_err());
        assert!(parse_npy_header(b"NUMPY").is_err());
    }
}
