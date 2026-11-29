//! Reading the answer as it arrives.
//!
//! The answer comes in three layers, all handled here, piece by piece (a
//! piece can end anywhere, even in the middle of a word):
//!
//!  1. HTTP:    "HTTP/1.1 200 OK", headers, a blank line, then the body.
//!  2. Chunked: the body comes in pieces, each prefixed by its length in hex:
//!                "1a\r\n<26 bytes>\r\n" ... "0\r\n\r\n" (the end)
//!  3. Events:  inside the body, "server-sent events", one per blank-line-
//!              separated block, each with a JSON "data:" line:
//!                event: content_block_delta
//!                data: {"type":"content_block_delta","index":1,
//!                       "delta":{"type":"text_delta","text":"Hello"}}
//!
//! The events of one answer, in order:
//!   message_start          id, model, input token count
//!   content_block_start    a "thinking" block, then a "text" block
//!   content_block_delta    the text, a few words at a time
//!   content_block_stop
//!   message_delta          why it stopped, output token count
//!   message_stop           done
//! plus "ping" (keep-alive) and "error" (e.g. overloaded mid-answer).
//!
//! If something is wrong (bad key, out of credit...), the status isn't 200
//! and the body is one JSON error instead of events.

use crate::json;
use crate::{PRICE_INPUT, PRICE_OUTPUT};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Something to show while the answer arrives.
#[derive(Debug, PartialEq)]
pub enum Event<'a> {
    /// Claude started thinking (the text of it isn't sent; show "thinking…").
    Thinking,
    /// The next bit of the answer.
    Text(&'a str),
}

/// The finished answer.
#[derive(Debug, Default, Clone)]
pub struct Reply {
    pub id: String,
    pub model: String,
    pub text: String,
    /// "end_turn" (finished), "max_tokens" (cut off), "refusal" (declined)...
    pub stop_reason: String,
    /// For a refusal: which safety area it fell under, if the API said.
    pub refusal_category: Option<String>,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Reply {
    /// What this answer cost, in US dollars.
    pub fn cost(&self) -> f64 {
        (self.input_tokens as f64 * PRICE_INPUT + self.output_tokens as f64 * PRICE_OUTPUT) / 1_000_000.0
    }

    /// A problem with an otherwise successful answer, in plain words.
    pub fn warning(&self) -> Option<String> {
        match self.stop_reason.as_str() {
            "end_turn" | "stop_sequence" => None,
            "max_tokens" => Some("the answer was cut off: it hit the length limit".into()),
            "refusal" => Some(match &self.refusal_category {
                Some(c) => format!("Claude declined to answer this ({c})"),
                None => "Claude declined to answer this".into(),
            }),
            other => Some(format!("the answer stopped early ({other})")),
        }
    }
}

/// The API said no.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    /// HTTP status (0 if the error came mid-stream or the answer broke off).
    pub status: u16,
    /// The API's name for it, e.g. "authentication_error".
    pub kind: String,
    /// The API's own message.
    pub message: String,
}

impl ApiError {
    /// In plain words, with what to do about it.
    pub fn explain(&self) -> String {
        let why = match (self.kind.as_str(), self.status) {
            ("authentication_error", _) | (_, 401) => "the API key was refused (check it with `claude key`)",
            ("billing_error", _) | (_, 402) => "billing problem on the Anthropic account (out of credit?)",
            ("permission_error", _) | (_, 403) => "this API key isn't allowed to do that",
            ("not_found_error", _) | (_, 404) => "not found (unknown model?)",
            ("request_too_large", _) | (_, 413) => "the request is too big",
            ("rate_limit_error", _) | (_, 429) => "too many requests: wait a minute and try again",
            ("overloaded_error", _) | (_, 529) => "Claude is overloaded right now: try again shortly",
            ("api_error", _) | (_, 500..=599) => "Anthropic had an internal problem: try again",
            ("invalid_request_error", _) | (_, 400) => "the request was rejected",
            ("incomplete", _) => "the answer broke off before the end",
            _ => "the API answered with an error",
        };
        if self.message.is_empty() { why.to_string() } else { format!("{why}: {}", self.message) }
    }

    /// Worth trying again later (busy or a passing problem, not our mistake).
    pub fn retryable(&self) -> bool {
        matches!(self.kind.as_str(), "overloaded_error" | "rate_limit_error" | "api_error" | "incomplete")
            || matches!(self.status, 429 | 500..=599)
    }
}

#[derive(Debug, PartialEq)]
enum Stage {
    Status,  // waiting for "HTTP/1.1 200 OK"
    Headers, // one per line, until a blank line
    Body,
}

#[derive(Debug, PartialEq)]
enum Chunk {
    Size,      // reading "1a\r\n"
    Data(usize), // bytes left in this piece
    DataEnd,   // the "\r\n" after a piece
    Trailers,  // after "0\r\n": lines until a blank one
    Done,
}

/// Biggest single line or error body we accept (an event with a long bit of
/// text is well under this).
const MAX_LINE: usize = 1 << 20;

pub struct Reader {
    stage: Stage,
    status: u16,
    chunked: bool,
    chunk: Chunk,
    event_stream: bool,
    line: Vec<u8>,   // a header or chunk-size line, not finished yet
    event: Vec<u8>,  // an event line, not finished yet (kept apart: a chunk
                     // can end mid-line, and the next chunk's size line
                     // must not get glued onto it)
    data: String,    // the "data:" of the event being collected
    body: Vec<u8>,   // a non-event body (an error)
    reply: Reply,
    error: Option<ApiError>,
    finished: bool, // saw message_stop
}

impl Default for Reader {
    fn default() -> Self {
        Self::new()
    }
}

impl Reader {
    pub fn new() -> Reader {
        Reader {
            stage: Stage::Status,
            status: 0,
            chunked: false,
            chunk: Chunk::Size,
            event_stream: false,
            line: Vec::new(),
            event: Vec::new(),
            data: String::new(),
            body: Vec::new(),
            reply: Reply::default(),
            error: None,
            finished: false,
        }
    }

    /// The HTTP status, once it has arrived (0 before).
    pub fn status(&self) -> u16 {
        self.status
    }

    /// Feed the next piece of the answer (as it came off the connection).
    pub fn feed(&mut self, mut bytes: &[u8], on: &mut impl FnMut(Event)) {
        while !bytes.is_empty() {
            if self.stage != Stage::Body {
                let Some(line) = take_line(&mut self.line, &mut bytes) else { return };
                self.head_line(&line);
            } else if !self.chunked {
                self.body_bytes(bytes, on);
                return;
            } else {
                match self.chunk {
                    Chunk::Size => {
                        let Some(line) = take_line(&mut self.line, &mut bytes) else { return };
                        let hex = line.split(|&b| b == b';').next().unwrap_or(&[]);
                        let size = core::str::from_utf8(hex)
                            .ok()
                            .and_then(|s| usize::from_str_radix(s.trim(), 16).ok())
                            .unwrap_or(0);
                        self.chunk = if size == 0 { Chunk::Trailers } else { Chunk::Data(size) };
                    }
                    Chunk::Data(left) => {
                        let n = left.min(bytes.len());
                        let (piece, rest) = bytes.split_at(n);
                        bytes = rest;
                        self.chunk = if n == left { Chunk::DataEnd } else { Chunk::Data(left - n) };
                        self.body_bytes(piece, on);
                    }
                    Chunk::DataEnd => {
                        if take_line(&mut self.line, &mut bytes).is_none() {
                            return;
                        }
                        self.chunk = Chunk::Size;
                    }
                    Chunk::Trailers => {
                        let Some(line) = take_line(&mut self.line, &mut bytes) else { return };
                        if line.is_empty() {
                            self.chunk = Chunk::Done;
                        }
                    }
                    Chunk::Done => return,
                }
            }
        }
    }

    /// The connection has closed: the finished answer, or what went wrong.
    pub fn finish(mut self) -> Result<Reply, ApiError> {
        // An event without its closing blank line still counts.
        if !self.event.is_empty() {
            let line = core::mem::take(&mut self.event);
            self.event_line(&line, &mut |_| {});
        }
        if !self.data.is_empty() {
            self.dispatch(&mut |_| {});
        }
        if let Some(e) = self.error {
            return Err(e);
        }
        if self.status == 0 {
            return Err(ApiError { status: 0, kind: "incomplete".into(), message: "no answer arrived".into() });
        }
        if self.status != 200 {
            let text = String::from_utf8_lossy(&self.body);
            return Err(match json::parse(&text) {
                Ok(v) => ApiError {
                    status: self.status,
                    kind: v.str_at(&["error", "type"]).unwrap_or("").into(),
                    message: v.str_at(&["error", "message"]).unwrap_or("").into(),
                },
                Err(_) => ApiError { status: self.status, kind: String::new(), message: text.trim().into() },
            });
        }
        if !self.finished {
            return Err(ApiError { status: 0, kind: "incomplete".into(), message: String::new() });
        }
        Ok(self.reply)
    }

    // ---- layer 1: status line and headers -------------------------------

    fn head_line(&mut self, line: &[u8]) {
        let text = String::from_utf8_lossy(line);
        match self.stage {
            Stage::Status => {
                // "HTTP/1.1 200 OK"
                self.status = text.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                self.stage = Stage::Headers;
            }
            Stage::Headers if text.is_empty() => self.stage = Stage::Body,
            Stage::Headers => {
                let Some((name, value)) = text.split_once(':') else { return };
                let value = value.trim().to_ascii_lowercase();
                match name.trim().to_ascii_lowercase().as_str() {
                    "transfer-encoding" => self.chunked = value.contains("chunked"),
                    "content-type" => self.event_stream = value.starts_with("text/event-stream"),
                    _ => {}
                }
            }
            Stage::Body => {}
        }
    }

    // ---- layer 2 done: the body's bytes, in order -------------------------

    fn body_bytes(&mut self, mut bytes: &[u8], on: &mut impl FnMut(Event)) {
        if !(self.status == 200 && self.event_stream) {
            let room = MAX_LINE.saturating_sub(self.body.len());
            self.body.extend_from_slice(&bytes[..bytes.len().min(room)]);
            return;
        }
        while let Some(line) = take_line(&mut self.event, &mut bytes) {
            self.event_line(&line, on);
        }
    }

    // ---- layer 3: events --------------------------------------------------

    fn event_line(&mut self, line: &[u8], on: &mut impl FnMut(Event)) {
        if line.is_empty() {
            self.dispatch(on); // a blank line ends an event
        } else if let Some(rest) = line.strip_prefix(b"data:") {
            let rest = rest.strip_prefix(b" ").unwrap_or(rest);
            if !self.data.is_empty() {
                self.data.push('\n');
            }
            self.data.push_str(&String::from_utf8_lossy(rest));
        }
        // "event: ..." repeats the type that's also in the data; ":" lines
        // are comments. Both ignored.
    }

    fn dispatch(&mut self, on: &mut impl FnMut(Event)) {
        let data = core::mem::take(&mut self.data);
        let Ok(v) = json::parse(&data) else { return };
        match v.str_at(&["type"]).unwrap_or("") {
            "message_start" => {
                self.reply.id = v.str_at(&["message", "id"]).unwrap_or("").into();
                self.reply.model = v.str_at(&["message", "model"]).unwrap_or("").into();
                self.reply.input_tokens = v.u64_at(&["message", "usage", "input_tokens"]).unwrap_or(0);
                self.reply.output_tokens = v.u64_at(&["message", "usage", "output_tokens"]).unwrap_or(0);
            }
            "content_block_start" => {
                if matches!(v.str_at(&["content_block", "type"]), Some("thinking" | "redacted_thinking")) {
                    on(Event::Thinking);
                }
            }
            "content_block_delta" => {
                if v.str_at(&["delta", "type"]) == Some("text_delta") {
                    if let Some(text) = v.str_at(&["delta", "text"]) {
                        self.reply.text.push_str(text);
                        on(Event::Text(text));
                    }
                }
            }
            "message_delta" => {
                if let Some(r) = v.str_at(&["delta", "stop_reason"]) {
                    self.reply.stop_reason = r.into();
                }
                if let Some(c) = v.str_at(&["delta", "stop_details", "category"]) {
                    self.reply.refusal_category = Some(c.into());
                }
                if let Some(n) = v.u64_at(&["usage", "output_tokens"]) {
                    self.reply.output_tokens = n; // a running total, not an increment
                }
                if let Some(n) = v.u64_at(&["usage", "input_tokens"]) {
                    self.reply.input_tokens = n;
                }
            }
            "message_stop" => self.finished = true,
            "error" => {
                self.error = Some(ApiError {
                    status: 0,
                    kind: v.str_at(&["error", "type"]).unwrap_or("").into(),
                    message: v.str_at(&["error", "message"]).unwrap_or("").into(),
                });
            }
            _ => {} // ping, content_block_stop, and anything new
        }
    }
}

/// Take bytes up to the end of a line ("\n"; a "\r" before it is dropped),
/// adding them to what `partial` already holds. None: the line isn't complete
/// yet (what we have stays in `partial` for the next piece).
fn take_line(partial: &mut Vec<u8>, bytes: &mut &[u8]) -> Option<Vec<u8>> {
    let end = bytes.iter().position(|&b| b == b'\n');
    let upto = end.unwrap_or(bytes.len());
    if partial.len() < MAX_LINE {
        partial.extend_from_slice(&bytes[..upto]);
    }
    *bytes = &bytes[(upto + 1).min(bytes.len())..];
    end?;
    let mut line = core::mem::take(partial);
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Some(line)
}
