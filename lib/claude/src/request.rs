//! The request: what we send to POST /v1/messages.
//!
//! The JSON body looks like this (written by hand, see `json()`):
//!   {"model":"claude-opus-5-5","max_tokens":32000,"stream":true,
//!    "thinking":{"type":"adaptive"},"output_config":{"effort":"high"},
//!    "system":"...","messages":[{"role":"user","content":"..."}]}
//!
//! Claude Opus 5.5 always thinks before answering; `effort` sets how hard.
//! Its thinking counts toward `max_tokens` (and the bill) even though the
//! text of it isn't sent back to us.

use crate::json::quote;
use crate::{API_HOST, API_PATH, API_VERSION, MODEL};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// How hard Claude thinks: more effort is slower, costs more, and is better
/// at hard problems.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Effort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    pub fn as_str(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
            Effort::Max => "max",
        }
    }

    pub fn from_str(s: &str) -> Option<Effort> {
        Some(match s {
            "low" => Effort::Low,
            "medium" => Effort::Medium,
            "high" => Effort::High,
            "xhigh" => Effort::XHigh,
            "max" => Effort::Max,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Role {
    User,
    Assistant,
}

/// One turn of the conversation.
#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub model: String,
    /// Standing instructions ("You write SeedOS Python programs...").
    pub system: Option<String>,
    /// The conversation so far; the last one is the user's.
    pub messages: Vec<Message>,
    /// The most tokens Claude may produce, thinking included.
    pub max_tokens: u32,
    pub effort: Effort,
}

impl Request {
    /// A one-question request with the usual settings.
    pub fn new(question: &str) -> Request {
        Request {
            model: MODEL.into(),
            system: None,
            messages: vec![Message { role: Role::User, text: question.into() }],
            max_tokens: 32_000,
            effort: Effort::Medium,
        }
    }

    /// The JSON body.
    pub fn json(&self) -> String {
        let mut j = format!(
            "{{\"model\":{},\"max_tokens\":{},\"stream\":true,\"thinking\":{{\"type\":\"adaptive\"}},\"output_config\":{{\"effort\":\"{}\"}}",
            quote(&self.model),
            self.max_tokens,
            self.effort.as_str()
        );
        if let Some(system) = &self.system {
            j.push_str(&format!(",\"system\":{}", quote(system)));
        }
        j.push_str(",\"messages\":[");
        for (i, m) in self.messages.iter().enumerate() {
            let role = match m.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            if i > 0 {
                j.push(',');
            }
            j.push_str(&format!("{{\"role\":\"{role}\",\"content\":{}}}", quote(&m.text)));
        }
        j.push_str("]}");
        j
    }

    /// The whole HTTP request, ready to send over the encrypted connection.
    /// The key goes in a header, so it must be one line of plain characters
    /// (anything else could smuggle in extra headers).
    pub fn http(&self, key: &str) -> Result<Vec<u8>, String> {
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("the API key has spaces or unusual characters in it".into());
        }
        let body = self.json();
        let head = format!(
            "POST {API_PATH} HTTP/1.1\r\n\
             Host: {API_HOST}\r\n\
             User-Agent: SeedOS\r\n\
             x-api-key: {key}\r\n\
             anthropic-version: {API_VERSION}\r\n\
             content-type: application/json\r\n\
             accept: text/event-stream\r\n\
             content-length: {}\r\n\
             Connection: close\r\n\r\n",
            body.len()
        );
        let mut out = head.into_bytes();
        out.extend_from_slice(body.as_bytes());
        Ok(out)
    }
}
