//! Talk to Claude through Anthropic's Messages API, without an operating
//! system.
//!
//! This crate does the parts that are only text, so they can be tested on
//! the Mac:
//!   request.rs  build the HTTP request (headers + JSON body)
//!   stream.rs   read the HTTP answer as it arrives: status, headers,
//!               "chunked" pieces, and the stream of events inside
//!   json.rs     a small JSON reader and string writer
//!
//! The kernel supplies the rest: the encrypted connection (tls.rs) and the
//! API key (saved on disk by the user).
//!
//! One exchange, end to end:
//!   let req = Request::new("Write a haiku");
//!   let bytes = req.http(key)?;                 // what to send
//!   let mut reader = Reader::new();
//!   ... for each piece received: reader.feed(piece, &mut |event| ...)
//!   let reply = reader.finish()?;               // text, tokens, cost

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod json;
mod request;
mod stream;

pub use request::{Effort, Message, Request, Role};
pub use stream::{ApiError, Event, Reader, Reply};

/// The model SeedOS asks: Claude Opus 5.5.
pub const MODEL: &str = "claude-opus-5-5";
/// Where the API lives (HTTPS, port 443).
pub const API_HOST: &str = "api.anthropic.com";
pub const API_PATH: &str = "/v1/messages";
/// The API version we speak (the `anthropic-version` header).
pub const API_VERSION: &str = "2026-10-21";

/// Claude Opus 5.5 prices, in US dollars per million tokens.
pub const PRICE_INPUT: f64 = 4.0;
pub const PRICE_OUTPUT: f64 = 20.0;

#[cfg(test)]
mod tests;
