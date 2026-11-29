//! Asking Claude over the internet: lib/claude's request and answer reader,
//! sent through our encrypted connection (tls.rs).
//!
//!   shell / builder ── Request ──► claude_api::send ── HTTPS ──► api.anthropic.com
//!                   ◄── Event::Text as words arrive, then the finished Reply
//!
//! Only the kernel calls this. Programs (apps) can't: they have no network
//! access at all.

use crate::tls;
use alloc::format;
use alloc::string::String;
use claude::{Event, Reader, Reply, Request};

/// Send `request` with `key`, show progress through `on_event`, and return
/// the finished answer, or what went wrong, in plain words. Ctrl-C stops it.
pub fn send(key: &str, request: &Request, mut on_event: impl FnMut(Event)) -> Result<Reply, String> {
    let bytes = request.http(key)?;
    let mut reader = Reader::new();
    let result = tls::request(claude::API_HOST, 443, &bytes, |data| reader.feed(data, &mut on_event));
    if let Err(e) = result {
        // The connection failed. If the API had already answered with an
        // error, that's the more useful thing to say.
        return match reader.status() {
            0 | 200 => Err(format!("couldn't reach Claude: {e}")),
            _ => Err(reader.finish().err().map(|e| e.explain()).unwrap_or(e)),
        };
    }
    reader.finish().map_err(|e| e.explain())
}
