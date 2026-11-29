//! Tests (run on the Mac: `cargo test` in lib/claude). No network, no key.

use crate::json::{self, Value};
use crate::*;
use alloc::string::String;
use alloc::vec::Vec;

// ---- JSON ---------------------------------------------------------------

#[test]
fn json_reads_nested_values() {
    let v = json::parse(r#" {"a": [1, -2.5e2, true, false, null], "b": {"c": "d"}, "e": {}} "#).unwrap();
    assert_eq!(v.path(&["b", "c"]).and_then(Value::as_str), Some("d"));
    assert_eq!(
        v.get("a"),
        Some(&Value::Arr(alloc::vec![
            Value::Num(1.0),
            Value::Num(-250.0),
            Value::Bool(true),
            Value::Bool(false),
            Value::Null
        ]))
    );
    assert_eq!(v.get("e"), Some(&Value::Obj(Vec::new())));
    assert_eq!(v.get("missing"), None);
}

#[test]
fn json_reads_every_escape() {
    let v = json::parse(r#""q\" b\\ s\/ n\n r\r t\t u\u00e9 emoji\ud83c\udf31""#).unwrap();
    assert_eq!(v.as_str(), Some("q\" b\\ s/ n\n r\r t\t ué emoji🌱"));
    // UTF-8 written as-is passes through.
    assert_eq!(json::parse("\"Grüße 🌱\"").unwrap().as_str(), Some("Grüße 🌱"));
}

#[test]
fn json_rejects_garbage() {
    for bad in ["", "{", "[1,", "{\"a\" 1}", "\"never ends", "tru", "{\"a\":1} x", "\"bad \\q\""] {
        assert!(json::parse(bad).is_err(), "{bad:?} should be an error");
    }
    // Deep nesting is refused instead of crashing.
    let deep: String = "[".repeat(1000);
    assert!(json::parse(&deep).is_err());
}

#[test]
fn quote_round_trips() {
    let tricky = "line 1\nline \"2\"\t\\ back\u{1} ctrl é 🌱";
    let q = json::quote(tricky);
    assert!(!q.contains('\n') && !q.contains('\u{1}'));
    assert_eq!(json::parse(&q).unwrap().as_str(), Some(tricky));
}

// ---- the request ------------------------------------------------------------

#[test]
fn request_json_has_the_right_shape() {
    let mut req = Request::new("Write a \"hello\" program\nplease");
    req.system = Some("You write SeedOS Python.".into());
    req.effort = Effort::High;
    req.messages.push(Message { role: Role::Assistant, text: "print('hi')".into() });
    req.messages.push(Message { role: Role::User, text: "Now in caps".into() });

    let v = json::parse(&req.json()).expect("the body must be valid JSON");
    assert_eq!(v.str_at(&["model"]), Some("claude-opus-5-5"));
    assert_eq!(v.u64_at(&["max_tokens"]), Some(32_000));
    assert_eq!(v.get("stream"), Some(&Value::Bool(true)));
    assert_eq!(v.str_at(&["thinking", "type"]), Some("adaptive"));
    assert_eq!(v.str_at(&["output_config", "effort"]), Some("high"));
    assert_eq!(v.str_at(&["system"]), Some("You write SeedOS Python."));
    let Some(Value::Arr(msgs)) = v.get("messages") else { panic!("messages must be a list") };
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0].str_at(&["role"]), Some("user"));
    assert_eq!(msgs[0].str_at(&["content"]), Some("Write a \"hello\" program\nplease"));
    assert_eq!(msgs[1].str_at(&["role"]), Some("assistant"));
    // The API version that removed these rejects them, so never send them.
    for gone in ["temperature", "top_p", "top_k"] {
        assert!(v.get(gone).is_none());
    }
}

#[test]
fn request_without_system_leaves_it_out() {
    let v = json::parse(&Request::new("hi").json()).unwrap();
    assert!(v.get("system").is_none());
    assert_eq!(v.str_at(&["output_config", "effort"]), Some("medium"));
}

#[test]
fn http_request_has_headers_and_exact_length() {
    let req = Request::new("Hi");
    let bytes = req.http("sk-ant-test-123").unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("POST /v1/messages HTTP/1.1\r\n"));
    assert!(head.contains("\r\nHost: api.anthropic.com\r\n"));
    assert!(head.contains("\r\nx-api-key: sk-ant-test-123\r\n"));
    assert!(head.contains("\r\nanthropic-version: 2026-10-21\r\n"));
    assert!(head.contains("\r\ncontent-type: application/json\r\n"));
    assert!(head.contains(&alloc::format!("\r\ncontent-length: {}\r\n", body.len())));
    assert_eq!(body, req.json());
}

#[test]
fn http_refuses_a_key_that_could_inject_headers() {
    let req = Request::new("Hi");
    for bad in ["", "sk ant", "sk-ant\r\nEvil: yes", "sk-ant\n", "ключ"] {
        assert!(req.http(bad).is_err(), "{bad:?} should be refused");
    }
}

#[test]
fn effort_names_round_trip() {
    for e in [Effort::Low, Effort::Medium, Effort::High, Effort::XHigh, Effort::Max] {
        assert_eq!(Effort::from_str(e.as_str()), Some(e));
    }
    assert_eq!(Effort::from_str("extreme"), None);
}

// ---- reading answers ----------------------------------------------------------

/// A real-looking streamed answer (the events the API sends), as SSE text.
fn events() -> String {
    let lines = [
        r#"event: message_start"#,
        r#"data: {"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":null,"usage":{"input_tokens":25,"output_tokens":1}}}"#,
        "",
        r#"event: content_block_start"#,
        r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
        "",
        r#"event: content_block_delta"#,
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"abc"}}"#,
        "",
        r#"data: {"type":"content_block_stop","index":0}"#,
        "",
        r#": a comment line, ignored"#,
        r#"event: ping"#,
        r#"data: {"type": "ping"}"#,
        "",
        r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
        "",
        r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Seeds "}}"#,
        "",
        r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"grow 🌱\n\"slowly\""}}"#,
        "",
        r#"data: {"type":"content_block_stop","index":1}"#,
        "",
        r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1000}}"#,
        "",
        r#"data: {"type":"message_stop"}"#,
        "",
    ];
    lines.join("\r\n") + "\r\n"
}

/// Wrap a body in "chunked" pieces of `size` bytes.
fn chunked(body: &str, size: usize) -> String {
    let mut out = String::new();
    for piece in body.as_bytes().chunks(size) {
        out.push_str(&alloc::format!("{:x}\r\n", piece.len()));
        out.push_str(core::str::from_utf8(piece).unwrap_or_else(|_| panic!("test pieces must split on characters")));
        out.push_str("\r\n");
    }
    out + "0\r\n\r\n"
}

fn ok_head(chunked: bool) -> String {
    let te = if chunked { "Transfer-Encoding: chunked\r\n" } else { "" };
    alloc::format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n{te}request-id: req_1\r\n\r\n")
}

/// Feed `answer` to a Reader in pieces of `step` bytes; collect what it shows.
fn read(answer: &[u8], step: usize) -> (Vec<String>, usize, Result<Reply, ApiError>) {
    let mut reader = Reader::new();
    let mut shown = Vec::new();
    let mut thinking = 0;
    for piece in answer.chunks(step) {
        reader.feed(piece, &mut |e| match e {
            Event::Text(t) => shown.push(String::from(t)),
            Event::Thinking => thinking += 1,
        });
    }
    (shown, thinking, reader.finish())
}

fn check_good_reply(shown: &[String], thinking: usize, reply: Result<Reply, ApiError>) {
    let reply = reply.expect("should be a good reply");
    assert_eq!(shown.concat(), "Seeds grow 🌱\n\"slowly\"");
    assert_eq!(thinking, 1);
    assert_eq!(reply.text, "Seeds grow 🌱\n\"slowly\"");
    assert_eq!(reply.id, "msg_01");
    assert_eq!(reply.model, "claude-opus-5-5");
    assert_eq!(reply.stop_reason, "end_turn");
    assert_eq!(reply.input_tokens, 25);
    assert_eq!(reply.output_tokens, 1000);
    assert_eq!(reply.warning(), None);
    // 25 × $4/M + 1000 × $20/M = $0.0201
    assert!((reply.cost() - 0.0201).abs() < 1e-9);
}

#[test]
fn streamed_answer_in_any_size_pieces() {
    let answer = ok_head(false) + &events();
    // One byte at a time, odd sizes that cut lines anywhere, and all at once.
    for step in [1, 2, 3, 7, 64, 1000, answer.len()] {
        let (shown, thinking, reply) = read(answer.as_bytes(), step);
        check_good_reply(&shown, thinking, reply);
    }
}

#[test]
fn chunked_streamed_answer_in_any_size_pieces() {
    // Chunk boundaries must fall between characters for the test helper, so
    // use an ASCII-only copy for odd chunk sizes and the real one for 1-byte...
    let body = events();
    for chunk_size in [5, 17, 100, 4096] {
        let ascii = body.replace('🌱', "*");
        let answer = ok_head(true) + &chunked(&ascii, chunk_size);
        for step in [1, 3, 50, answer.len()] {
            let (shown, _, reply) = read(answer.as_bytes(), step);
            assert_eq!(shown.concat(), "Seeds grow *\n\"slowly\"");
            assert_eq!(reply.unwrap().output_tokens, 1000);
        }
    }
    // ... and with the emoji, chunked on character boundaries by the server.
    let answer = ok_head(true) + &chunked(&body, body.len());
    for step in [1, 2, 9] {
        let (shown, thinking, reply) = read(answer.as_bytes(), step);
        check_good_reply(&shown, thinking, reply);
    }
}

#[test]
fn emoji_split_across_network_pieces() {
    // The 4 bytes of 🌱 arriving in separate pieces must still come out whole:
    // step 1 above already splits it; check the text pieces are valid too.
    let answer = ok_head(false) + &events();
    let (shown, _, _) = read(answer.as_bytes(), 1);
    assert!(shown.iter().any(|s| s.contains('🌱')));
}

#[test]
fn bad_key_gives_a_plain_error() {
    let body = r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"},"request_id":"req_2"}"#;
    let answer = alloc::format!(
        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{}",
        chunked(body, 30)
    );
    for step in [1, 13, answer.len()] {
        let (shown, _, reply) = read(answer.as_bytes(), step);
        assert!(shown.is_empty());
        let e = reply.unwrap_err();
        assert_eq!(e.status, 401);
        assert_eq!(e.kind, "authentication_error");
        assert_eq!(e.message, "invalid x-api-key");
        assert!(e.explain().starts_with("the API key was refused"));
        assert!(!e.retryable());
    }
}

#[test]
fn overloaded_and_non_json_errors() {
    let body = r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
    let answer = alloc::format!("HTTP/1.1 529 Site Overloaded\r\nContent-Type: application/json\r\n\r\n{body}");
    let e = read(answer.as_bytes(), 8).2.unwrap_err();
    assert_eq!(e.kind, "overloaded_error");
    assert!(e.retryable());

    let answer = "HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/html\r\n\r\n<html>bad gateway</html>";
    let e = read(answer.as_bytes(), 8).2.unwrap_err();
    assert_eq!(e.status, 502);
    assert_eq!(e.message, "<html>bad gateway</html>");
    assert!(e.retryable());
}

#[test]
fn error_in_the_middle_of_the_stream() {
    let mut body = events();
    let cut = body.find("data: {\"type\":\"message_delta\"").unwrap();
    body.truncate(cut);
    body.push_str("event: error\r\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\r\n\r\n");
    let answer = ok_head(false) + &body;
    let (shown, _, reply) = read(answer.as_bytes(), 5);
    assert_eq!(shown.concat(), "Seeds grow 🌱\n\"slowly\""); // the part that arrived was shown
    let e = reply.unwrap_err();
    assert_eq!(e.kind, "overloaded_error");
    assert!(e.explain().contains("overloaded"));
}

#[test]
fn connection_closed_early() {
    let body = events();
    let cut = body.find("data: {\"type\":\"message_stop\"").unwrap();
    let answer = ok_head(false) + &body[..cut];
    let e = read(answer.as_bytes(), 10).2.unwrap_err();
    assert_eq!(e.kind, "incomplete");
    assert!(e.retryable());
    // Nothing at all.
    assert_eq!(read(b"", 1).2.unwrap_err().kind, "incomplete");
}

#[test]
fn last_event_without_final_blank_line_still_counts() {
    let mut body = events();
    body.truncate(body.len() - 2); // drop the final "\r\n"
    let answer = ok_head(false) + &body;
    assert!(read(answer.as_bytes(), 4).2.is_ok());
    body.truncate(body.len() - 2); // ...and the end of the last line too
    let answer = ok_head(false) + &body;
    assert!(read(answer.as_bytes(), 4).2.is_ok());
}

#[test]
fn refusal_and_cut_off_answers_warn() {
    let body = events().replace(
        r#""delta":{"stop_reason":"end_turn","stop_sequence":null}"#,
        r#""delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber"}}"#,
    );
    let reply = read((ok_head(false) + &body).as_bytes(), 50).2.unwrap();
    assert_eq!(reply.stop_reason, "refusal");
    assert_eq!(reply.warning().unwrap(), "Claude declined to answer this (cyber)");

    let body = events().replace("\"end_turn\"", "\"max_tokens\"");
    let reply = read((ok_head(false) + &body).as_bytes(), 50).2.unwrap();
    assert!(reply.warning().unwrap().contains("cut off"));
}
