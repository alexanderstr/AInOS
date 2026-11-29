//! HTTPS: encrypted connections (TLS), using rustls with pure-Rust crypto
//! (rustls-rustcrypto) and Mozilla's list of trusted certificate authorities
//! (webpki-roots).
//!
//! TLS sits between TCP and HTTP:
//!   HTTP        "GET / ..." — the same text as plain HTTP
//!   TLS (here)  encrypts it, and proves the server is who it says it is
//!   TCP         tcpip.rs
//!
//! What happens when we connect (the "handshake"):
//!  1. we say hello, with a fresh random key share (randomness: rng.rs)
//!  2. the server answers with its key share and its certificate chain
//!  3. we check the chain: signed by an authority we trust (webpki-roots),
//!     issued for this host name, not expired (date: clock.rs)
//!  4. both sides derive the same secret keys; everything after is encrypted
//!
//! Without an OS, rustls is used through its "unbuffered" interface: it never
//! touches the network itself. It tells us what it needs — "send these
//! bytes", "I need more bytes", "here is decrypted data" — and we move the
//! bytes over TCP. That loop is `request()` below.

use crate::{clock, rng, tcpip};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::time::Duration;
use rustls::client::UnbufferedClientConnection;
use rustls::pki_types::{ServerName, UnixTime};
use rustls::time_provider::TimeProvider;
use rustls::unbuffered::{ConnectionState, EncodeError, EncryptError, UnbufferedStatus};
use rustls::{ClientConfig, RootCertStore};

// ---------------------------------------------------------------------------
// What rustls needs from the kernel: random numbers and the date
// ---------------------------------------------------------------------------

/// Random numbers for the crypto libraries (they ask the `getrandom`
/// package, which calls this — see kernel/.cargo/config.toml). No device, no
/// randomness: we fail rather than make up guessable "random" keys.
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(dest: *mut u8, len: usize) -> Result<(), getrandom::Error> {
    let buf = unsafe { core::slice::from_raw_parts_mut(dest, len) };
    if rng::fill(buf) { Ok(()) } else { Err(getrandom::Error::UNSUPPORTED) }
}

/// The date, for checking that certificates haven't expired.
#[derive(Debug)]
struct Clock;
impl TimeProvider for Clock {
    fn current_time(&self) -> Option<UnixTime> {
        clock::now().map(|s| UnixTime::since_unix_epoch(Duration::from_secs(s)))
    }
}

// ---------------------------------------------------------------------------
// Settings (made once)
// ---------------------------------------------------------------------------

struct Global(UnsafeCell<Option<Arc<ClientConfig>>>);
unsafe impl Sync for Global {}
static CONFIG: Global = Global(UnsafeCell::new(None));

fn config() -> Result<Arc<ClientConfig>, String> {
    if let Some(c) = unsafe { (*CONFIG.0.get()).as_ref() } {
        return Ok(c.clone());
    }
    if clock::now().is_none() {
        return Err("no clock (needed to check certificates)".into());
    }
    if rng::u64().is_none() {
        return Err("no random number device (needed for encryption keys)".into());
    }
    // ~150 certificate authorities that browsers trust, built into the kernel.
    let roots = RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() };
    let provider = Arc::new(rustls_rustcrypto::provider());
    let config = ClientConfig::builder_with_details(provider, Arc::new(Clock))
        .with_safe_default_protocol_versions() // TLS 1.3 and 1.2
        .map_err(|e| format!("TLS setup: {e}"))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let config = Arc::new(config);
    unsafe { *CONFIG.0.get() = Some(config.clone()) };
    Ok(config)
}

// ---------------------------------------------------------------------------
// One encrypted exchange
// ---------------------------------------------------------------------------

/// What the connection has told us about itself.
pub struct Info {
    pub version: String, // "TLSv1_3"
    pub cipher: String,  // "TLS13_AES_128_GCM_SHA256"
}

/// Connect to `host:port` over TLS, send `request`, and pass every piece of
/// the decrypted answer to `on_data` until the server closes the connection.
/// Returns details about the connection and the total bytes received.
pub fn request(host: &str, port: u16, request: &[u8], mut on_data: impl FnMut(&[u8])) -> Result<(Info, usize), String> {
    let config = config()?;
    let name = ServerName::try_from(host.to_string()).map_err(|_| format!("not a valid host name: {host}"))?;
    let mut conn = UnbufferedClientConnection::new(config, name).map_err(|e| format!("{e}"))?;

    let ip = tcpip::resolve(host)?;
    let tcp = tcpip::Tcp::connect(ip, port)?;

    let mut incoming: Vec<u8> = Vec::new(); // encrypted bytes from the server, not yet used
    let mut outgoing: Vec<u8> = vec![0; 16 * 1024 + 256]; // encrypted bytes for the server
    let mut out_len = 0;
    let mut sent_request = false;
    let mut total = 0;
    let mut chunk = [0u8; 8192];
    let mut info = Info { version: String::new(), cipher: String::new() };

    // Read more encrypted bytes from TCP. False: the server closed TCP.
    let mut read_more = |incoming: &mut Vec<u8>| -> Result<bool, String> {
        let n = tcp.recv(&mut chunk, 30.0)?;
        incoming.extend_from_slice(&chunk[..n]);
        Ok(n > 0)
    };

    loop {
        let UnbufferedStatus { mut discard, state } = conn.process_tls_records(&mut incoming);
        let state = state.map_err(explain)?;
        match state {
            // rustls has handshake bytes for the server: let it write them out.
            ConnectionState::EncodeTlsData(mut s) => loop {
                match s.encode(&mut outgoing[out_len..]) {
                    Ok(n) => {
                        out_len += n;
                        break;
                    }
                    Err(EncodeError::InsufficientSize(e)) => outgoing.resize(out_len + e.required_size, 0),
                    Err(e) => return Err(format!("{e}")),
                }
            },
            // Send what's been written.
            ConnectionState::TransmitTlsData(s) => {
                tcp.send(&outgoing[..out_len])?;
                out_len = 0;
                s.done();
            }
            // rustls needs more bytes from the server to continue the handshake.
            ConnectionState::BlockedHandshake => {
                if !read_more(&mut incoming)? {
                    return Err("the server closed the connection during the handshake".into());
                }
            }
            // Handshake done: send our request (once), then wait for the answer.
            ConnectionState::WriteTraffic(mut w) => {
                if !sent_request {
                    let n = loop {
                        match w.encrypt(request, &mut outgoing) {
                            Ok(n) => break n,
                            Err(EncryptError::InsufficientSize(e)) => outgoing.resize(e.required_size, 0),
                            Err(e) => return Err(format!("{e}")),
                        }
                    };
                    tcp.send(&outgoing[..n])?;
                    sent_request = true;
                } else if !read_more(&mut incoming)? {
                    return Ok((info, total)); // closed without a goodbye message: fine for HTTP
                }
            }
            // Decrypted data from the server.
            ConnectionState::ReadTraffic(mut r) => {
                while let Some(record) = r.next_record() {
                    let record = record.map_err(|e| format!("{e}"))?;
                    discard += record.discard;
                    total += record.payload.len();
                    on_data(record.payload);
                }
            }
            // The server said goodbye: everything has arrived.
            ConnectionState::PeerClosed | ConnectionState::Closed => return Ok((info, total)),
            _ => return Err("unexpected TLS state".into()),
        }
        incoming.drain(..discard);
        if sent_request && info.version.is_empty() {
            info.version = conn.protocol_version().map(|v| format!("{v:?}")).unwrap_or_default();
            info.cipher = conn.negotiated_cipher_suite().map(|c| format!("{:?}", c.suite())).unwrap_or_default();
        }
    }
}

/// Say what went wrong in plain words (the most common certificate problems).
fn explain(e: rustls::Error) -> String {
    use rustls::CertificateError as C;
    let why = match &e {
        rustls::Error::InvalidCertificate(c) => match c {
            C::Expired | C::ExpiredContext { .. } => "its certificate has expired",
            C::NotValidYet | C::NotValidYetContext { .. } => "its certificate is not valid yet (or our clock is wrong)",
            C::NotValidForName | C::NotValidForNameContext { .. } => "its certificate is for a different name",
            C::UnknownIssuer => "its certificate is not signed by an authority we trust",
            C::BadSignature => "its certificate has a bad signature",
            C::Revoked => "its certificate has been revoked",
            _ => "its certificate is not valid",
        },
        _ => return format!("{e}"),
    };
    format!("refused: {why} ({e})")
}

/// HTTPS GET: `request()` with a plain HTTP request inside.
pub fn https_get(host: &str, port: u16, path: &str, on_data: impl FnMut(&[u8])) -> Result<(Info, usize), String> {
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: SeedOS\r\nConnection: close\r\n\r\n");
    request(host, port, req.as_bytes(), on_data)
}
