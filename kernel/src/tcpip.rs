//! TCP/IP: IP addresses, DNS, ping and TCP connections, using smoltcp
//! ("small TCP", a network stack made for systems without an OS).
//!
//! Layers, bottom to top:
//!   net.rs       the network card: sends and receives raw Ethernet frames
//!   Card (here)  hands those frames to smoltcp (smoltcp's `Device` trait)
//!   smoltcp      ARP, IPv4, ICMP (ping), UDP, TCP, DHCP and DNS
//!   commands     ping, resolve, http (in this file, used by the shell)
//!
//! smoltcp never runs by itself: it does its work when we call `poll()` —
//! receive waiting frames, answer them, send what sockets want to send,
//! resend lost data. So every network command here is a small loop:
//! poll, check whether the answer has arrived, idle a moment, repeat.

use crate::{console, net, rng, timer};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::socket::{dhcpv4, dns, icmp, tcp};
use smoltcp::time::Instant;
use smoltcp::wire::{
    DnsQueryType, EthernetAddress, HardwareAddress, Icmpv4Packet, Icmpv4Repr, IpAddress, IpCidr, Ipv4Address, Ipv4Cidr,
};

// ---------------------------------------------------------------------------
// The glue: smoltcp talks to our network card through these three pieces
// ---------------------------------------------------------------------------

/// Our network card, as smoltcp sees it.
struct Card;

/// One received frame, waiting for smoltcp to read it.
struct Rx {
    buf: [u8; net::MAX_FRAME],
    len: usize,
}

/// Permission to send one frame.
struct Tx;

impl Device for Card {
    type RxToken<'a> = Rx;
    type TxToken<'a> = Tx;

    fn receive(&mut self, _now: Instant) -> Option<(Rx, Tx)> {
        let mut rx = Rx { buf: [0; net::MAX_FRAME], len: 0 };
        rx.len = net::receive(&mut rx.buf)?;
        Some((rx, Tx)) // (smoltcp may want to answer right away, e.g. ARP)
    }

    fn transmit(&mut self, _now: Instant) -> Option<Tx> {
        Some(Tx)
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = net::MAX_FRAME; // biggest frame incl. Ethernet header
        caps
    }
}

impl RxToken for Rx {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.buf[..self.len])
    }
}

impl TxToken for Tx {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut buf = [0u8; net::MAX_FRAME];
        let result = f(&mut buf[..len]); // smoltcp writes the frame...
        net::send(&buf[..len]); // ...and the card sends it
        result
    }
}

/// smoltcp's clock: milliseconds since power-on, from the CPU counter.
fn now() -> Instant {
    Instant::from_millis((timer::ticks() as u128 * 1000 / timer::ticks_per_second() as u128) as i64)
}

// ---------------------------------------------------------------------------
// The network stack
// ---------------------------------------------------------------------------

struct Stack {
    card: Card,
    iface: Interface,
    sockets: SocketSet<'static>,
    dhcp: SocketHandle,
    address: Option<Ipv4Cidr>,
    router: Option<Ipv4Address>,
    dns: Vec<Ipv4Address>,
    next_port: u16,
}

/// The one network stack. Only the main core uses it.
struct Global(UnsafeCell<Option<Stack>>);
unsafe impl Sync for Global {}
static STACK: Global = Global(UnsafeCell::new(None));

fn stack() -> Result<&'static mut Stack, String> {
    unsafe { (*STACK.0.get()).as_mut() }.ok_or_else(|| String::from("no network"))
}

/// Set up the stack on top of the network card and start asking for an IP
/// address (DHCP). Call `wait_for_address` to wait for the answer.
pub fn init() -> bool {
    let Some(mac) = net::mac() else { return false };
    let seed = rng::u64().unwrap_or_else(timer::ticks);
    let mut config = Config::new(HardwareAddress::Ethernet(EthernetAddress(mac)));
    config.random_seed = seed; // picks TCP sequence numbers, DHCP ids
    let mut card = Card;
    let iface = Interface::new(config, &mut card, now());
    let mut sockets = SocketSet::new(Vec::new());
    let dhcp = sockets.add(dhcpv4::Socket::new());
    let next_port = 49152 + (seed % 16000) as u16; // local ports for our connections
    let s = Stack { card, iface, sockets, dhcp, address: None, router: None, dns: Vec::new(), next_port };
    unsafe { *STACK.0.get() = Some(s) };
    true
}

impl Stack {
    /// Let smoltcp do its work, and pick up DHCP news.
    fn poll(&mut self) {
        self.iface.poll(now(), &mut self.card, &mut self.sockets);
        let event = self.sockets.get_mut::<dhcpv4::Socket>(self.dhcp).poll();
        match event {
            Some(dhcpv4::Event::Configured(c)) => {
                let (address, router) = (c.address, c.router);
                self.dns = c.dns_servers.iter().copied().collect();
                self.iface.update_ip_addrs(|addrs| {
                    addrs.clear();
                    let _ = addrs.push(IpCidr::Ipv4(address));
                });
                self.iface.routes_mut().remove_default_ipv4_route();
                if let Some(r) = router {
                    let _ = self.iface.routes_mut().add_default_ipv4_route(r);
                }
                self.address = Some(address);
                self.router = router;
            }
            Some(dhcpv4::Event::Deconfigured) => {
                self.iface.update_ip_addrs(|addrs| addrs.clear());
                self.iface.routes_mut().remove_default_ipv4_route();
                self.address = None;
                self.router = None;
                self.dns.clear();
            }
            None => {}
        }
    }

    fn port(&mut self) -> u16 {
        self.next_port = if self.next_port >= 65000 { 49152 } else { self.next_port + 1 };
        self.next_port
    }
}

/// Keep polling until `done` returns an answer, or `seconds` pass, or the
/// user presses Ctrl-C. This is the loop every network command uses.
fn run_until<T>(seconds: f64, mut done: impl FnMut(&mut Stack) -> Option<T>) -> Result<T, String> {
    let s = stack()?;
    let start = timer::ticks();
    loop {
        s.poll();
        if let Some(answer) = done(s) {
            return Ok(answer);
        }
        if console::interrupt_requested() {
            return Err("stopped".into());
        }
        if timer::seconds_since(start) > seconds {
            return Err("no answer (timed out)".into());
        }
        timer::wait(); // idle until the next timer event (~0.3 ms)
    }
}

/// Wait for DHCP to give us an IP address.
pub fn wait_for_address(seconds: f64) -> Result<Ipv4Cidr, String> {
    run_until(seconds, |s| s.address)
}

/// "10.0.2.15/24, gateway 10.0.2.2, DNS 10.0.2.3"
pub fn describe() -> String {
    let Ok(s) = stack() else { return "no network".into() };
    s.poll();
    let Some(addr) = s.address else { return "no IP address yet (DHCP has not answered)".into() };
    let router = s.router.map(|r| format!("{r}")).unwrap_or_else(|| "none".into());
    let dns: Vec<String> = s.dns.iter().map(|d| format!("{d}")).collect();
    format!("IP {addr}, gateway {router}, DNS {}", if dns.is_empty() { "none".into() } else { dns.join(" ") })
}

// ---------------------------------------------------------------------------
// DNS: names → addresses
// ---------------------------------------------------------------------------

/// "example.com" → its IPv4 address (or "1.2.3.4" as it is).
pub fn resolve(name: &str) -> Result<Ipv4Address, String> {
    if let Ok(ip) = name.parse::<Ipv4Address>() {
        return Ok(ip);
    }
    let s = stack()?;
    s.poll();
    let servers: Vec<IpAddress> = s.dns.iter().map(|d| IpAddress::Ipv4(*d)).collect();
    if servers.is_empty() {
        return Err("no DNS server (no IP address yet?)".into());
    }
    // A DNS socket just for this question; removed afterwards.
    let handle = s.sockets.add(dns::Socket::new(&servers, vec![None]));
    let socket = s.sockets.get_mut::<dns::Socket>(handle);
    let query = socket.start_query(s.iface.context(), name, DnsQueryType::A);
    let result = match query {
        Err(e) => Err(format!("{e}")),
        Ok(q) => run_until(5.0, |s| match s.sockets.get_mut::<dns::Socket>(handle).get_query_result(q) {
            Err(dns::GetQueryResultError::Pending) => None,
            Err(dns::GetQueryResultError::Failed) => Some(Err(String::from("name not found"))),
            Ok(addrs) => Some(
                addrs
                    .iter()
                    .find_map(|a| match a {
                        IpAddress::Ipv4(v4) => Some(*v4),
                        #[allow(unreachable_patterns)]
                        _ => None,
                    })
                    .ok_or_else(|| String::from("no IPv4 address for that name")),
            ),
        })
        .and_then(|r| r),
    };
    stack()?.sockets.remove(handle);
    result
}

// ---------------------------------------------------------------------------
// Ping: "are you there?" (ICMP echo)
// ---------------------------------------------------------------------------

/// Send one ping and wait for the reply. Returns the round trip in ms.
pub fn ping(to: Ipv4Address, seq: u16, timeout: f64) -> Result<f64, String> {
    let s = stack()?;
    let rx = icmp::PacketBuffer::new(vec![icmp::PacketMetadata::EMPTY], vec![0; 256]);
    let tx = icmp::PacketBuffer::new(vec![icmp::PacketMetadata::EMPTY], vec![0; 256]);
    let handle = s.sockets.add(icmp::Socket::new(rx, tx));
    let ident = 0x5EED; // "SEED": marks our pings
    let result = (|| {
        let s = stack()?;
        let caps = s.card.capabilities();
        let socket = s.sockets.get_mut::<icmp::Socket>(handle);
        socket.bind(icmp::Endpoint::Ident(ident)).map_err(|e| format!("{e}"))?;
        let payload = *b"SeedOS ping 0123456789abcdef";
        let request = Icmpv4Repr::EchoRequest { ident, seq_no: seq, data: &payload };
        let buf = socket.send(request.buffer_len(), IpAddress::Ipv4(to)).map_err(|e| format!("{e}"))?;
        request.emit(&mut Icmpv4Packet::new_unchecked(buf), &caps.checksum);
        let start = timer::ticks();
        run_until(timeout, |s| {
            let socket = s.sockets.get_mut::<icmp::Socket>(handle);
            if !socket.can_recv() {
                return None;
            }
            let (data, _from) = socket.recv().ok()?;
            let packet = Icmpv4Packet::new_checked(data).ok()?;
            match Icmpv4Repr::parse(&packet, &caps.checksum).ok()? {
                Icmpv4Repr::EchoReply { seq_no, .. } if seq_no == seq => Some(timer::seconds_since(start) * 1000.0),
                _ => None,
            }
        })
    })();
    stack()?.sockets.remove(handle);
    result
}

// ---------------------------------------------------------------------------
// TCP: a reliable two-way connection (what the web and HTTPS run on)
// ---------------------------------------------------------------------------

/// One open TCP connection. Closed (and its socket freed) when dropped.
pub struct Tcp {
    handle: SocketHandle,
}

impl Tcp {
    /// Connect to `ip:port` and wait for the TCP handshake.
    pub fn connect(ip: Ipv4Address, port: u16) -> Result<Tcp, String> {
        let s = stack()?;
        let socket = tcp::Socket::new(tcp::SocketBuffer::new(vec![0; 65536]), tcp::SocketBuffer::new(vec![0; 16384]));
        let handle = s.sockets.add(socket);
        let conn = Tcp { handle }; // from here on, dropping it cleans up
        let local = s.port();
        s.sockets
            .get_mut::<tcp::Socket>(handle)
            .connect(s.iface.context(), (IpAddress::Ipv4(ip), port), local)
            .map_err(|e| format!("{e}"))?;
        run_until(10.0, |s| {
            let t = s.sockets.get_mut::<tcp::Socket>(handle);
            if t.may_send() {
                Some(Ok(()))
            } else if !t.is_active() {
                Some(Err(String::from("connection refused")))
            } else {
                None
            }
        })??;
        Ok(conn)
    }

    /// Send all of `data` (waiting while the send buffer is full).
    pub fn send(&self, mut data: &[u8]) -> Result<(), String> {
        while !data.is_empty() {
            data = run_until(30.0, |s| {
                let t = s.sockets.get_mut::<tcp::Socket>(self.handle);
                if !t.may_send() {
                    return Some(Err(String::from("connection closed")));
                }
                match t.send_slice(data) {
                    Ok(0) => None, // buffer full: poll and try again
                    Ok(n) => Some(Ok(&data[n..])),
                    Err(e) => Some(Err(format!("{e}"))),
                }
            })??;
        }
        Ok(())
    }

    /// Wait for data and read it into `buf`. Ok(0) means the other side has
    /// closed the connection (everything has been read).
    pub fn recv(&self, buf: &mut [u8], seconds: f64) -> Result<usize, String> {
        run_until(seconds, |s| {
            let t = s.sockets.get_mut::<tcp::Socket>(self.handle);
            if t.can_recv() {
                return Some(t.recv_slice(buf).map_err(|e| format!("{e}")));
            }
            if !t.may_recv() { Some(Ok(0)) } else { None }
        })?
    }
}

impl Drop for Tcp {
    fn drop(&mut self) {
        if let Ok(s) = stack() {
            s.sockets.get_mut::<tcp::Socket>(self.handle).abort();
            s.poll(); // send the "reset" so the other side stops sending
            s.sockets.remove(self.handle);
        }
    }
}

/// Plain HTTP GET (not encrypted — see tls.rs for HTTPS). Calls `on_data`
/// with each piece of the answer as it arrives. Returns the total bytes.
pub fn http_get(host: &str, path: &str, mut on_data: impl FnMut(&[u8])) -> Result<usize, String> {
    let ip = resolve(host)?;
    let tcp = Tcp::connect(ip, 80)?;
    let request = format!("GET {path} HTTP/1.0\r\nHost: {host}\r\nUser-Agent: SeedOS\r\nConnection: close\r\n\r\n");
    tcp.send(request.as_bytes())?;
    let mut total = 0;
    let mut chunk = [0u8; 4096];
    loop {
        match tcp.recv(&mut chunk, 30.0)? {
            0 => return Ok(total),
            n => {
                total += n;
                on_data(&chunk[..n]);
            }
        }
    }
}
