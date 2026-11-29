//! The network card: QEMU's virtio-net device.
//!
//! This is the lowest layer of networking: it sends and receives raw
//! Ethernet frames ("packets"). It knows nothing about IP addresses, TCP or
//! the internet — that's the next layer up (smoltcp, step 3).
//!
//! Unlike the disk, a network card has TWO queues:
//!   queue 0, receive:  we hand the card empty buffers ahead of time; each time
//!                      a frame arrives, the card fills one and marks it used.
//!                      We read it, then give the buffer back.
//!   queue 1, transmit: we fill a buffer with a frame and hand it over; the
//!                      card sends it and marks it used, so we can reuse it.
//!
//! Every frame in either direction starts with a 12-byte virtio header
//! (checksum and segmentation hints — we use none, so it's all zeros).
//!
//! In QEMU the card is plugged into "user networking": a pretend home router
//! (gateway 10.0.2.2, DNS 10.0.2.3) that reaches the internet through the Mac.

use crate::virtio::{self, DESC_WRITE, Desc, Device, Queue};
use alloc::boxed::Box;
use core::cell::UnsafeCell;

/// Feature bit: the card tells us its MAC address (in its settings).
const F_MAC: u32 = 1 << 5;

const RX: u32 = 0; // receive queue
const TX: u32 = 1; // transmit queue
const SLOTS: usize = 16; // buffers per queue
const HEADER: usize = 12; // virtio-net header before every frame
const BUF: usize = 2048; // room for the header + the biggest Ethernet frame (1514)
pub const MAX_FRAME: usize = 1514;

#[derive(Clone, Copy, Default)]
pub struct Stats {
    pub sent: u64,
    pub received: u64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
}

struct Net {
    dev: Device,
    rx: Box<Queue<SLOTS>>,
    tx: Box<Queue<SLOTS>>,
    rx_bufs: Box<[[u8; BUF]; SLOTS]>,
    tx_bufs: Box<[[u8; BUF]; SLOTS]>,
    tx_next: usize,      // next transmit slot to use
    tx_in_flight: usize, // frames handed to the card, not yet sent
    mac: [u8; 6],
    stats: Stats,
}

/// The one network card. Only the main core uses it.
struct Global(UnsafeCell<Option<Net>>);
unsafe impl Sync for Global {}
static NET: Global = Global(UnsafeCell::new(None));

fn net() -> Option<&'static mut Net> {
    unsafe { (*NET.0.get()).as_mut() }
}

/// Find and set up the network card. Returns its MAC address.
pub fn init() -> Option<[u8; 6]> {
    let dev = Device::find(virtio::NETWORK).next()?;
    let features = dev.begin(F_MAC)?;
    let rx = Queue::new();
    let tx = Queue::new();
    if !dev.add_queue(RX, &rx) || !dev.add_queue(TX, &tx) {
        return None;
    }
    let mut mac = [0u8; 6];
    if features & F_MAC != 0 {
        for (i, b) in mac.iter_mut().enumerate() {
            *b = dev.config_byte(i);
        }
    } else {
        mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56]; // QEMU's usual default
    }
    let mut n = Net {
        dev,
        rx,
        tx,
        rx_bufs: Box::new([[0; BUF]; SLOTS]),
        tx_bufs: Box::new([[0; BUF]; SLOTS]),
        tx_next: 0,
        tx_in_flight: 0,
        mac,
        stats: Stats::default(),
    };
    // Give the card all receive buffers up front (one descriptor each).
    for i in 0..SLOTS {
        n.rx.desc[i] = Desc { addr: n.rx_bufs[i].as_ptr() as u64, len: BUF as u32, flags: DESC_WRITE, next: 0 };
        n.rx.submit(i as u16);
    }
    n.dev.start();
    n.dev.notify(RX);
    unsafe { *NET.0.get() = Some(n) };
    Some(mac)
}

pub fn mac() -> Option<[u8; 6]> {
    net().map(|n| n.mac)
}

pub fn stats() -> Option<Stats> {
    net().map(|n| n.stats)
}

/// Send one Ethernet frame (destination MAC, source MAC, type, data).
pub fn send(frame: &[u8]) -> bool {
    let Some(n) = net() else { return false };
    if frame.len() > MAX_FRAME {
        return false;
    }
    // Take back the slots the card has finished sending.
    while n.tx.take_used().is_some() {
        n.tx_in_flight -= 1;
    }
    // All slots busy? Wait a moment for the card.
    if n.tx_in_flight == SLOTS {
        if n.tx.wait_used(1.0).is_none() {
            return false;
        }
        n.tx_in_flight -= 1;
    }
    let i = n.tx_next;
    n.tx_next = (i + 1) % SLOTS;
    let buf = &mut n.tx_bufs[i];
    buf[..HEADER].fill(0);
    buf[HEADER..HEADER + frame.len()].copy_from_slice(frame);
    n.tx.desc[i] = Desc { addr: buf.as_ptr() as u64, len: (HEADER + frame.len()) as u32, flags: 0, next: 0 };
    n.tx.submit(i as u16);
    n.tx_in_flight += 1;
    n.dev.notify(TX);
    n.stats.sent += 1;
    n.stats.bytes_sent += frame.len() as u64;
    true
}

/// Take one received frame, if any has arrived: copies it into `out` and
/// returns its length. Never waits.
pub fn receive(out: &mut [u8]) -> Option<usize> {
    let n = net()?;
    let (slot, len) = n.rx.take_used()?;
    let slot = slot as usize % SLOTS;
    let len = (len as usize).saturating_sub(HEADER).min(out.len());
    out[..len].copy_from_slice(&n.rx_bufs[slot][HEADER..HEADER + len]);
    // Hand the buffer back to the card for the next frame.
    n.rx.submit(slot as u16);
    n.dev.notify(RX);
    n.stats.received += 1;
    n.stats.bytes_received += len as u64;
    Some(len)
}

/// "52:54:00:12:34:56"
pub fn format_mac(mac: &[u8; 6]) -> alloc::string::String {
    let m = mac;
    alloc::format!("{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}", m[0], m[1], m[2], m[3], m[4], m[5])
}

// ---------------------------------------------------------------------------
// A first test: ARP ("who has this IP address?")
// ---------------------------------------------------------------------------

/// Ask the network "who has IP `target`?" and wait for the answer.
/// Returns the MAC address of whoever answers. This is the simplest message
/// on a network, and proves frames really go out and come back.
///
/// We don't have an IP address yet (DHCP is step 3), so we use 10.0.2.15 —
/// the one QEMU's router always hands out first.
pub fn arp_lookup(target: [u8; 4], seconds: f64) -> Option<[u8; 6]> {
    const OUR_IP: [u8; 4] = [10, 0, 2, 15];
    let mac = mac()?;
    let mut f = [0u8; 42];
    f[0..6].copy_from_slice(&[0xff; 6]); // to: everyone (broadcast)
    f[6..12].copy_from_slice(&mac); // from: us
    f[12..14].copy_from_slice(&[0x08, 0x06]); // type: ARP
    f[14..22].copy_from_slice(&[0, 1, 0x08, 0x00, 6, 4, 0, 1]); // Ethernet + IPv4, request
    f[22..28].copy_from_slice(&mac); // sender MAC
    f[28..32].copy_from_slice(&OUR_IP); // sender IP
    // target MAC (unknown: zeros) at 32..38
    f[38..42].copy_from_slice(&target); // target IP: who has this?
    if !send(&f) {
        return None;
    }
    let start = crate::timer::ticks();
    let mut buf = [0u8; MAX_FRAME];
    while crate::timer::seconds_since(start) < seconds {
        let Some(len) = receive(&mut buf) else {
            core::hint::spin_loop();
            continue;
        };
        let r = &buf[..len];
        // An ARP reply (opcode 2) from `target`?
        if len >= 42 && r[12..14] == [0x08, 0x06] && r[20..22] == [0, 2] && r[28..32] == target {
            let mut who = [0u8; 6];
            who.copy_from_slice(&r[22..28]);
            return Some(who);
        }
    }
    None
}
