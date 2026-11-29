//! The shell: read a line, run a command — or, if it isn't a command,
//! hand it to the AI as a plain-language request.

use crate::ai::{self, Brain};
use crate::{apps, clock, console, desktop, heap, net, rng, storage, tcpip, tls};
use aex::Aex;
use alloc::string::String;
use alloc::vec::Vec;
use bootinfo::{BootInfo, memory_kind};

pub fn run(info: &BootInfo, mut brain: Result<Brain, &'static str>) -> ! {
    let mut line = [0u8; 4096]; // long enough for pasted requests
    loop {
        console::prompt("seed> ");
        let Some(input) = console::read_line(&mut line) else { continue };
        let input = String::from(input.trim());
        let (command, arg) = input.split_once(' ').unwrap_or((&input, ""));
        let arg = arg.trim();
        match command {
            "" => {}
            "help" => help(),
            "echo" => say!("{arg}"),
            "clear" => console::clear(),
            "ls" | "dir" => ls(if arg.is_empty() { "/" } else { arg }),
            "cat" => cat(info, arg),
            "mkdir" => file_op("mkdir", arg, |d, p| d.mkdir(p)),
            "rm" | "del" => file_op("rm", arg, |d, p| d.delete(p)),
            "mv" => mv(arg),
            "boot" => boot_files(info),
            "inspect" => inspect(info, arg),
            "apps" => list_apps(),
            "run" => apps::run(arg),
            "history" => apps::history(arg),
            "undo" => apps::restore(arg, None),
            "restore" => match arg.split_once(' ') {
                Some((name, version)) => apps::restore(name.trim(), Some(version.trim())),
                None => say!("usage: restore <program> <version>   (see: history <program>)"),
            },
            "ai" => ai::answer(&mut brain, arg),
            "running" | "ps" => list_running(),
            "bootlog" => console::print(&desktop::boot_messages()),
            // "close calculator", "switch to ping pong" — for apps that are running.
            "close" | "stop" | "kill" | "quit" | "exit" if desktop::find_running(arg).is_some() => close_app(arg),
            "close" | "stop" | "kill" => say!("No running app called '{arg}'. See: running"),
            "switch" | "show" | "go" if desktop::find_running(arg).is_some() => switch_app(arg),
            "mem" => mem(info),
            "date" => date(),
            "random" => random(),
            "net" => network(),
            "ping" => ping(arg),
            "resolve" => resolve(arg),
            "http" => http(arg),
            "https" => https(arg),
            "crash" => crash(),
            // A program's name runs it: "calculator"
            name if arg.is_empty() && storage::with(|d| Ok(d.exists(&apps::path_of(name)))).unwrap_or(false) => apps::run(name),
            // Anything else is a request in plain language.
            _ => ai::handle_request(&mut brain, &input),
        }
    }
}

fn help() {
    say!("Just type what you want, e.g.  make me a calculator  /  start calculator  /  add powers to the calculator");
    say!("Commands:");
    say!("  apps              list programs (in /apps)     run <name> / <name>  run a program");
    say!("  ai <question>     ask the language model (text answer)");
    say!("  history <name>    versions of a program        undo <name>    back to the previous version");
    say!("  restore <name> <version>  put back a saved version");
    say!("  ls [folder]       list files                   cat <file>     show a text file");
    say!("  mkdir <folder>    make a folder                rm <path>      delete a file or empty folder");
    say!("  mv <from> <to>    rename or move               inspect <file> show an AEX file");
    say!("  boot              files preloaded at boot      mem            memory map and heap");
    say!("  date              the date and time (UTC)      random         random numbers from the Mac");
    say!("  net               network: address, packets    ping <host>    is it there? (4 pings)");
    say!("  resolve <name>    name → IP address (DNS)      http <host>[/path]  fetch a web page (plain HTTP)");
    say!("  https <host>[/path]  fetch a web page over an encrypted, certificate-checked connection");
    say!("  clear             clear the screen             crash          test the crash handler");
    say!("  running           apps that are running        close <app>    stop an app and close its tab");
    say!("  switch to <app>   show a running app           bootlog        the messages from startup");
    say!("Apps run in tabs below the chat: click a tab (or F1..F9) to switch, its x to close.");
    say!("Tab moves typing between the chat and the app. In an app: quit or Ctrl-C ends it.");
}

fn list_running() {
    if !desktop::active() {
        return say!("Programs run one at a time on the text console.");
    }
    let apps = desktop::running();
    if apps.is_empty() {
        return say!("No apps running. Start one by its name, e.g. calculator (see: apps)");
    }
    for (name, waiting) in apps {
        say!("  {:<16} {}", name, if waiting { "waiting for you" } else { "working" });
    }
}

fn close_app(arg: &str) {
    let Some(id) = desktop::find_running(arg) else { return };
    desktop::close_app(id); // writes "[name ended]" in the chat
}

fn switch_app(arg: &str) {
    let Some(id) = desktop::find_running(arg) else { return };
    desktop::show_app(id);
    say!("Switched to {}. (Tab: back to the chat)", desktop::app_name(id).unwrap_or_default());
}

fn date() {
    match clock::now() {
        Some(t) => say!("{}", clock::format(t)),
        None => say!("date: no clock chip (PL031) found"),
    }
}

fn random() {
    let mut bytes = [0u8; 16];
    if !rng::fill(&mut bytes) {
        return say!("random: no random number device (virtio-rng) found");
    }
    let hex: String = bytes.iter().map(|b| alloc::format!("{b:02x}")).collect();
    say!("16 random bytes: {hex}");
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    say!("dice roll: {}", n % 6 + 1);
}

fn network() {
    let Some(mac) = net::mac() else {
        return say!("net: no network card (virtio-net) found");
    };
    say!("Network card: virtio-net, MAC {}", net::format_mac(&mac));
    say!("Network: {}", tcpip::describe());
    if let Some(s) = net::stats() {
        say!("Packets: {} sent ({} bytes), {} received ({} bytes)", s.sent, s.bytes_sent, s.received, s.bytes_received);
    }
}

fn ping(host: &str) {
    if host.is_empty() {
        return say!("usage: ping <host>      e.g. ping 10.0.2.2  /  ping example.com");
    }
    let ip = match tcpip::resolve(host) {
        Ok(ip) => ip,
        Err(e) => return say!("ping: {host}: {e}"),
    };
    say!("Pinging {host} ({ip})...");
    for seq in 1..=4 {
        match tcpip::ping(ip, seq, 2.0) {
            Ok(ms) => say!("  reply {seq} from {ip}: {ms:.1} ms"),
            Err(e) if e == "stopped" => return say!("  stopped"),
            Err(e) => say!("  ping {seq}: {e}"),
        }
    }
}

fn resolve(name: &str) {
    if name.is_empty() {
        return say!("usage: resolve <name>   e.g. resolve api.anthropic.com");
    }
    let start = crate::timer::ticks();
    match tcpip::resolve(name) {
        Ok(ip) => say!("{name} → {ip}   ({:.0} ms)", crate::timer::seconds_since(start) * 1000.0),
        Err(e) => say!("resolve: {name}: {e}"),
    }
}

/// http example.com/some/page — shows the answer's first lines and its size.
fn http(arg: &str) {
    let url = arg.trim_start_matches("http://");
    if url.is_empty() {
        return say!("usage: http <host>[/path]   e.g. http example.com");
    }
    let (host, path) = match url.find('/') {
        Some(i) => (&url[..i], &url[i..]),
        None => (url, "/"),
    };
    let start = crate::timer::ticks();
    let mut shown = 0;
    const SHOW: usize = 1200; // print the start of the answer, then just count
    let result = tcpip::http_get(host, path, |data| {
        if shown < SHOW {
            let part = &data[..data.len().min(SHOW - shown)];
            console::print(&String::from_utf8_lossy(part).replace('\r', ""));
            shown += part.len();
        }
    });
    if shown >= SHOW {
        console::print("\n[...]");
    }
    match result {
        Ok(total) => say!("\n--- {total} bytes from {host} in {:.0} ms", crate::timer::seconds_since(start) * 1000.0),
        Err(e) => say!("\nhttp: {host}: {e}"),
    }
}

/// https example.com/page — like http, but encrypted and certificate-checked.
fn https(arg: &str) {
    let url = arg.trim_start_matches("https://");
    if url.is_empty() {
        return say!("usage: https <host>[/path]   e.g. https api.anthropic.com");
    }
    let (host, path) = match url.find('/') {
        Some(i) => (&url[..i], &url[i..]),
        None => (url, "/"),
    };
    // "host:8443" picks another port (443 is the usual one for HTTPS).
    let (host, port) = match host.split_once(':') {
        Some((h, p)) => match p.parse() {
            Ok(p) => (h, p),
            Err(_) => return say!("https: bad port: {p}"),
        },
        None => (host, 443),
    };
    let start = crate::timer::ticks();
    let mut shown = 0;
    const SHOW: usize = 1200;
    let result = tls::https_get(host, port, path, |data| {
        if shown < SHOW {
            let part = &data[..data.len().min(SHOW - shown)];
            console::print(&String::from_utf8_lossy(part).replace('\r', ""));
            shown += part.len();
        }
    });
    if shown >= SHOW {
        console::print("\n[...]");
    }
    match result {
        Ok((info, total)) => say!(
            "\n--- {total} bytes from {host} in {:.0} ms, encrypted: {} {}, certificate checked",
            crate::timer::seconds_since(start) * 1000.0,
            info.version,
            info.cipher
        ),
        Err(e) => say!("\nhttps: {host}: {e}"),
    }
}

fn ls(path: &str) {
    let path = storage::absolute(path);
    match storage::with(|d| d.list(&path)) {
        Ok(entries) if entries.is_empty() => say!("  (empty)"),
        Ok(entries) => {
            for e in entries {
                if e.is_dir {
                    say!("  {:<32} <folder>", e.name);
                } else {
                    say!("  {:<32} {:>10} bytes", e.name, e.size);
                }
            }
        }
        Err(e) => say!("ls: {path}: {e}"),
    }
}

/// Show printable text; replace anything else with '.'.
fn show_text(data: &[u8]) {
    let text: String = data
        .iter()
        .take(16384)
        .map(|&b| if b == b'\n' || b == b'\t' || (0x20..0x7f).contains(&b) { b as char } else { '.' })
        .collect();
    console::print(&text);
    if !text.ends_with('\n') {
        console::print("\n");
    }
}

/// Read from the data disk; fall back to a file preloaded at boot.
fn read_any(info: &BootInfo, name: &str) -> Result<Vec<u8>, String> {
    let path = storage::absolute(name);
    match storage::with(|d| d.read(&path)) {
        Ok(data) => Ok(data),
        Err(e) => info.file(name.trim_start_matches('/')).map(|f| f.data().to_vec()).ok_or(e),
    }
}

fn cat(info: &BootInfo, name: &str) {
    if name.is_empty() {
        return say!("usage: cat <file>");
    }
    match read_any(info, name) {
        Ok(data) => show_text(&data),
        Err(e) => say!("cat: {name}: {e}"),
    }
}

fn file_op(cmd: &str, arg: &str, f: impl FnOnce(&mut storage::Disk, &str) -> Result<(), fat32::Error>) {
    if arg.is_empty() {
        return say!("usage: {cmd} <path>");
    }
    let path = storage::absolute(arg);
    if let Err(e) = storage::with(|d| f(d, &path)) {
        say!("{cmd}: {path}: {e}");
    }
}

fn mv(arg: &str) {
    let Some((from, to)) = arg.split_once(' ') else { return say!("usage: mv <from> <to>") };
    let (from, to) = (storage::absolute(from.trim()), storage::absolute(to.trim()));
    if let Err(e) = storage::with(|d| d.rename(&from, &to)) {
        say!("mv: {e}");
    }
}

fn boot_files(info: &BootInfo) {
    say!("Files preloaded at boot (from the boot disk):");
    for f in info.files() {
        say!("  {:<40} {:>12} bytes", f.name(), f.size);
    }
}

fn list_apps() {
    let apps = apps::list();
    if apps.is_empty() {
        return say!("No programs yet. Try: make me a calculator");
    }
    for a in apps {
        say!("  {:<16} {:<7} {}", a.name, a.version, a.summary);
    }
}

fn inspect(info: &BootInfo, name: &str) {
    if name.is_empty() {
        return say!("usage: inspect <file>   e.g. inspect kernel.aex  or  inspect /apps/calculator.aex");
    }
    let path = if name.contains('/') || name.ends_with(".aex") { String::from(name) } else { apps::path_of(name) };
    let data = match read_any(info, &path).or_else(|_| read_any(info, name)) {
        Ok(d) => d,
        Err(e) => return say!("inspect: {name}: {e}"),
    };
    let aex = match Aex::parse(&data) {
        Ok(a) => a,
        Err(e) => return say!("inspect: {name}: {e}"),
    };
    let h = aex.header;
    say!("{name}: AEX v{}.{}, kind {}", h.version_major, h.version_minor, aex::kind::name(h.kind));
    if h.kind != aex::kind::PROGRAM {
        say!("  load at {:#x}, entry {:#x}, needs {} KB of memory", h.load_address, h.entry, h.memory_size / 1024);
    }
    say!("  sections:");
    for s in aex.sections() {
        let arch = if s.kind == aex::section::CODE { aex::arch::name(s.arch) } else { "" };
        say!("    {:<9} {:>9} bytes  {arch}", aex::section::name(s.kind), s.size);
    }
    for kind in [aex::section::MANIFEST, aex::section::INTENT, aex::section::HISTORY, aex::section::SOURCE] {
        if let Some(text) = aex.text(kind) {
            say!("\n--- {} ---", aex::section::name(kind));
            show_text(text.as_bytes());
        }
    }
}

fn mem(info: &BootInfo) {
    let mut totals = [0u64; 5];
    for r in info.memory() {
        totals[(r.kind as usize).min(4)] += r.pages * 4096;
    }
    say!("Memory map ({} regions):", info.memory().len());
    for (kind, bytes) in totals.iter().enumerate() {
        if *bytes > 0 {
            say!("  {:<24} {:>8.1} MB", memory_kind::name(kind as u32), *bytes as f64 / 1_048_576.0);
        }
    }
    let (start, used, total) = heap::stats();
    say!("Heap: {:.1} MB used of {:.1} MB (starts at {start:#x})", used as f64 / 1_048_576.0, total as f64 / 1_048_576.0);
    if let Ok((free, total)) = storage::with(|d| d.space()) {
        say!("Data disk: {:.1} MB free of {:.1} MB", free as f64 / 1_048_576.0, total as f64 / 1_048_576.0);
    }
}

fn crash() {
    say!("Reading from address 0xdead00000000, which doesn't exist...");
    unsafe { core::ptr::read_volatile(0xdead_0000_0000 as *const u64) };
}
