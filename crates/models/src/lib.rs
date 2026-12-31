//! Finds the networks' weights on disk, and fetches them when asked to.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use spillover_engine::model::Weights;
use spillover_engine::{Model, locate};

/// Where weights come from: a name for people, and what comes before the file's name.
type Source = (&'static str, String);

/// The same files in several places, as Hugging Face is out of reach in some countries.
fn sources() -> Vec<Source> {
    let all = [("Hugging Face", "https://huggingface.co/facebook/stem-fission/resolve/main"), ("ModelScope", "https://modelscope.cn/models/facebook/stem-fission/resolve/master")];
    all.map(|(name, url)| (name, url.into())).into()
}

/// Where someone wants the networks, if not in the usual folder.
static CHOSEN: Mutex<Option<PathBuf>> = Mutex::new(None);

fn chosen() -> Option<PathBuf> {
    CHOSEN.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Looks for networks in `folder` first from now on, and puts new ones there.
pub fn keep_in(folder: Option<PathBuf>) {
    *CHOSEN.lock().unwrap_or_else(|e| e.into_inner()) = folder;
}

pub fn own_folder() -> PathBuf {
    chosen().unwrap_or_else(usual_folder)
}

fn usual_folder() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("Spillover").join("models")
}

/// Our own folders, then the cache of the original, which may have them already.
pub fn folders() -> Vec<PathBuf> {
    let torch = std::env::var_os("TORCH_HOME").map(PathBuf::from).or_else(|| Some(dirs::home_dir()?.join(".cache").join("torch")));
    chosen().into_iter().chain([usual_folder()]).chain(torch.map(|t| t.join("hub").join("checkpoints"))).collect()
}

/// The folder with the networks, for people, and the bytes they take up there.
pub fn kept() -> (PathBuf, u64) {
    let size = |folder: &Path| -> u64 {
        let files = Model::ALL.into_iter().flat_map(Model::weights).flat_map(|w| [folder.join(w.file), part(folder, w)]);
        files.filter_map(|f| Some(f.metadata().ok()?.len())).sum()
    };
    if let Some(folder) = chosen() {
        return (folder.clone(), size(&folder));
    }
    let all = folders().into_iter().map(|f| (size(&f), f)).find(|(bytes, _)| *bytes > 0);
    all.map_or_else(|| (own_folder(), 0), |(bytes, folder)| (folder, bytes))
}

/// Moves our networks into another folder. Nothing leaves the old one before all of them have
/// arrived. Those of the original's cache stay there.
pub fn take_to(folder: &Path) -> Result<(), String> {
    let names = Model::ALL.into_iter().flat_map(Model::weights).flat_map(|w| [PathBuf::from(w.file), part(Path::new(""), w)]);
    let from: Vec<PathBuf> = chosen().into_iter().chain([usual_folder()]).collect();
    relocate(&from, folder, &names.collect::<Vec<_>>()).map_err(|e| e.to_string())
}

fn relocate(from: &[PathBuf], to: &Path, names: &[PathBuf]) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    // Also shows that something can be written there.
    let trial = to.join(".spillover");
    File::create(&trial)?;
    std::fs::remove_file(&trial)?;
    let to = to.canonicalize()?;
    let mut arrived = Vec::new();
    for old in from.iter().filter(|f| f.canonicalize().is_ok_and(|f| f != to)).flat_map(|f| names.iter().map(|n| f.join(n))) {
        let Some(new) = old.file_name().map(|n| to.join(n)) else { continue };
        if !old.is_file() || new.exists() {
            continue;
        }
        // On the same disk, a second name for the file will do.
        let copied = std::fs::hard_link(&old, &new).or_else(|_| {
            let half = new.with_extension("moving");
            std::fs::copy(&old, &half).and_then(|_| std::fs::rename(&half, &new)).inspect_err(|_| {
                let _ = std::fs::remove_file(&half);
            })
        });
        if let Err(e) = copied {
            arrived.iter().for_each(|(_, new): &(PathBuf, PathBuf)| {
                let _ = std::fs::remove_file(new);
            });
            return Err(e);
        }
        arrived.push((old, new));
    }
    for (old, _) in arrived {
        // One that cannot be removed only takes up room.
        let _ = std::fs::remove_file(old);
    }
    Ok(())
}

pub fn missing(model: Model) -> Vec<Weights> {
    let folders = folders();
    model.weights().filter(|w| locate(&folders, *w).is_none()).collect()
}

pub fn bytes(weights: &[Weights]) -> u64 {
    weights.iter().map(|w| w.bytes).sum()
}

/// What a download shares with whoever started it.
#[derive(Default)]
struct Shared {
    have: AtomicU64,
    stop: AtomicBool,
    waits: Mutex<Option<String>>,
    end: Mutex<Option<Result<(), String>>>,
}

impl Shared {
    fn stopped(&self) -> bool {
        self.stop.load(Relaxed)
    }

    fn wait(&self, words: Option<String>) {
        *self.waits.lock().unwrap_or_else(|e| e.into_inner()) = words;
    }
}

pub struct Download {
    pub model: Model,
    pub total: u64,
    /// Bytes an earlier try left on the disk.
    pub kept: u64,
    shared: Arc<Shared>,
}

impl Download {
    pub fn start(model: Model, wake: impl Fn() + Send + 'static) -> Self {
        let files = missing(model);
        let kept = files.iter().filter_map(|w| Some(part(&own_folder(), *w).metadata().ok()?.len().min(w.bytes))).sum();
        let d = Self { model, total: bytes(&files), kept, shared: Default::default() };
        let shared = d.shared.clone();
        std::thread::spawn(move || {
            let mut before = 0;
            // The one that works stays in front for the next file.
            let mut sources = sources();
            let result = files.iter().try_for_each(|w| {
                fetch(&own_folder(), &mut sources, *w, &shared, before)?;
                before += w.bytes;
                Ok(())
            });
            *shared.end.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            wake();
        });
        d
    }

    pub fn have(&self) -> u64 {
        self.shared.have.load(Relaxed)
    }

    /// What it waits for while nothing arrives.
    pub fn waits(&self) -> Option<String> {
        self.shared.waits.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The outcome, once.
    pub fn ended(&self) -> Option<Result<(), String>> {
        self.shared.end.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
    }
}

fn part(folder: &Path, w: Weights) -> PathBuf {
    folder.join(format!("{}.part", w.file))
}

/// Fetches one file, going on where an earlier try stopped, from another source if one
/// fails. The file only gets its name once its contents are proven right.
fn fetch(folder: &Path, sources: &mut [Source], w: Weights, shared: &Shared, before: u64) -> Result<(), String> {
    let disk = |e: std::io::Error| format!("The model cannot be saved: {e}");
    std::fs::create_dir_all(folder).map_err(disk)?;
    let part = part(folder, w);
    // Not in append mode, in which Windows refuses to empty a file.
    let mut file = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&part).map_err(disk)?;
    let mut have = file.seek(SeekFrom::End(0)).map_err(disk)?;
    if have > w.bytes {
        empty(&mut file).map_err(disk)?;
        have = 0;
    }
    shared.have.store(before + have, Relaxed);
    let mut failed: Vec<(&str, String)> = Vec::new();
    while have < w.bytes {
        let (name, url) = &sources[0];
        let name = *name;
        shared.wait(Some(match failed.last() {
            Some((other, _)) if *other != name => format!("{other} does not answer, trying {name}"),
            Some(_) => format!("Trying {name} again"),
            None => format!("Connecting to {name}"),
        }));
        let start = have;
        match transfer(&mut file, &format!("{url}/{}", w.file), &mut have, w.bytes, shared, before) {
            Ok(()) => {}
            Err(Trouble::Stopped) => return Err("Stopped".into()),
            Err(Trouble::Disk(e)) => return Err(disk(e)),
            // Connections drop during gigabytes; only move on when nothing arrives.
            Err(Trouble::Net(_)) if have > start => failed.clear(),
            Err(Trouble::Net(e)) => {
                failed.push((name, e));
                if failed.len() == 3 * sources.len() {
                    let last: Vec<String> = failed[failed.len() - sources.len()..].iter().map(|(name, e)| format!("{name}: {}", e.trim_start_matches("io: "))).collect();
                    return Err(format!("The download failed. {}", last.join(". ")));
                }
                sources.rotate_left(1);
                if failed.len().is_multiple_of(sources.len()) {
                    for _ in 0..20 {
                        if shared.stopped() {
                            return Err("Stopped".into());
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            }
        }
    }
    shared.wait(None);
    file.sync_all().map_err(disk)?;
    if digest(&mut file, &shared.stop).map_err(disk)?.as_deref() != Some(w.sha256) {
        if shared.stopped() {
            return Err("Stopped".into());
        }
        let _ = std::fs::remove_file(&part);
        return Err("The download arrived damaged. Try again.".into());
    }
    drop(file);
    std::fs::rename(&part, folder.join(w.file)).map_err(disk)
}

fn empty(file: &mut File) -> std::io::Result<()> {
    file.set_len(0)?;
    file.rewind()
}

enum Trouble {
    Net(String),
    Disk(std::io::Error),
    Stopped,
}

/// How requests introduce themselves.
pub const NAME: &str = concat!("Spillover/", env!("CARGO_PKG_VERSION"));

type Config = ureq::config::ConfigBuilder<ureq::typestate::AgentScope>;

/// Makes requests. With `secure`, a redirect cannot lead out of an encrypted connection.
pub fn agent(secure: bool, limits: impl FnOnce(Config) -> Config) -> ureq::Agent {
    // Marked as deprecated for lacking post-quantum ciphers. Public weights and version
    // numbers have no secrets to keep for decades.
    #[allow(deprecated)]
    let ring = rustls::crypto::ring::default_provider();
    let tls = ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(Arc::new(ring)).build();
    limits(ureq::Agent::config_builder().tls_config(tls).https_only(secure)).build().into()
}

/// No connection may be silent for longer.
const PATIENCE: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 20 });

fn transfer(file: &mut File, url: &str, have: &mut u64, size: u64, shared: &Shared, before: u64) -> Result<(), Trouble> {
    let (send, arrive) = sync_channel(8);
    // In a thread of its own, which can be left behind if the connection goes silent.
    let (url, from) = (url.to_string(), *have);
    std::thread::spawn(move || {
        let _ = match request(&url, from, size, &mut |piece| send.send(Ok(piece)).is_ok()) {
            Ok(()) => send.send(Ok(Piece::End)),
            Err(e) => send.send(Err(e)),
        };
    });
    let mut last = Instant::now();
    loop {
        if shared.stopped() {
            return Err(Trouble::Stopped);
        }
        match arrive.recv_timeout(Duration::from_millis(100)) {
            Ok(Ok(Piece::Afresh)) => {
                empty(file).map_err(Trouble::Disk)?;
                *have = 0;
            }
            Ok(Ok(Piece::Bytes(bytes))) => {
                file.write_all(&bytes).map_err(Trouble::Disk)?;
                *have += bytes.len() as u64;
                shared.have.store(before + *have, Relaxed);
                shared.wait(None);
            }
            Ok(Ok(Piece::End)) if *have == size => return Ok(()),
            Ok(Ok(Piece::End)) | Err(RecvTimeoutError::Disconnected) => return Err(Trouble::Net("the connection closed early".into())),
            Ok(Err(e)) => return Err(Trouble::Net(e)),
            Err(RecvTimeoutError::Timeout) if last.elapsed() > PATIENCE => return Err(Trouble::Net("no answer".into())),
            Err(RecvTimeoutError::Timeout) => continue,
        }
        last = Instant::now();
    }
}

enum Piece {
    /// The server sends the whole file again.
    Afresh,
    Bytes(Vec<u8>),
    End,
}

/// Asks for a file from `from` on, and gives away what arrives while it is wanted.
fn request(url: &str, from: u64, size: u64, give: &mut dyn FnMut(Piece) -> bool) -> Result<(), String> {
    let agent = agent(url.starts_with("https:"), |c| c.timeout_connect(Some(Duration::from_secs(10))));
    let mut answer = agent.get(url).header("User-Agent", NAME).header("Range", format!("bytes={from}-")).call().map_err(|e| e.to_string())?;
    let from = if answer.status() == 206 { from } else { 0 };
    // Some networks answer with a page of their own instead.
    if answer.body().content_length().is_some_and(|n| n != size - from) {
        return Err("it sent something else".into());
    }
    if from == 0 && !give(Piece::Afresh) {
        return Ok(());
    }
    let mut body = answer.body_mut().with_config().limit(size - from + 1).reader();
    loop {
        let mut buffer = vec![0; 256 * 1024];
        let n = body.read(&mut buffer).map_err(|e| e.to_string())?;
        buffer.truncate(n);
        if n == 0 || !give(Piece::Bytes(buffer)) {
            return Ok(());
        }
    }
}

fn digest(file: &mut File, stop: &AtomicBool) -> std::io::Result<Option<String>> {
    file.rewind()?;
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buffer = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(Some(hash.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect()));
        }
        if stop.load(Relaxed) {
            return Ok(None);
        }
        hash.update(&buffer[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    /// How a server misbehaves on its first connection, or always.
    #[derive(Clone, Copy, PartialEq)]
    enum Mood {
        Hangs,
        HangsHalfway,
        ClosesHalfway,
        SendsAPage,
        /// Knows no ranges, so the second try starts over.
        StartsOver,
    }

    fn serve(name: &'static str, body: &'static [u8], mood: Mood) -> Source {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut open = Vec::new();
            for (i, s) in l.incoming().enumerate() {
                let mut s = s.unwrap();
                let from = BufReader::new(s.try_clone().unwrap())
                    .lines()
                    .map_while(Result::ok)
                    .take_while(|l| !l.is_empty())
                    .find_map(|l| l.to_lowercase().strip_prefix("range: bytes=")?.strip_suffix('-')?.parse::<usize>().ok())
                    .unwrap_or(0);
                let rest = &body[if mood == Mood::StartsOver { 0 } else { from }..];
                let half = &rest[..rest.len() / 2];
                let sent = match mood {
                    Mood::Hangs => {
                        open.push(s);
                        continue;
                    }
                    Mood::SendsAPage => {
                        let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: 7\r\nConnection: close\r\n\r\nblocked");
                        continue;
                    }
                    Mood::HangsHalfway if i > 0 => {
                        open.push(s);
                        continue;
                    }
                    Mood::ClosesHalfway | Mood::StartsOver if i > 0 => rest,
                    _ => half,
                };
                let status = if mood == Mood::StartsOver { "200 OK" } else { "206 Partial Content" };
                let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", rest.len());
                let _ = s.write_all(sent);
                if mood == Mood::HangsHalfway {
                    open.push(s);
                }
            }
        });
        (name, url)
    }

    const BODY: &[u8] = b"the weights of a very small network";

    fn weights(file: &'static str) -> Weights {
        let sha = ring::digest::digest(&ring::digest::SHA256, BODY).as_ref().iter().map(|b| format!("{b:02x}")).collect::<String>().leak();
        Weights { file, bytes: BODY.len() as u64, sha256: sha }
    }

    fn folder(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("spillover-{name}-{}", std::process::id()))
    }

    #[test]
    fn networks_move_as_a_whole_or_not_at_all() {
        let (all, names) = (folder("move"), ["a.pt", "b.pt.part", "c.pt"].map(PathBuf::from));
        let [one, two, new] = ["one", "two", "new/deep"].map(|n| all.join(n));
        for f in [&one, &two] {
            std::fs::create_dir_all(f).unwrap();
        }
        std::fs::write(one.join("a.pt"), "a").unwrap();
        std::fs::write(one.join("other.txt"), "not ours").unwrap();
        std::fs::write(two.join("a.pt"), "an older one").unwrap();
        std::fs::write(two.join("b.pt.part"), "b").unwrap();
        let from = [one.clone(), two.clone()];
        relocate(&from, &new, &names).unwrap();
        assert_eq!(std::fs::read(new.join("a.pt")).unwrap(), b"a");
        assert_eq!(std::fs::read(new.join("b.pt.part")).unwrap(), b"b");
        // What was not moved is not deleted either.
        assert!(!one.join("a.pt").exists() && one.join("other.txt").exists() && two.join("a.pt").exists() && !two.join("b.pt.part").exists());
        // Moving to where they are already changes nothing.
        relocate(std::slice::from_ref(&new), &new, &names).unwrap();
        assert!(new.join("a.pt").exists());
        // A file is no folder.
        assert!(relocate(std::slice::from_ref(&new), &one.join("other.txt"), &names).is_err() && new.join("a.pt").exists());
        std::fs::remove_dir_all(all).unwrap();
    }

    #[test]
    fn downloads_resume_and_are_checked() {
        let folder = folder("models");
        let mut sources = [serve("one", BODY, Mood::ClosesHalfway)];
        fetch(&folder, &mut sources, weights("right.pt"), &Shared::default(), 0).unwrap();
        assert_eq!(std::fs::read(folder.join("right.pt")).unwrap(), BODY);
        let mut again = [serve("two", BODY, Mood::StartsOver)];
        std::fs::write(part(&folder, weights("again.pt")), [7; 99]).unwrap();
        fetch(&folder, &mut again, weights("again.pt"), &Shared::default(), 0).unwrap();
        assert_eq!(std::fs::read(folder.join("again.pt")).unwrap(), BODY);
        std::fs::remove_file(folder.join("again.pt")).unwrap();
        let wrong = Weights { sha256: "00", ..weights("wrong.pt") };
        assert!(fetch(&folder, &mut sources, wrong, &Shared::default(), 0).is_err());
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn another_source_takes_over() {
        for (i, mood) in [Mood::Hangs, Mood::HangsHalfway, Mood::SendsAPage].into_iter().enumerate() {
            let folder = folder(&format!("sources-{i}"));
            let mut sources = [serve("bad", BODY, mood), serve("good", BODY, Mood::ClosesHalfway)];
            let shared = Shared::default();
            fetch(&folder, &mut sources, weights("right.pt"), &shared, 100).unwrap();
            assert_eq!(std::fs::read(folder.join("right.pt")).unwrap(), BODY);
            assert_eq!((sources[0].0, shared.have.load(Relaxed)), ("good", 100 + BODY.len() as u64));
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    #[test]
    fn a_download_without_any_source_says_so() {
        let folder = folder("nowhere");
        let closed = |name| (name, format!("http://{}", TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap()));
        let e = fetch(&folder, &mut [closed("One"), closed("Two")], weights("right.pt"), &Shared::default(), 0).unwrap_err();
        assert!(e.starts_with("The download failed. One: ") && e.contains(". Two: "), "{e}");
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
