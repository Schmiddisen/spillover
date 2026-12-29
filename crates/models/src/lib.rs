//! Finds the networks' weights on disk, and fetches them when asked to.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use spillover_engine::model::{WEIGHTS_URL, Weights};
use spillover_engine::{Model, locate};

pub fn own_folder() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("Spillover").join("models")
}

/// Our own folder, then the cache of the original, which may have them already.
pub fn folders() -> Vec<PathBuf> {
    let torch = std::env::var_os("TORCH_HOME").map(PathBuf::from).or_else(|| Some(dirs::home_dir()?.join(".cache").join("torch")));
    std::iter::once(own_folder()).chain(torch.map(|t| t.join("hub").join("checkpoints"))).collect()
}

/// The folder with the networks, for people, and the bytes they take up there.
pub fn kept() -> (PathBuf, u64) {
    let size = |folder: &Path| -> u64 {
        let files = Model::ALL.into_iter().flat_map(Model::weights).flat_map(|w| [folder.join(w.file), part(folder, w)]);
        files.filter_map(|f| Some(f.metadata().ok()?.len())).sum()
    };
    let all = folders().into_iter().map(|f| (size(&f), f)).find(|(bytes, _)| *bytes > 0);
    all.map_or_else(|| (own_folder(), 0), |(bytes, folder)| (folder, bytes))
}

pub fn missing(model: Model) -> Vec<Weights> {
    let folders = folders();
    model.weights().filter(|w| locate(&folders, *w).is_none()).collect()
}

pub fn bytes(weights: &[Weights]) -> u64 {
    weights.iter().map(|w| w.bytes).sum()
}

pub struct Download {
    pub model: Model,
    pub total: u64,
    /// Bytes an earlier try left on the disk.
    pub kept: u64,
    have: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    end: Arc<Mutex<Option<Result<(), String>>>>,
}

impl Download {
    pub fn start(model: Model, wake: impl Fn() + Send + 'static) -> Self {
        let files = missing(model);
        let kept = files.iter().filter_map(|w| Some(part(&own_folder(), *w).metadata().ok()?.len().min(w.bytes))).sum();
        let d = Self { model, total: bytes(&files), kept, have: Default::default(), stop: Default::default(), end: Default::default() };
        let (have, stop, end) = (d.have.clone(), d.stop.clone(), d.end.clone());
        std::thread::spawn(move || {
            let mut before = 0;
            let result = files.iter().try_for_each(|w| {
                fetch(&own_folder(), WEIGHTS_URL, *w, &stop, &mut |bytes| have.store(before + bytes, Relaxed))?;
                before += w.bytes;
                Ok(())
            });
            *end.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            wake();
        });
        d
    }

    pub fn have(&self) -> u64 {
        self.have.load(Relaxed)
    }

    /// The outcome, once.
    pub fn ended(&self) -> Option<Result<(), String>> {
        self.end.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}

fn part(folder: &Path, w: Weights) -> PathBuf {
    folder.join(format!("{}.part", w.file))
}

/// Fetches one file, going on where an earlier try stopped. The file only gets its
/// name once its contents are proven right.
fn fetch(folder: &Path, from: &str, w: Weights, stop: &AtomicBool, tell: &mut dyn FnMut(u64)) -> Result<(), String> {
    let disk = |e: std::io::Error| format!("The model cannot be saved: {e}");
    std::fs::create_dir_all(folder).map_err(disk)?;
    let part = part(folder, w);
    let mut file = OpenOptions::new().create(true).read(true).append(true).open(&part).map_err(disk)?;
    let mut have = file.metadata().map_err(disk)?.len();
    if have > w.bytes {
        file.set_len(0).map_err(disk)?;
        have = 0;
    }
    tell(have);
    let mut tries = 0;
    while have < w.bytes {
        let before = have;
        match transfer(&mut file, &format!("{from}/{}", w.file), &mut have, w.bytes, stop, tell) {
            Ok(()) => {}
            Err(Trouble::Stopped) => return Err("Stopped".into()),
            Err(Trouble::Disk(e)) => return Err(disk(e)),
            Err(Trouble::Net(e)) => {
                // Connections drop during gigabytes; only give up when nothing moves.
                tries = if have > before { 0 } else { tries + 1 };
                if tries >= 4 {
                    return Err(format!("The download failed: {e}"));
                }
                for _ in 0..10 * tries {
                    if stop.load(Relaxed) {
                        return Err("Stopped".into());
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }
    file.sync_all().map_err(disk)?;
    if digest(&mut file, stop).map_err(disk)?.as_deref() != Some(w.sha256) {
        if stop.load(Relaxed) {
            return Err("Stopped".into());
        }
        let _ = std::fs::remove_file(&part);
        return Err("The download arrived damaged. Try again.".into());
    }
    drop(file);
    std::fs::rename(&part, folder.join(w.file)).map_err(disk)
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

fn transfer(file: &mut File, url: &str, have: &mut u64, size: u64, stop: &AtomicBool, tell: &mut dyn FnMut(u64)) -> Result<(), Trouble> {
    let agent = agent(url.starts_with("https:"), |c| c.timeout_connect(Some(Duration::from_secs(20))).timeout_recv_response(Some(Duration::from_secs(30))));
    let mut answer = agent
        .get(url)
        .header("User-Agent", NAME)
        .header("Range", format!("bytes={have}-"))
        .call()
        .map_err(|e| Trouble::Net(e.to_string()))?;
    if answer.status() != 206 && *have > 0 {
        // The server sends the whole file again.
        file.set_len(0).map_err(Trouble::Disk)?;
        *have = 0;
    }
    let mut body = answer.body_mut().with_config().limit(size - *have + 1).reader();
    let mut buffer = vec![0; 256 * 1024];
    loop {
        if stop.load(Relaxed) {
            return Err(Trouble::Stopped);
        }
        let n = body.read(&mut buffer).map_err(|e| Trouble::Net(e.to_string()))?;
        if n == 0 {
            return if *have == size { Ok(()) } else { Err(Trouble::Net("the connection closed early".into())) };
        }
        file.write_all(&buffer[..n]).map_err(Trouble::Disk)?;
        *have += n as u64;
        tell(*have);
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

    /// Serves `body`, dropping the first connection halfway.
    fn serve(body: &'static [u8]) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            for (i, s) in l.incoming().enumerate() {
                let mut s = s.unwrap();
                let from = BufReader::new(s.try_clone().unwrap())
                    .lines()
                    .map_while(Result::ok)
                    .take_while(|l| !l.is_empty())
                    .find_map(|l| l.to_lowercase().strip_prefix("range: bytes=")?.strip_suffix('-')?.parse::<usize>().ok())
                    .unwrap_or(0);
                let rest = &body[from..];
                let sent = if i == 0 { &rest[..rest.len() / 2] } else { rest };
                let _ = write!(s, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", rest.len());
                let _ = s.write_all(sent);
            }
        });
        url
    }

    #[test]
    fn downloads_resume_and_are_checked() {
        let body: &[u8] = b"the weights of a very small network";
        let sha = ring::digest::digest(&ring::digest::SHA256, body).as_ref().iter().map(|b| format!("{b:02x}")).collect::<String>().leak();
        let folder = std::env::temp_dir().join(format!("spillover-models-{}", std::process::id()));
        let right = Weights { file: "right.pt", bytes: body.len() as u64, sha256: sha };
        fetch(&folder, &serve(body), right, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(folder.join("right.pt")).unwrap(), body);
        let wrong = Weights { file: "wrong.pt", sha256: "00", ..right };
        assert!(fetch(&folder, &serve(body), wrong, &AtomicBool::new(false), &mut |_| {}).is_err());
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
