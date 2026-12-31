//! `spillover-cli song.mp3`: stems without the window.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use spillover_engine::{Device, Event, Model, Options, Quality, Splitter, Stem, decode, folder_name, wav};
use spillover_models::{self as models, Download};

const HELP: &str = "\
Splits songs into vocals, drums, bass and the rest.

Usage: spillover-cli [options] <song>...

Options:
  -m, --model <small|large>             Network to use [small]
  -q, --quality <medium|high|highest>   Default: high for small, highest for large.
                                        Medium and high are the same for small
  -s, --stems <vocals,drums,bass,other> Stems to write [all]
  -d, --device <auto|gpu|cpu>           What to run on [auto]
      --memory <auto|full|low>          Graphics memory. low: the networks take turns on
                                        the GPU, which is slower. The stems are the
                                        same. auto: low on small graphics cards [auto]
  -o, --output-dir <folder>             A folder per song goes in here [separated]
      --models <folder>                 Look for the weights here first
      --download                        Fetch missing weights
  -h, --help
  -V, --version

Each song becomes <output-dir>/<song> (<model>, <quality>)/<stem>.wav, in 32-bit
float at the rate of the song. Files of the same name are replaced.";

struct Wishes {
    songs: Vec<PathBuf>,
    model: Model,
    quality: Option<Quality>,
    stems: Vec<Stem>,
    device: Device,
    turns: Option<bool>,
    output: PathBuf,
    models: Option<PathBuf>,
    download: bool,
}

fn parse(args: impl Iterator<Item = std::ffi::OsString>) -> Result<Wishes, String> {
    let mut w = Wishes {
        songs: Vec::new(),
        model: Model::Small,
        quality: None,
        stems: Vec::new(),
        device: Device::Auto,
        turns: None,
        output: "separated".into(),
        models: None,
        download: false,
    };
    let mut args = args.peekable();
    let mut only_songs = false;
    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy().into_owned();
        if only_songs || !text.starts_with('-') {
            w.songs.push(arg.into());
            continue;
        }
        let mut value = || args.next().ok_or(format!("{text} needs a value"));
        let word = |v: std::ffi::OsString| v.to_string_lossy().to_lowercase();
        match text.as_str() {
            "--" => only_songs = true,
            "--download" => w.download = true,
            "-o" | "--output-dir" => w.output = value()?.into(),
            "--models" => w.models = Some(value()?.into()),
            "-m" | "--model" => {
                w.model = match word(value()?).trim_start_matches("v1-") {
                    "small" => Model::Small,
                    "large" => Model::Large,
                    other => return Err(format!("There is no model called {other}")),
                }
            }
            "-q" | "--quality" => {
                let v = word(value()?);
                w.quality = Some(Quality::ALL.into_iter().find(|q| q.name() == v).ok_or(format!("There is no quality called {v}"))?);
            }
            "-d" | "--device" => {
                w.device = match word(value()?).as_str() {
                    "auto" => Device::Auto,
                    "gpu" => Device::Gpu,
                    "cpu" => Device::Cpu,
                    other => return Err(format!("There is no device called {other}")),
                }
            }
            "--memory" => {
                w.turns = match word(value()?).as_str() {
                    "auto" => None,
                    "full" => Some(false),
                    "low" => Some(true),
                    other => return Err(format!("--memory cannot be {other}")),
                }
            }
            "-s" | "--stems" => {
                for v in word(value()?).split(',').map(str::trim) {
                    let stem = Stem::ALL.into_iter().find(|s| s.name() == v).ok_or(format!("There is no stem called {v}"))?;
                    if !w.stems.contains(&stem) {
                        w.stems.push(stem);
                    }
                }
            }
            _ => return Err(format!("Unknown option {text}")),
        }
    }
    if w.songs.is_empty() {
        return Err("No songs given".into());
    }
    for (i, song) in w.songs.iter().enumerate() {
        if w.songs[..i].iter().any(|s| s.file_stem() == song.file_stem()) {
            return Err(format!("Two songs are called {}, and would replace each other", song.file_stem().unwrap_or_default().to_string_lossy()));
        }
    }
    if w.stems.is_empty() {
        w.stems = Stem::ALL.to_vec();
    }
    Ok(w)
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("spillover-cli {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let wishes = match parse(args.into_iter()) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("{e}. See --help.");
            return ExitCode::from(2);
        }
    };
    match run(&wishes) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// Whether every song worked.
fn run(w: &Wishes) -> Result<bool, String> {
    let mut folders = models::folders();
    folders.splice(0..0, w.models.clone());
    let missing: Vec<_> = w.model.weights().filter(|f| spillover_engine::locate(&folders, *f).is_none()).collect();
    if !missing.is_empty() {
        let size = models::bytes(&missing) as f64 / 1e9;
        if !w.download {
            let files: Vec<_> = missing.iter().map(|m| m.file).collect();
            return Err(format!("The weights of {} are missing. Add --download to fetch {size:.1} GB, or put these into {}:\n{}", w.model.name(), models::own_folder().display(), files.join("\n")));
        }
        fetch(w.model)?;
    }
    let options = Options { model: w.model, device: w.device, gpu: None, stems: w.stems.clone(), turns: w.turns };
    let mut splitter = Splitter::load(&folders, &options).map_err(|e| e.to_string())?;
    eprintln!("{} on {}", w.model.name(), splitter.device);
    if let Some(e) = &splitter.trouble {
        eprintln!("The GPU cannot be used: {e}");
    }
    let mut all = true;
    for song in &w.songs {
        if let Err(e) = split(&mut splitter, song, w) {
            eprintln!("{}: {e}", song.display());
            all = false;
        }
    }
    Ok(all)
}

fn split(splitter: &mut Splitter, path: &Path, w: &Wishes) -> Result<(), spillover_engine::Error> {
    let song = decode(path)?;
    let began = Instant::now();
    let name = path.file_stem().unwrap_or_default();
    let shown = name.to_string_lossy();
    let mut progress = Line::new();
    let quality = w.quality.unwrap_or(w.model.default_quality());
    let mut tell = |e| {
        if let Event::Chunk { index, count, .. } = e {
            progress.show(&format!("{shown}: {:3.0}%", index as f32 / count as f32 * 100.0));
        }
    };
    let stems = splitter.split(&song, quality, false, &mut tell, &|| false)?;
    let folder = w.output.join(folder_name(path, w.model, quality));
    std::fs::create_dir_all(&folder)?;
    for (stem, sound) in &stems {
        wav::save(&folder.join(stem.name()).with_extension("wav"), sound, song.rate)?;
    }
    progress.show("");
    let (spent, length) = (began.elapsed().as_secs_f32(), song.len() as f32 / song.rate as f32);
    println!("{}  ({length:.0} s of music in {spent:.1} s)", folder.display());
    Ok(())
}

fn fetch(model: Model) -> Result<(), String> {
    let download = Download::start(model, || {});
    let mut progress = Line::new();
    loop {
        if let Some(end) = download.ended() {
            progress.show("");
            return end;
        }
        let gigabytes = |b: u64| b as f64 / 1e9;
        let words = download.waits().unwrap_or_else(|| format!("Fetching {}: {:.2} of {:.2} GB", model.name(), gigabytes(download.have()), gigabytes(download.total)));
        progress.show(&words);
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// A line on the terminal that is written over and over. Silent in files and pipes.
struct Line {
    on: bool,
}

impl Line {
    fn new() -> Self {
        Self { on: std::io::stderr().is_terminal() }
    }

    fn show(&mut self, text: &str) {
        if self.on {
            eprint!("\r\x1b[K{text}");
            let _ = std::io::stderr().flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> Result<Wishes, String> {
        parse(s.split(' ').map(Into::into))
    }

    #[test]
    fn options_are_understood() {
        let w = words("-m v1-Large --stems drums,vocals,drums -q high --memory low a.wav -- -b.wav").unwrap();
        assert_eq!(w.turns, Some(true));
        assert_eq!((w.model, w.quality), (Model::Large, Some(Quality::High)));
        assert_eq!(w.stems, [Stem::Drums, Stem::Vocals]);
        assert_eq!(w.songs, [PathBuf::from("a.wav"), "-b.wav".into()]);
        for bad in ["-m huge a.wav", "--stems", "--loud a.wav", "-s guitar a.wav", "-q high", "a.wav x/a.mp3"] {
            assert!(words(bad).is_err(), "{bad}");
        }
    }
}
