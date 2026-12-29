//! Asks GitHub whether a newer Spillover is out. Nothing is downloaded or installed, and
//! nothing but the request itself is sent.

use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const HERE: &str = env!("CARGO_PKG_VERSION");
pub const PAGE: &str = "https://github.com/iGerman00/spillover/releases/latest";
const ASK: &str = "https://api.github.com/repos/iGerman00/spillover/releases/latest";
const DAY: u64 = 24 * 60 * 60;

#[derive(Default)]
pub struct Updates {
    asking: Option<Receiver<Option<String>>>,
    pub last: Option<Outcome>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Outcome {
    Current,
    Newer,
    Unreachable,
}

impl Updates {
    pub fn asking(&self) -> bool {
        self.asking.is_some()
    }

    /// In the background; `wake` is called once there is an answer.
    pub fn ask(&mut self, wake: impl FnOnce() + Send + 'static) {
        if self.asking() {
            return;
        }
        let (tell, hear) = channel();
        self.asking = Some(hear);
        std::thread::spawn(move || {
            let _ = tell.send(latest());
            wake();
        });
    }

    /// The version GitHub named, once, when the answer arrives.
    pub fn heard(&mut self) -> Option<String> {
        let answer = match self.asking.as_ref()?.try_recv() {
            Ok(answer) => answer,
            Err(std::sync::mpsc::TryRecvError::Empty) => return None,
            Err(_) => None,
        };
        self.asking = None;
        self.last = Some(match &answer {
            None => Outcome::Unreachable,
            Some(v) if newer(v, HERE) => Outcome::Newer,
            Some(_) => Outcome::Current,
        });
        answer
    }
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Whether a day has passed. A clock set back does not stop the asking for good.
pub fn due(asked: u64, now: u64) -> bool {
    now.abs_diff(asked) >= DAY
}

fn latest() -> Option<String> {
    let agent = spillover_models::agent(true, |c| c.timeout_global(Some(Duration::from_secs(10))));
    let mut answer = agent.get(ASK).header("User-Agent", spillover_models::NAME).call().ok()?;
    named(&answer.body_mut().with_config().limit(1 << 20).read_to_string().ok()?)
}

/// The version in GitHub's answer, if it is one.
fn named(answer: &str) -> Option<String> {
    let answer: serde_json::Value = serde_json::from_str(answer).ok()?;
    let version = answer.get("tag_name")?.as_str()?.trim_start_matches('v').to_string();
    parts(&version).map(|_| version)
}

fn parts(version: &str) -> Option<[u32; 3]> {
    let mut parts = version.split('.').map(|p| p.parse().ok());
    let all = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some(all)
}

pub fn newer(there: &str, here: &str) -> bool {
    matches!((parts(there), parts(here)), (Some(there), Some(here)) if there > here)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_as_numbers() {
        assert!(newer("1.10.0", "1.9.9"));
        assert!(newer("2.0.0", "1.9.9"));
        assert!(!newer("1.0.0", "1.0.0"));
        assert!(!newer("0.9.9", "1.0.0"));
        assert!(!newer("", "1.0.0"));
        assert!(!newer("2.0.0-beta", "1.0.0"));
    }

    #[test]
    fn only_a_version_is_believed() {
        assert_eq!(named(r#"{"tag_name":"v1.2.3","body":"x"}"#).as_deref(), Some("1.2.3"));
        assert_eq!(named(r#"{"tag_name":"click here"}"#), None);
        assert_eq!(named(r#"{"message":"API rate limit exceeded"}"#), None);
        assert_eq!(named("<html>"), None);
    }

    #[test]
    fn asks_once_a_day() {
        assert!(due(0, 1_800_000_000));
        assert!(!due(1_800_000_000, 1_800_000_000 + DAY - 1));
        assert!(due(1_800_000_000, 1_800_000_000 + DAY));
        assert!(due(1_900_000_000, 1_800_000_000));
    }
}
