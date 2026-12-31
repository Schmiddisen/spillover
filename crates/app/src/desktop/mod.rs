//! What the window toolkit leaves out on Linux: dragging files between programs, and the
//! window's icon on Wayland.

use std::path::PathBuf;

#[cfg(target_os = "linux")]
mod wayland;
#[cfg(target_os = "linux")]
mod x11;

// Elsewhere drops arrive through the window library instead.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub enum News {
    /// Files from another program are over the window, or have left it.
    Hover(bool),
    Dropped(Vec<PathBuf>),
    /// A drag that began here is over.
    DragEnded,
}

/// Repaints the window from another thread.
pub type Wake = std::sync::Arc<dyn Fn() + Send + Sync>;

#[cfg(target_os = "linux")]
pub use linux::Desktop;
#[cfg(not(target_os = "linux"))]
pub use other::Desktop;

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use winit::platform::wayland::WindowExtWayland;

    enum Back {
        Wayland(wayland::Link),
        X11 { window: u32 },
        None,
    }

    pub struct Desktop {
        back: Back,
        tx: Sender<News>,
        rx: Receiver<News>,
        wake: Wake,
    }

    impl Desktop {
        pub fn new(window: &eframe::CreationContext, wake: Wake) -> Self {
            let (tx, rx) = channel();
            let toplevel = window.winit_window().and_then(|w| w.xdg_toplevel());
            let handles = (window.display_handle().map(|h| h.as_raw()), window.window_handle().map(|h| h.as_raw()));
            let back = match handles {
                (Ok(RawDisplayHandle::Wayland(d)), Ok(RawWindowHandle::Wayland(w))) => {
                    // SAFETY: all pointers belong to the live window; `close` runs before it goes away.
                    match unsafe { wayland::Link::new(d.display.as_ptr(), w.surface.as_ptr(), toplevel, tx.clone(), wake.clone()) } {
                        Ok(link) => Back::Wayland(link),
                        Err(_) => Back::None,
                    }
                }
                (_, Ok(RawWindowHandle::Xlib(w))) => Back::X11 { window: w.window as u32 },
                (_, Ok(RawWindowHandle::Xcb(w))) => Back::X11 { window: w.window.get() },
                _ => Back::None,
            };
            Self { back, tx, rx, wake }
        }

        pub fn news(&self) -> Option<News> {
            self.rx.try_recv().ok()
        }

        /// Hand files to whatever the pointer is released over.
        pub fn drag(&self, _: &eframe::Frame, paths: &[PathBuf]) -> Result<(), String> {
            let uris = uri_list(paths);
            match &self.back {
                Back::Wayland(link) => link.drag(uris),
                Back::X11 { window } => {
                    let (window, tx, wake) = (*window, self.tx.clone(), self.wake.clone());
                    std::thread::spawn(move || {
                        let _ = x11::drag(window, &uris);
                        let _ = tx.send(News::DragEnded);
                        wake();
                    });
                }
                Back::None => return Err("this desktop does not support it".into()),
            }
            Ok(())
        }

        /// Must run while the window still exists.
        pub fn close(&mut self) {
            self.back = Back::None;
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod other {
    use super::*;
    use std::sync::mpsc::{Receiver, Sender, channel};

    pub struct Desktop {
        tx: Sender<News>,
        rx: Receiver<News>,
        wake: Wake,
    }

    impl Desktop {
        pub fn new<T>(_: &T, wake: Wake) -> Self {
            let (tx, rx) = channel();
            Self { tx, rx, wake }
        }

        pub fn news(&self) -> Option<News> {
            self.rx.try_recv().ok()
        }

        pub fn drag(&self, frame: &eframe::Frame, paths: &[PathBuf]) -> Result<(), String> {
            let image = drag::Image::Raw(include_bytes!("../../assets/drag.png").to_vec());
            let (tx, wake) = (self.tx.clone(), self.wake.clone());
            let done = move |_: drag::DragResult, _: drag::CursorPosition| {
                let _ = tx.send(News::DragEnded);
                wake();
            };
            drag::start_drag(frame, drag::DragItem::Files(paths.to_vec()), image, done, drag::Options::default()).map_err(|e| e.to_string())
        }

        pub fn close(&mut self) {}
    }
}

/// Paths as `file://` lines, the format every file manager and DAW understands.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn uri_list(paths: &[PathBuf]) -> String {
    let mut out = String::new();
    for p in paths {
        out.push_str("file://");
        for &b in p.as_os_str().as_encoded_bytes() {
            if b.is_ascii_alphanumeric() || b"/-._~".contains(&b) {
                out.push(b as char);
            } else {
                out.push_str(&format!("%{b:02X}"));
            }
        }
        out.push_str("\r\n");
    }
    out
}

/// Files named in dropped or pasted text: `file://` links or plain full paths.
#[cfg(any(target_os = "linux", all(test, unix)))]
pub fn paths_in(text: &str) -> Vec<PathBuf> {
    text.lines()
        .map(|l| l.trim_matches(['\0', ' ', '\r', '"', '\'']))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| match l.strip_prefix("file://") {
            // An optional host name comes before the path.
            Some(rest) => rest.find('/').map(|i| unescape(&rest[i..])),
            None => std::path::Path::new(l).is_absolute().then(|| PathBuf::from(l)),
        })
        .collect()
}

#[cfg(any(target_os = "linux", all(test, unix)))]
fn unescape(s: &str) -> PathBuf {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = (b[i] == b'%').then(|| b.get(i + 1..i + 3)).flatten().and_then(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok());
        out.push(hex.unwrap_or(b[i]));
        i += if hex.is_some() { 3 } else { 1 };
    }
    use std::os::unix::ffi::OsStringExt;
    std::ffi::OsString::from_vec(out).into()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn links_round_trip() {
        let odd = vec![PathBuf::from("/a b/100% #1 é.wav"), PathBuf::from("/x/日本.wav")];
        let text = uri_list(&odd);
        assert!(text.starts_with("file:///a%20b/100%25%20%231%20%C3%A9.wav\r\n"));
        assert_eq!(paths_in(&text), odd);
        assert_eq!(paths_in("file://localhost/a.wav\r\n# note\n/b c.wav\nhello\n%zz"), [PathBuf::from("/a.wav"), PathBuf::from("/b c.wav")]);
    }
}
