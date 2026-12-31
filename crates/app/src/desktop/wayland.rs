//! File drags on Wayland, and the window's icon, over the connection the window
//! already has. Drags run on a thread of their own with its own event queue.

use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use eframe::egui;
use wayland_backend::client::{Backend, ObjectId};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_data_device, wl_data_device_manager, wl_data_offer, wl_data_source, wl_pointer, wl_registry, wl_seat, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop, event_created_child};
use wayland_protocols::xdg::shell::client::xdg_toplevel;
use wayland_protocols::xdg::toplevel_icon::v1::client::{xdg_toplevel_icon_manager_v1, xdg_toplevel_icon_v1};
use wl_data_device_manager::DndAction;

use super::{News, Wake, paths_in};

const URIS: &str = "text/uri-list";

enum Order {
    Drag(String),
    Stop,
}

/// Sends orders to the thread; harmless once the thread is gone.
struct Remote {
    orders: Sender<Order>,
    bell: File,
}

pub struct Link {
    remote: Remote,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct State {
    seat: wl_seat::WlSeat,
    pointer: Option<wl_pointer::WlPointer>,
    device: wl_data_device::WlDataDevice,
    manager: wl_data_device_manager::WlDataDeviceManager,
    window: wl_surface::WlSurface,
    icon: Option<(wl_surface::WlSurface, wl_buffer::WlBuffer)>,
    /// Serial of the last button press over the window: the right to start a drag.
    press: Option<u32>,
    dragging: Option<wl_data_source::WlDataSource>,
    offer: Option<wl_data_offer::WlDataOffer>,
    connection: Connection,
    news: Sender<News>,
    wake: Wake,
}

#[derive(Default)]
struct Offer {
    files: bool,
    action: Option<DndAction>,
}

type Shared = Arc<Mutex<Offer>>;

fn read(offer: &Shared) -> std::sync::MutexGuard<'_, Offer> {
    offer.lock().unwrap_or_else(|e| e.into_inner())
}

impl Link {
    /// # Safety
    /// `display`, `surface` and `toplevel` must be live `wl_display`, `wl_surface` and
    /// `xdg_toplevel` pointers and stay so until the link is dropped.
    pub unsafe fn new(display: *mut std::ffi::c_void, surface: *mut std::ffi::c_void, toplevel: Option<std::ptr::NonNull<std::ffi::c_void>>, news: Sender<News>, wake: Wake) -> Result<Self, Box<dyn std::error::Error>> {
        // SAFETY: promised by the caller.
        let (backend, id) = unsafe { (Backend::from_foreign_display(display.cast()), ObjectId::from_ptr(wl_surface::WlSurface::interface(), surface.cast())?) };
        let connection = Connection::from_backend(backend);
        let window = wl_surface::WlSurface::from_id(&connection, id)?;
        let (globals, queue) = registry_queue_init::<State>(&connection)?;
        let qh = queue.handle();
        // SAFETY: promised by the caller.
        if let Some(id) = toplevel.and_then(|t| unsafe { ObjectId::from_ptr(xdg_toplevel::XdgToplevel::interface(), t.as_ptr().cast()) }.ok()) {
            let toplevel = xdg_toplevel::XdgToplevel::from_id(&connection, id)?;
            if let (Ok(manager), Ok(shm)) = (globals.bind(&qh, 1..=1, ()), globals.bind(&qh, 1..=1, ())) {
                name_tag(&manager, &toplevel, &shm, &qh);
            }
        }
        let seat: wl_seat::WlSeat = globals.bind(&qh, 1..=5, ())?;
        let manager: wl_data_device_manager::WlDataDeviceManager = globals.bind(&qh, 3..=3, ())?;
        let device = manager.get_data_device(&seat, &qh, ());
        let icon = (|| {
            let compositor: wl_compositor::WlCompositor = globals.bind(&qh, 1..=4, ()).ok()?;
            let shm: wl_shm::WlShm = globals.bind(&qh, 1..=1, ()).ok()?;
            let tile = eframe::icon_data::from_png_bytes(include_bytes!("../../assets/drag.png")).ok()?;
            Some((compositor.create_surface(&qh, ()), picture(&tile, &shm, &qh)?))
        })();
        // SAFETY: eventfd returns a fresh descriptor or -1, checked before use.
        let bell = unsafe {
            let fd = libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK);
            if fd < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            File::from(OwnedFd::from_raw_fd(fd))
        };
        let state = State { seat, pointer: None, device, manager, window, icon, press: None, dragging: None, offer: None, connection, news, wake };
        let (orders, inbox) = channel();
        let ear = bell.try_clone()?;
        let thread = std::thread::Builder::new().name("wayland-files".into()).spawn(move || run(state, queue, &inbox, &ear))?;
        Ok(Self { remote: Remote { orders, bell }, thread: Some(thread) })
    }

    pub fn drag(&self, uris: String) {
        self.remote.order(Order::Drag(uris));
    }
}

impl Remote {
    fn order(&self, o: Order) {
        let _ = self.orders.send(o);
        let _ = (&self.bell).write(&1u64.to_ne_bytes());
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        self.remote.order(Order::Stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(mut state: State, mut queue: EventQueue<State>, inbox: &Receiver<Order>, ear: &File) {
    let qh = queue.handle();
    loop {
        if queue.dispatch_pending(&mut state).is_err() {
            return;
        }
        while let Ok(order) = inbox.try_recv() {
            match order {
                Order::Drag(uris) => state.start(uris, &qh),
                Order::Stop => {
                    state.end_drag();
                    if let Some(p) = state.pointer.take()
                        && p.version() >= 3
                    {
                        p.release();
                    }
                    state.device.release();
                    let _ = queue.flush();
                    return;
                }
            }
        }
        if queue.flush().is_err() {
            return;
        }
        // The toolkit reads the same socket; libwayland sorts events into queues.
        let Some(guard) = queue.prepare_read() else { continue };
        let mut fds = [
            libc::pollfd { fd: guard.connection_fd().as_raw_fd(), events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: ear.as_raw_fd(), events: libc::POLLIN, revents: 0 },
        ];
        // SAFETY: a valid array of two descriptors that outlive the call.
        unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
        if fds[1].revents != 0 {
            let _ = { ear }.read(&mut [0u8; 8]);
        }
        if fds[0].revents & libc::POLLIN != 0 {
            let _ = guard.read();
        } else if fds[0].revents != 0 {
            return;
        }
    }
}

impl State {
    fn tell(&self, n: News) {
        let _ = self.news.send(n);
        (self.wake)();
    }

    fn start(&mut self, uris: String, qh: &QueueHandle<Self>) {
        let Some(serial) = self.press.take() else {
            // Already released: nothing to carry.
            self.tell(News::DragEnded);
            return;
        };
        let source = self.manager.create_data_source(qh, uris);
        source.offer(URIS.into());
        source.set_actions(DndAction::Copy);
        self.device.start_drag(Some(&source), &self.window, self.icon.as_ref().map(|i| &i.0), serial);
        if let Some((surface, buffer)) = &self.icon {
            surface.attach(Some(buffer), 0, 0);
            surface.damage(0, 0, i32::MAX, i32::MAX);
            surface.commit();
        }
        self.dragging = Some(source);
    }

    fn end_drag(&mut self) {
        if let Some(s) = self.dragging.take() {
            s.destroy();
            self.tell(News::DragEnded);
        }
    }

    fn drop_offer(&mut self) {
        if let Some(o) = self.offer.take() {
            o.destroy();
        }
    }
}

/// Gives the window its icon. Without this, desktops only know the one of an installed
/// `spillover.desktop`, which there is none of beside an unpacked download.
fn name_tag(manager: &xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1, window: &xdg_toplevel::XdgToplevel, shm: &wl_shm::WlShm, qh: &QueueHandle<State>) {
    let Ok(mut img) = eframe::icon_data::from_png_bytes(include_bytes!("../../assets/icon.png")) else { return };
    let icon = manager.create_icon(qh, ());
    while img.width > 32 {
        img = half(&img);
        // Never destroyed, as the desktop may read it later.
        if let Some(buffer) = picture(&img, shm, qh) {
            icon.add_buffer(&buffer, 1);
        }
    }
    // Shows from the next frame on.
    manager.set_icon(window, Some(&icon));
    icon.destroy();
    manager.destroy();
}

/// Half as wide and high. Every pixel is the average of four, of which clear ones have no say
/// in the colour.
fn half(img: &egui::IconData) -> egui::IconData {
    let (w, h) = (img.width as usize / 2, img.height as usize / 2);
    let at = |x: usize, y: usize| &img.rgba[(y * img.width as usize + x) * 4..][..4];
    let mut rgba = Vec::with_capacity(w * h * 4);
    for (x, y) in (0..w * h).map(|i| (i % w * 2, i / w * 2)) {
        let four = [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)];
        let alpha: u32 = four.iter().map(|p| p[3] as u32).sum();
        rgba.extend((0..3).map(|c| (four.iter().map(|p| p[c] as u32 * p[3] as u32).sum::<u32>() / alpha.max(1)) as u8));
        rgba.push((alpha / 4) as u8);
    }
    egui::IconData { rgba, width: w as u32, height: h as u32 }
}

/// A picture for the desktop, as premultiplied BGRA.
fn picture(img: &egui::IconData, shm: &wl_shm::WlShm, qh: &QueueHandle<State>) -> Option<wl_buffer::WlBuffer> {
    let (w, h) = (img.width as i32, img.height as i32);
    let bytes: Vec<u8> = img
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, a]| {
            let m = |c: u8| (c as u16 * a as u16 / 255) as u8;
            u32::from_be_bytes([a, m(r), m(g), m(b)]).to_ne_bytes()
        })
        .collect();
    // SAFETY: memfd_create returns a fresh descriptor or -1, checked before use.
    let mut file = unsafe {
        let fd = libc::memfd_create(c"spillover-picture".as_ptr(), libc::MFD_CLOEXEC);
        if fd < 0 {
            return None;
        }
        File::from(OwnedFd::from_raw_fd(fd))
    };
    file.write_all(&bytes).ok()?;
    let pool = shm.create_pool(file.as_fd(), bytes.len() as i32, qh, ());
    let buffer = pool.create_buffer(0, w, h, w * 4, wl_shm::Format::Argb8888, qh, ());
    pool.destroy();
    Some(buffer)
}

/// Read what the other program sends, giving up if it goes quiet.
fn receive(pipe: OwnedFd) -> Vec<u8> {
    let mut file = File::from(pipe);
    let mut out = Vec::new();
    let mut block = [0u8; 16 * 1024];
    while out.len() < 16 << 20 {
        let mut fd = libc::pollfd { fd: file.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // SAFETY: one valid descriptor that outlives the call.
        if unsafe { libc::poll(&mut fd, 1, 4000) } <= 0 {
            break;
        }
        match file.read(&mut block) {
            Ok(n) if n > 0 => out.extend(&block[..n]),
            _ => break,
        }
    }
    out
}

impl Dispatch<wl_data_device::WlDataDevice, ()> for State {
    fn event(state: &mut Self, _: &wl_data_device::WlDataDevice, event: wl_data_device::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        use wl_data_device::Event as E;
        match event {
            E::Enter { serial, id: Some(offer), .. } => {
                state.drop_offer();
                let files = offer.data::<Shared>().is_some_and(|d| read(d).files);
                // Our own sounds dragged over ourselves are not a delivery.
                if files && state.dragging.is_none() {
                    offer.accept(serial, Some(URIS.into()));
                    offer.set_actions(DndAction::Copy, DndAction::Copy);
                    state.tell(News::Hover(true));
                } else {
                    offer.accept(serial, None);
                }
                state.offer = Some(offer);
            }
            E::Leave => {
                state.drop_offer();
                state.tell(News::Hover(false));
            }
            E::Drop => {
                state.tell(News::Hover(false));
                let Some(offer) = state.offer.take() else { return };
                let Some(data) = offer.data::<Shared>().cloned() else { return };
                if !read(&data).files || state.dragging.is_some() {
                    offer.destroy();
                    return;
                }
                let mut ends = [0; 2];
                // SAFETY: pipe2 fills both descriptors on success, checked before use.
                let (from, to) = unsafe {
                    if libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) != 0 {
                        offer.destroy();
                        return;
                    }
                    (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1]))
                };
                offer.receive(URIS.into(), to.as_fd());
                let _ = state.connection.flush();
                drop(to);
                let (news, wake, connection) = (state.news.clone(), state.wake.clone(), state.connection.clone());
                std::thread::spawn(move || {
                    let paths = paths_in(&String::from_utf8_lossy(&receive(from)));
                    // Finishing a transfer that settled on no action is a protocol error.
                    if read(&data).action.is_some_and(|a| !a.is_empty()) {
                        offer.finish();
                    }
                    offer.destroy();
                    let _ = connection.flush();
                    let _ = news.send(News::Dropped(paths));
                    wake();
                });
            }
            // The clipboard belongs to someone else in this program.
            E::Selection { id: Some(offer) } => offer.destroy(),
            _ => {}
        }
    }

    event_created_child!(State, wl_data_device::WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (wl_data_offer::WlDataOffer, Shared::default()),
    ]);
}

impl Dispatch<wl_data_offer::WlDataOffer, Shared> for State {
    fn event(_: &mut Self, _: &wl_data_offer::WlDataOffer, event: wl_data_offer::Event, data: &Shared, _: &Connection, _: &QueueHandle<Self>) {
        match event {
            wl_data_offer::Event::Offer { mime_type } if mime_type == URIS => read(data).files = true,
            wl_data_offer::Event::Action { dnd_action: WEnum::Value(a) } => read(data).action = Some(a),
            _ => {}
        }
    }
}

impl Dispatch<wl_data_source::WlDataSource, String> for State {
    fn event(state: &mut Self, _: &wl_data_source::WlDataSource, event: wl_data_source::Event, uris: &String, _: &Connection, _: &QueueHandle<Self>) {
        match event {
            wl_data_source::Event::Send { fd, .. } => {
                let text = uris.clone();
                // The other side may read slowly or never.
                std::thread::spawn(move || {
                    let _ = File::from(fd).write_all(text.as_bytes());
                });
            }
            wl_data_source::Event::Cancelled | wl_data_source::Event::DndFinished => state.end_drag(),
            _ => {}
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(state: &mut Self, seat: &wl_seat::WlSeat, event: wl_seat::Event, _: &(), _: &Connection, qh: &QueueHandle<Self>) {
        if let wl_seat::Event::Capabilities { capabilities: WEnum::Value(c) } = event {
            let has = c.contains(wl_seat::Capability::Pointer);
            if has && state.pointer.is_none() {
                state.pointer = Some(state.seat.get_pointer(qh, ()));
            } else if !has && let Some(p) = state.pointer.take() && seat.version() >= 3 {
                p.release();
            }
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for State {
    fn event(state: &mut Self, _: &wl_pointer::WlPointer, event: wl_pointer::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        const LEFT: u32 = 0x110;
        if let wl_pointer::Event::Button { serial, button: LEFT, state: WEnum::Value(s), .. } = event {
            if s == wl_pointer::ButtonState::Pressed {
                // The pointer is ours again, so whatever was dragged has landed.
                state.end_drag();
                state.press = Some(serial);
            } else {
                state.press = None;
            }
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(_: &mut Self, _: &wl_registry::WlRegistry, _: wl_registry::Event, _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {}
}

delegate_noop!(State: ignore xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1);
delegate_noop!(State: xdg_toplevel_icon_v1::XdgToplevelIconV1);
delegate_noop!(State: ignore wl_shm::WlShm);
delegate_noop!(State: ignore wl_buffer::WlBuffer);
delegate_noop!(State: ignore wl_surface::WlSurface);
delegate_noop!(State: wl_shm_pool::WlShmPool);
delegate_noop!(State: wl_compositor::WlCompositor);
delegate_noop!(State: wl_data_device_manager::WlDataDeviceManager);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_icons_keep_their_edges() {
        let clear = [255, 0, 0, 0];
        let green = [0, 200, 0, 255];
        let img = egui::IconData { rgba: [green, clear, green, green, clear, clear, green, green].concat(), width: 4, height: 2 };
        assert_eq!(half(&img).rgba, [0, 200, 0, 63, 0, 200, 0, 255]);
    }
}
