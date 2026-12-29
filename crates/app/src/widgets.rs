//! Hand-drawn controls: lamp buttons, switches, faders and the meter.

use std::f32::consts::TAU;

use eframe::egui::{
    self, Align2, Color32, CornerRadius, Mesh, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
    WidgetInfo, Role, pos2, vec2,
};

use crate::motion::{Feel, Motion, NEEDLE, QUICK};
use crate::theme::*;

/// Hover text that gives way to a smaller control on top. Left alone, the hover text
/// of the larger one stays for as long as the pointer is anywhere inside it, and
/// nothing else in the window may show its own meanwhile.
pub trait Tip {
    fn tip(self, text: impl Into<egui::WidgetText>) -> Self;
}

impl Tip for Response {
    fn tip(self, text: impl Into<egui::WidgetText>) -> Self {
        if self.hovered() || !self.enabled() {
            return self.on_hover_text(text);
        }
        if self.is_tooltip_open() {
            // The control on top gets its turn in the next frame, even if the pointer rests.
            self.ctx.request_repaint();
        }
        self
    }
}

fn ring(p: &Painter, r: &Response, rect: Rect, radius: u8) {
    if r.has_focus() {
        p.rect_stroke(rect.expand(2.0), CornerRadius::same(radius + 2), Stroke::new(1.5, LAMP), StrokeKind::Outside);
    }
}

/// Push button with a backlit cap. The cap sinks when pressed and glows when on.
pub fn lamp_button(ui: &mut Ui, m: &mut Motion, size: Vec2, text: &str, on: bool, color: Color32) -> Response {
    let enabled = ui.is_enabled();
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    r.widget_info(|| WidgetInfo::selected(Role::Button, enabled, on, text));
    if !ui.is_rect_visible(rect) {
        return r;
    }
    let lit = m.to((r.id, "lit"), on as u8 as f32, QUICK).clamp(0.0, 1.0);
    let hover = m.to((r.id, "hover"), (r.hovered() && enabled) as u8 as f32, QUICK).clamp(0.0, 1.0);
    let down = m.to((r.id, "down"), r.is_pointer_button_down_on() as u8 as f32, QUICK).clamp(0.0, 1.0);
    let p = ui.painter();
    if lit > 0.01 && !flat() {
        p.add(egui::Shadow { offset: [0, 0], blur: 11, spread: 0, color: color.gamma_multiply(0.30 * lit) }.as_shape(rect, CornerRadius::same(4)));
    }
    cap(p, rect, down, mix(shade(cap_face(), 0.07 * hover), color, lit * 0.93));
    ring(p, &r, rect, 4);
    let ink = if enabled { mix(LEGEND, INK, lit) } else { FAINT };
    p.text(rect.center() + vec2(0.0, down * 1.2), Align2::CENTER_CENTER, text, legend(13.0), ink);
    r
}

fn cap(p: &Painter, rect: Rect, down: f32, face: Color32) {
    let r = CornerRadius::same(4);
    if flat() {
        p.rect_filled(rect, r, shade(face, -0.25 * down));
        return;
    }
    p.rect_filled(rect.expand(1.0), CornerRadius::same(5), dark(95));
    p.rect_filled(rect.translate(vec2(0.0, 1.0 - down)), r, shade(face, -0.45));
    let top = rect.translate(vec2(0.0, down * 1.2 - 0.6));
    p.rect_filled(top, r, face);
    let half = Rect::from_min_max(top.min + vec2(2.0, 1.0), pos2(top.max.x - 2.0, top.center().y));
    // Moulded plastic: the shine ends in a crisp line across the middle.
    gradient(p, half, light((44.0 * (1.0 - down * 0.7)) as u8), light((15.0 * (1.0 - down * 0.7)) as u8));
    let below = Rect::from_min_max(pos2(half.left(), half.bottom()), top.max - vec2(2.0, 1.0));
    gradient(p, below, light(0), light(12));
    p.hline(top.x_range().shrink(3.0), top.top() + 0.8, Stroke::new(1.0, light((46.0 * (1.0 - down)) as u8)));
}

/// Same cap, drawn icon instead of text.
pub fn icon_button(ui: &mut Ui, m: &mut Motion, size: Vec2, name: &str, on: bool, color: Color32, draw: impl Fn(&Painter, Pos2, Color32)) -> Response {
    let r = lamp_button(ui, m, size, "", on, color);
    let enabled = ui.is_enabled();
    r.widget_info(|| WidgetInfo::selected(Role::Button, enabled, on, name));
    let down = if r.is_pointer_button_down_on() { 1.0 } else { 0.0 };
    draw(ui.painter(), r.rect.center() + vec2(0.0, down), if on { INK } else { LEGEND });
    r.tip(name)
}

pub mod icons {
    use super::*;

    pub fn play(p: &Painter, c: Pos2, ink: Color32) {
        p.add(Shape::convex_polygon(vec![c + vec2(-4.0, -6.0), c + vec2(6.5, 0.0), c + vec2(-4.0, 6.0)], ink, Stroke::NONE));
    }

    /// A block of whole pixels, so that equal ones come out equal wherever they are.
    fn block(c: Pos2, size: Vec2, scale: f32) -> Rect {
        let pixels = (size * scale).round().max(Vec2::splat(1.0));
        let corner = (c.to_vec2() * scale - pixels / 2.0).round();
        Rect::from_min_size((corner / scale).to_pos2(), pixels / scale)
    }

    pub(super) fn pause_bars(c: Pos2, scale: f32) -> [Rect; 2] {
        let left = block(c - vec2(3.2, 0.0), vec2(3.4, 11.0), scale);
        let step = (6.4 * scale).round() / scale;
        [left, left.translate(vec2(step, 0.0))]
    }

    pub fn pause(p: &Painter, c: Pos2, ink: Color32) {
        for bar in pause_bars(c, p.pixels_per_point()) {
            p.rect_filled(bar, 1, ink);
        }
    }

    pub fn sliders(p: &Painter, c: Pos2, ink: Color32) {
        for (x, y) in [(-5.0, 2.0), (0.0, -2.5), (5.0, 1.0)] {
            p.vline(c.x + x, c.y - 6.0..=c.y + 6.0, Stroke::new(1.3, ink));
            p.rect_filled(block(c + vec2(x, y), vec2(4.6, 3.2), p.pixels_per_point()), 1, ink);
        }
    }

    pub fn cross(p: &Painter, c: Pos2, ink: Color32) {
        for d in [vec2(3.5, 3.5), vec2(3.5, -3.5)] {
            p.line_segment([c - d, c + d], Stroke::new(1.4, ink));
        }
    }

    /// Six dots: take hold here.
    pub fn grip(p: &Painter, c: Pos2, ink: Color32) {
        for x in [-2.5, 2.5] {
            for y in [-5.0, 0.0, 5.0] {
                p.circle_filled(c + vec2(x, y), 1.3, ink);
            }
        }
    }
}

/// What the meter shows.
#[derive(Clone, Copy, PartialEq)]
pub enum Dial {
    /// Loudness of what plays, dBFS RMS. 0 VU is -14, so finished masters sit near the top.
    Level(f32),
    /// How sure the network is, 0..=1.
    Sure(f32),
}

/// Needle travel follows voltage, as the real movement does.
fn deflection(vu: f32) -> f32 {
    (10f32.powf(vu / 20.0) / 10f32.powf(3.0 / 20.0)).clamp(0.0, 1.0)
}

/// The meter of the boring look, a plain bar.
pub fn meter(ui: &mut Ui, m: &mut Motion, size: Vec2, dial: Dial, awake: bool) {
    let (rect, r) = ui.allocate_exact_size(size, Sense::hover());
    let (name, help) = match dial {
        Dial::Level(_) => ("Level meter", "Average level of what is playing. 0 VU is −14 dBFS."),
        Dial::Sure(_) => ("Certainty meter", "How sure the network is about who plays what, right now, in per cent."),
    };
    r.widget_info(|| WidgetInfo::labeled(Role::Label, true, name));
    let target = match dial {
        Dial::Level(db) => deflection((db + 14.0).min(4.5)) + if db + 14.0 > 3.0 { 0.03 } else { 0.0 },
        Dial::Sure(s) => s,
    };
    let x = m.to("needle", if awake { target } else { -0.045 }, NEEDLE).clamp(-0.06, 1.06);

    let p = ui.painter();
    let ticks: &[(f32, &str)] = match dial {
        Dial::Level(_) => &[(-20.0, "20"), (-10.0, "10"), (-7.0, "7"), (-5.0, "5"), (-3.0, "3"), (0.0, "0"), (3.0, "3")],
        Dial::Sure(_) => &[(0.0, "0"), (0.25, "25"), (0.5, "50"), (0.75, "75"), (1.0, "100")],
    };
    let level = matches!(dial, Dial::Level(_));
    let place = |v: f32| if level { deflection(v) } else { v };
    let label = if level { "VU" } else { "SURE" };
    let track = Rect::from_center_size(rect.center(), vec2(rect.width() - 12.0, 8.0));
    let zero = egui::lerp(track.x_range(), if level { deflection(0.0) } else { 1.0 });
    let end = egui::lerp(track.x_range(), x.clamp(0.0, 1.0));
    p.rect_filled(track, 2, cap_face());
    p.rect_filled(track.with_max_x(end.min(zero)), 2, LEGEND);
    if end > zero {
        p.rect_filled(Rect::from_x_y_ranges(zero..=end, track.y_range()), 2, RED);
    }
    p.text(track.left_top() - vec2(0.0, 12.0), Align2::LEFT_CENTER, label, legend(12.5), QUIET);
    for (v, name) in ticks.iter().filter(|(v, _)| !level || *v != -7.0) {
        let align = match place(*v) {
            t if t < 0.03 => Align2::LEFT_CENTER,
            t if t > 0.97 => Align2::RIGHT_CENTER,
            _ => Align2::CENTER_CENTER,
        };
        p.text(pos2(egui::lerp(track.x_range(), place(*v)), track.bottom() + 12.0), align, name, legend(11.0), if level && *v > 0.0 { RED } else { QUIET });
    }
    r.tip(help);
}

/// A slide switch with its state printed underneath, for settings.
pub fn switch(ui: &mut Ui, m: &mut Motion, width: f32, on: &mut bool, text: impl AsRef<str>) -> Response {
    let text = text.as_ref();
    let (rect, mut r) = ui.allocate_exact_size(vec2(width, 27.0), Sense::click());
    if r.clicked() {
        *on = !*on;
        r.mark_changed();
    }
    r.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, *on, text));
    if !ui.is_rect_visible(rect) {
        return r;
    }
    let x = m.to((r.id, "switch"), *on as u8 as f32, Feel(24.0, 0.82)).clamp(0.0, 1.0);
    let down = m.to((r.id, "down"), r.is_pointer_button_down_on() as u8 as f32, QUICK).clamp(0.0, 1.0);
    // Its parts lie on top of each other and would show through if each were faded, so a
    // greyed out one is drawn whole and then covered with some of the popup's own color.
    let mut whole = ui.painter().clone();
    let faded = if ui.is_enabled() { 1.0 } else { ui.visuals().disabled_alpha() };
    whole.set_opacity(whole.opacity() / faded);
    let p = &whole;
    let cover = |track: Rect| {
        if faded < 1.0 {
            p.rect_filled(track.expand(3.0), 0, ui.visuals().window_fill.gamma_multiply(1.0 - faded));
        }
    };
    ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, text, body(13.5), LEGEND);
    if flat() {
        let track = Rect::from_center_size(pos2(rect.right() - 21.0, rect.center().y), vec2(40.0, 22.0));
        let hover = m.to((r.id, "hover"), r.hovered() as u8 as f32, QUICK).clamp(0.0, 1.0);
        let off = mix(Color32::from_rgb(0x2C, 0x2C, 0x2C), Color32::from_rgb(0x3A, 0x3A, 0x3A), hover);
        p.rect_filled(track, CornerRadius::same(11), mix(off, LAMP, x));
        // The grip gives a little under the finger, towards where it is going.
        let long = 16.0 + 4.0 * down;
        let left = egui::lerp(track.left() + 3.0..=track.right() - 3.0 - long, x);
        let grip = Rect::from_min_size(pos2(left, track.top() + 3.0), vec2(long, 16.0));
        p.rect_filled(grip, CornerRadius::same(8), mix(Color32::from_rgb(0xB4, 0xB4, 0xB4), Color32::WHITE, x));
        if r.has_focus() {
            p.rect_stroke(track.expand(2.5), CornerRadius::same(13), Stroke::new(1.5, LAMP), StrokeKind::Outside);
        }
        cover(track);
        return r.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    let track = Rect::from_center_size(pos2(rect.right() - 27.0, rect.center().y), vec2(52.0, 21.0));
    let round = CornerRadius::same(10);
    p.rect_filled(track.translate(vec2(0.0, 1.0)), round, light(34));
    p.rect_filled(track, round, well());
    let grip = egui::lerp(track.left() + 10.5..=track.right() - 10.5, x);
    // The lit half is drawn whole and uncovered by the grip as it slides.
    let lit = p.with_clip_rect(Rect::from_min_max(track.min, pos2(grip, track.max.y)).intersect(p.clip_rect()));
    lit.rect_filled(track, round, LAMP);
    lit.rect_filled(Rect::from_min_max(track.min, pos2(track.max.x, track.center().y)), round, dark(26));
    lit.text(pos2(grip - 23.0, track.center().y), Align2::CENTER_CENTER, "On", legend(12.5), INK);
    let off = p.with_clip_rect(Rect::from_min_max(pos2(grip, track.min.y), track.max).intersect(p.clip_rect()));
    off.text(pos2(grip + 23.0, track.center().y), Align2::CENTER_CENTER, "Off", legend(12.5), FAINT);
    p.rect_stroke(track, round, Stroke::new(1.0, dark(120)), StrokeKind::Inside);
    let c = pos2(grip, track.center().y);
    p.circle_filled(c + vec2(0.0, 1.6), 10.8, dark(120));
    p.circle_filled(c, 10.5, shade(CAP, 0.1));
    dome(p, c, 9.6, shade(LEGEND, -0.08 - 0.16 * down), shade(LEGEND, -0.36 - 0.1 * down));
    if r.has_focus() {
        p.rect_stroke(track.expand(2.5), CornerRadius::same(12), Stroke::new(1.5, LAMP), StrokeKind::Outside);
    }
    cover(track);
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A turned metal cap, lighter at the top.
fn dome(p: &Painter, c: Pos2, r: f32, top: Color32, bottom: Color32) {
    let mut m = Mesh::default();
    m.colored_vertex(c, mix(top, bottom, 0.5));
    for i in 0..=32u32 {
        let a = i as f32 / 32.0 * TAU;
        m.colored_vertex(c + r * vec2(a.cos(), a.sin()), mix(top, bottom, 0.5 + 0.5 * a.sin()));
        if i > 0 {
            m.add_triangle(0, i, i + 1);
        }
    }
    p.add(Shape::mesh(m));
}

/// A small fader lying on its side. Double-click puts it back to `rest`.
pub fn slider(ui: &mut Ui, m: &mut Motion, width: f32, value: &mut f32, rest: f32, name: &str, color: Color32) -> Response {
    let (rect, mut r) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click_and_drag());
    let track = Rect::from_center_size(rect.center(), vec2(rect.width() - 12.0, 4.0));
    let before = *value;
    if r.double_clicked() {
        *value = rest;
    } else if (r.dragged() || r.clicked())
        && let Some(at) = r.interact_pointer_pos()
    {
        *value = ((at.x - track.left()) / track.width()).clamp(0.0, 1.0);
    }
    if r.has_focus() {
        let step = ui.input(|i| i.key_pressed(egui::Key::ArrowUp) as i32 - i.key_pressed(egui::Key::ArrowDown) as i32);
        *value = (*value + step as f32 * 0.05).clamp(0.0, 1.0);
    }
    if *value != before {
        r.mark_changed();
    }
    r.widget_info(|| WidgetInfo::slider(ui.is_enabled(), *value as f64, name));
    let x = m.to((r.id, "slider"), *value, Feel(60.0, 1.0)).clamp(0.0, 1.0);
    let p = ui.painter();
    let at = egui::lerp(track.x_range(), x);
    if flat() {
        p.rect_filled(track, 2, cap_face());
        p.rect_filled(track.with_max_x(at), 2, color.gamma_multiply(0.8));
        let grip = Rect::from_center_size(pos2(at, rect.center().y), vec2(7.0, 16.0));
        p.rect_filled(grip, 3, if r.hovered() || r.dragged() { Color32::WHITE } else { LEGEND });
        ring(p, &r, grip, 3);
        return r.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
    }
    p.rect_filled(track.translate(vec2(0.0, 1.0)), 2, light(26));
    p.rect_filled(track, 2, Color32::from_rgb(0x12, 0x13, 0x14));
    p.rect_filled(track.with_max_x(at), 2, color.gamma_multiply(0.8));
    let grip = Rect::from_center_size(pos2(at, rect.center().y), vec2(11.0, 18.0));
    p.add(egui::Shadow { offset: [0, 2], blur: 5, spread: 0, color: dark(130) }.as_shape(grip, CornerRadius::same(2)));
    p.rect_filled(grip, 2, shade(CAP, 0.25));
    gradient(p, grip.shrink(1.0), light(70), light(5));
    p.vline(at, grip.y_range().shrink(3.0), Stroke::new(1.4, color));
    ring(p, &r, grip, 2);
    r.on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
}
