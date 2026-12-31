//! Which network, and how thorough: the choice in the top bar, and the welcome that
//! fetches the first network.

use std::sync::mpsc::channel;

use eframe::egui::{self, Align2, CornerRadius, Rect, Role, Sense, Stroke, StrokeKind, Ui, WidgetInfo, pos2, vec2};
use spillover_engine::{Machine, Model, Quality};
use spillover_models as models;

use crate::app::App;
use crate::motion::QUICK;
use crate::theme::*;
use crate::widgets::lamp_button;

/// Height of [`App::choices`].
pub const CHOICES: f32 = 172.0;

pub fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Rounded as coarsely as the guess is.
pub fn duration(seconds: f32) -> String {
    match seconds {
        s if s < 9.5 => format!("{} s", s.ceil().max(1.0)),
        s if s < 57.0 => format!("{} s", (s / 5.0).round() * 5.0),
        s if s < 90.0 => "1 min".into(),
        s if s < 3570.0 => format!("{} min", (s / 60.0).round()),
        s => format!("{:.1} hours", s / 3600.0),
    }
}

impl App {
    /// Finds out how fast this computer is, beside the window.
    pub fn measure(&mut self, ctx: &egui::Context) {
        let place = self.settings.place();
        if self.measuring.is_some() || self.machine.as_ref().is_some_and(|(p, _)| *p == place) || self.run.is_some() {
            return;
        }
        let (tell, hear) = channel();
        self.measuring = Some(hear);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let machine = Machine::measure(place.0, place.1.as_deref());
            let _ = tell.send((place, machine));
            ctx.request_repaint();
        });
    }

    /// Seconds of work on a song of three minutes, by what earlier songs took, or else
    /// by a guess from how fast this computer multiplies.
    fn expected(&self, model: Model, quality: Quality) -> Option<f32> {
        const SONG: f32 = 180.0;
        let known = self.settings.speeds.get(&self.settings.kind(model, quality)).map(|s| s * SONG);
        known.or_else(|| self.machine.as_ref().filter(|(p, _)| *p == self.settings.place()).map(|(_, m)| m.seconds(model, quality, SONG)))
    }

    /// The two networks side by side, and the qualities of the chosen one.
    pub fn choices(&mut self, ui: &mut Ui, width: f32) {
        self.measure(ui.ctx());
        let area = Rect::from_min_size(ui.cursor().min, vec2(width, CHOICES));
        ui.allocate_rect(area, Sense::hover());
        const GAP: f32 = 8.0;
        let card = vec2((width - GAP) / 2.0, 100.0);
        for (i, model) in Model::ALL.into_iter().enumerate() {
            let rect = Rect::from_min_size(area.min + vec2(i as f32 * (card.x + GAP), 0.0), card);
            let on = self.settings.model() == model;
            let (tag, about) = match model {
                Model::Small => ("recommended", "One network that knows all four stems. The right one for nearly every song."),
                Model::Large => ("slow", "Three big networks for difficult songs. Not always better."),
            };
            let quality = if on { self.settings.quality() } else { model.default_quality() };
            let r = ui.interact(rect, egui::Id::unique(("model", model.title(), ui.scope_id())), Sense::click());
            r.widget_info(|| WidgetInfo::selected(Role::RadioButton, ui.is_enabled(), on, format!("{}, {tag}", model.title())));
            let lit = self.motion.to((r.id, "lit"), on as u8 as f32, QUICK).clamp(0.0, 1.0);
            let hover = self.motion.to((r.id, "hover"), r.hovered() as u8 as f32, QUICK).clamp(0.0, 1.0);
            self.surface.well(ui.painter(), rect, 5);
            let p = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
            p.rect_filled(rect.shrink(1.0), 5, light((10.0 * hover) as u8));
            p.rect_filled(rect.shrink(1.0), 5, LAMP.gamma_multiply(0.10 * lit));
            p.rect_stroke(rect, 5, Stroke::new(1.5, LAMP.gamma_multiply(lit)), StrokeKind::Inside);
            if r.has_focus() {
                p.rect_stroke(rect.shrink(3.0), CornerRadius::same(4), Stroke::new(1.0, LEGEND), StrokeKind::Inside);
            }
            let inner = rect.shrink2(vec2(12.0, 9.0));
            let name = p.text(inner.left_top(), Align2::LEFT_TOP, model.title(), body(16.5), LEGEND);
            p.text(name.right_bottom() + vec2(7.0, -1.5), Align2::LEFT_BOTTOM, tag, body(12.5), mix(QUIET, LAMP, lit));
            let lacks = models::bytes(&self.lacks[i]);
            if lacks > 0 {
                p.text(inner.right_top() + vec2(0.0, 3.0), Align2::RIGHT_TOP, format!("{} to download", gigabytes(lacks)), legend(12.0), QUIET);
            }
            let words = p.layout(about.into(), body(12.5), QUIET, inner.width());
            p.galley(inner.left_top() + vec2(0.0, 25.0), words, QUIET);
            let time = match self.expected(model, quality) {
                Some(s) => format!("About {} for a 3 minute song", duration(s)),
                None if self.measuring.is_some() => "Timing this computer…".into(),
                None => "Timed once this song is done".into(),
            };
            p.text(inner.left_bottom(), Align2::LEFT_BOTTOM, time, body(12.5), LEGEND);
            if r.clicked() {
                self.choose_model(model);
            }
            r.on_hover_cursor(egui::CursorIcon::PointingHand);
        }

        let model = self.settings.model();
        let all = model.qualities();
        let row = Rect::from_min_size(area.min + vec2(0.0, 110.0), vec2(width, 28.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let (label, _) = ui.allocate_exact_size(vec2(52.0, 28.0), Sense::hover());
            ui.painter().text(label.left_center(), Align2::LEFT_CENTER, "Quality", body(13.0), LEGEND);
            let wide = (width - 58.0 - 6.0 * (all.len() - 1) as f32) / all.len() as f32;
            for q in all {
                let name = match q {
                    Quality::Medium => "Medium",
                    Quality::High => "High",
                    Quality::Highest => "Highest",
                };
                if lamp_button(ui, &mut self.motion, vec2(wide, 28.0), name, self.settings.quality() == *q, LAMP).clicked() {
                    self.settings.quality = (*q != model.default_quality()).then(|| Quality::ALL.iter().position(|a| a == q).unwrap_or(0));
                }
            }
        });
        let help = match (self.settings.quality(), model) {
            (Quality::Highest, Model::Small) => "Every moment is heard four times. Twice the work, for a little more.",
            (_, Model::Small) => "Every moment is heard twice.",
            (Quality::Medium, _) => "Every moment is heard twice, in a single pass.",
            (Quality::High, _) => "Every moment is heard twice, and gone over three times.",
            (Quality::Highest, _) => "Every moment is heard four times, and gone over three times.",
        };
        ui.painter().text(pos2(row.left() + 58.0, row.bottom() + 15.0), Align2::LEFT_CENTER, help, body(12.5), QUIET);
    }

    /// The first thing anyone sees: there is no network on this computer yet.
    pub fn welcome(&mut self, ui: &mut Ui, room: Rect) {
        let size = vec2(room.width().min(680.0), 316.0);
        let rect = Rect::from_center_size(pos2(room.center().x, room.top() + size.y / 2.0 + ((room.height() - size.y) / 2.0).max(0.0)), size);
        if !flat() {
            ui.painter().add(egui::Shadow { offset: [0, 6], blur: 22, spread: 0, color: dark(120) }.as_shape(rect, CornerRadius::same(7)));
        }
        ui.painter().rect_filled(rect, 7, ui.visuals().window_fill);
        ui.painter().rect_stroke(rect, 7, ui.visuals().window_stroke, StrokeKind::Inside);
        let inner = rect.shrink2(vec2(20.0, 16.0));
        let p = ui.painter();
        p.text(inner.left_top(), Align2::LEFT_TOP, "First, pick a network", body(19.0), LEGEND);
        let intro = "It is downloaded once and then runs on this computer. Your songs never leave it. You can switch at any time.";
        p.galley(inner.left_top() + vec2(0.0, 27.0), p.layout(intro.into(), body(13.0), QUIET, inner.width()), QUIET);
        let choices = Rect::from_min_size(inner.left_top() + vec2(0.0, 54.0), vec2(inner.width(), CHOICES));
        let busy = self.download.is_some();
        ui.scope_builder(egui::UiBuilder::new().max_rect(choices), |ui| {
            if busy {
                ui.disable();
            }
            self.choices(ui, inner.width());
        });
        let foot = Rect::from_min_max(pos2(inner.left(), inner.bottom() - 36.0), inner.max);
        let button = Rect::from_min_max(pos2(foot.right() - 170.0, foot.top()), foot.max);
        if busy {
            self.progress(ui, foot.with_max_x(button.left() - 16.0));
            if self.button_at(ui, button, "Cancel", false) {
                self.download = None;
            }
            return;
        }
        let device = match &self.machine {
            Some((_, m)) if m.gpu => format!("Runs on your {}", m.name),
            Some((_, m)) => format!("Runs on your processor ({}), as there is no GPU to use", m.name),
            None => String::new(),
        };
        let (words, color) = self.unfetched.clone().map_or((device, QUIET), |e| (e, LEGEND));
        let mut job = egui::text::LayoutJob::simple(words, body(12.5), color, button.left() - 12.0 - foot.left());
        job.wrap.max_rows = 2;
        let words = ui.painter().layout_job(job);
        ui.painter().galley(foot.left_center() - vec2(0.0, words.size().y / 2.0), words, color);
        let size = gigabytes(models::bytes(&self.missing));
        if self.button_at(ui, button, &format!("Download {size}"), true) {
            self.fetch_model(ui.ctx());
        }
    }

    /// How far the download is, in words over a bar.
    pub fn progress(&self, ui: &Ui, rect: Rect) {
        let Some((d, since, first)) = &self.download else { return };
        let (have, total) = (d.have(), d.total.max(1));
        let spent = since.elapsed().as_secs_f32();
        let rate = have.saturating_sub(*first) as f32 / spent.max(0.1);
        let waits = d.waits();
        let waiting = waits.is_some();
        let words = if let Some(w) = waits {
            w
        } else if have >= total {
            "Checking that all of it arrived".into()
        } else if spent < 2.0 || rate < 1000.0 {
            format!("{} of {}", gigabytes(have), gigabytes(total))
        } else {
            format!("{} of {}, {} left", gigabytes(have), gigabytes(total), duration((total - have) as f32 / rate))
        };
        let p = ui.painter();
        p.text(rect.left_top() + vec2(0.0, 8.0), Align2::LEFT_CENTER, words, body(13.0), LEGEND);
        if !waiting {
            p.text(rect.right_top() + vec2(0.0, 8.0), Align2::RIGHT_CENTER, "Songs can be dropped in already", body(12.5), QUIET);
        }
        let bar = Rect::from_min_max(pos2(rect.left(), rect.bottom() - 11.0), pos2(rect.right(), rect.bottom() - 4.0));
        p.rect_filled(bar, 3, if flat() { cap_face() } else { WELL });
        p.rect_filled(bar.with_max_x(egui::lerp(bar.x_range(), have as f32 / total as f32)), 3, LAMP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_are_round() {
        let all = [(0.3, "1 s"), (8.2, "9 s"), (13.9, "15 s"), (56.0, "55 s"), (80.0, "1 min"), (200.0, "3 min"), (9000.0, "2.5 hours")];
        for (s, text) in all {
            assert_eq!(duration(s), text);
        }
    }
}
