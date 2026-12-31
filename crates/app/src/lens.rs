//! The matrix of lamps that shows what the network hears and thinks.
//!
//! Every lamp is one moment and one pitch of the eight seconds being worked on. Its
//! brightness is how loud the song is there; its colour is who the network, at the
//! layer it has reached, believes is playing. Undecided lamps are grey.
//!
//! What it showed is kept. When the song plays, the lamps of the moment light up.

use eframe::egui::{self, Color32, ColorImage, Mesh, Painter, Rect, Shape, TextureHandle, TextureOptions, TextureWrapMode, epaint::Vertex, pos2, vec2};
use spillover_engine::{Look, Stem};

use crate::theme::*;

pub const TIMES: usize = Look::TIMES;
pub const PITCHES: usize = Look::PITCHES;
/// Columns kept: those on show, and as many that have scrolled out on the left.
const KEPT: usize = 2 * TIMES;
/// Columns that keep glowing after they were played.
const TRAIL: f32 = 18.0;
const UNDECIDED: Color32 = Color32::from_rgb(0xA6, 0xA8, 0xA0);

#[derive(Clone, Copy, Default)]
struct Lamp {
    /// How loud the song is here, 0..=1.
    glow: f32,
    /// Who plays it. What is missing to 1 is undecided.
    shares: [f32; 4],
}

impl Lamp {
    fn winner(&self) -> usize {
        (0..4).max_by(|a, b| self.shares[*a].total_cmp(&self.shares[*b])).unwrap_or(3)
    }

    /// What a lamp shows when `part` of what lies under it is `next`. The brighter one
    /// has more say in the colour.
    fn towards(&self, next: &Self, part: f32) -> Self {
        let (a, b) = (self.glow * (1.0 - part), next.glow * part);
        let glow = a + b;
        let share = b / glow.max(1e-6);
        Self { glow, shares: std::array::from_fn(|s| self.shares[s] + (next.shares[s] - self.shares[s]) * share) }
    }
}

/// Something bright that left the matrix for the lane of its stem.
pub struct Spark {
    /// Column and row it left from.
    pub time: f32,
    pub pitch: f32,
    pub stem: usize,
    pub glow: f32,
}

/// All lamps of a finished song: glow and shares in 255ths, columns one after the other.
#[derive(Default, Clone)]
pub struct Film(Vec<[u8; 5]>);

impl Film {
    fn put(&mut self, column: usize, lamps: &[Lamp]) {
        let at = column * PITCHES;
        if self.0.len() < at + lamps.len() {
            self.0.resize(at + lamps.len(), [0; 5]);
        }
        let byte = |v: f32| (v * 255.0) as u8;
        for (to, l) in self.0[at..].iter_mut().zip(lamps) {
            *to = [byte(l.glow), byte(l.shares[0]), byte(l.shares[1]), byte(l.shares[2]), byte(l.shares[3])];
        }
    }

    fn column(&self, column: i64) -> impl Iterator<Item = Lamp> {
        let at = usize::try_from(column).map_or(usize::MAX, |c| c.saturating_mul(PITCHES));
        let lamps = self.0.get(at..at.saturating_add(PITCHES)).unwrap_or_default();
        lamps.iter().map(|b| {
            let [glow, shares @ ..] = b.map(|v| v as f32 / 255.0);
            Lamp { glow, shares }
        })
    }

    pub fn columns(&self) -> usize {
        self.0.len() / PITCHES
    }
}

pub struct Lens {
    /// [column][row from the bottom]
    now: Vec<Lamp>,
    shown: Vec<Lamp>,
    /// What the chunk before made of the same moments, if it reached them.
    before: Vec<[f32; 4]>,
    /// What each network of the large model has claimed so far.
    claims: [Option<Vec<f32>>; 4],
    /// Columns still to scroll by.
    scroll: f32,
    /// How sure the network is, 0..=1.
    pub sure: f32,
    /// A finished song passing by, from this part of a column on, 0..1.
    again: Vec<Lamp>,
    past: f32,
    /// For the metal look and the flat one, which can both be on show.
    texture: [TextureHandle; 2],
    mask: [Option<([usize; 2], TextureHandle)>; 2],
}

impl Lens {
    pub fn new(ctx: &egui::Context) -> Self {
        let nearest = TextureOptions::NEAREST;
        Self {
            now: vec![Lamp::default(); KEPT * PITCHES],
            shown: vec![Lamp::default(); KEPT * PITCHES],
            before: vec![[0.0; 4]; TIMES * PITCHES],
            claims: Default::default(),
            scroll: 0.0,
            sure: 0.0,
            again: vec![Lamp::default(); (TIMES + 1) * PITCHES],
            past: 0.0,
            texture: std::array::from_fn(|_| ctx.load_texture("lens", ColorImage::filled([TIMES, PITCHES], WELL), nearest)),
            mask: [None, None],
        }
    }

    pub fn clear(&mut self) {
        self.now.fill(Lamp::default());
        self.before.fill([0.0; 4]);
        self.claims = Default::default();
        self.sure = 0.0;
    }

    /// Lights the matrix with big letters.
    pub fn write(&mut self, text: &str, color: impl Fn(usize) -> usize) {
        self.clear();
        let size = 3;
        let width = text.len() * 6 * size - size;
        let left = TIMES.saturating_sub(width) / 2;
        let bottom = (PITCHES - 7 * size) / 2;
        for (i, letter) in text.chars().enumerate() {
            for (row, bits) in glyph(letter).iter().enumerate() {
                for column in (0..5).filter(|c| bits >> (4 - c) & 1 == 1) {
                    for (dx, dy) in (0..size * size).map(|k| (k % size, k / size)) {
                        let x = left + (i * 6 + column) * size + dx;
                        let y = bottom + (6 - row) * size + dy;
                        if x < TIMES {
                            let mut shares = [0.0; 4];
                            shares[color(i)] = 1.0;
                            self.now[(TIMES + x) * PITCHES + y] = Lamp { glow: 0.9, shares };
                        }
                    }
                }
            }
        }
    }

    /// Another chunk, `columns` further on in the song.
    pub fn advance(&mut self, columns: usize) {
        let columns = columns.min(TIMES);
        for lamps in [&mut self.now, &mut self.shown] {
            lamps.copy_within(columns * PITCHES.., 0);
            lamps[(KEPT - columns) * PITCHES..].fill(Lamp::default());
        }
        for (before, lamp) in self.before.iter_mut().zip(&self.now[TIMES * PITCHES..]) {
            *before = lamp.shares;
        }
        self.scroll += columns as f32;
        self.claims = Default::default();
    }

    /// The song's own energy: which lamps are lit. Moments new to
    /// the networks are undecided.
    pub fn hear(&mut self, mix: &Look) {
        let db = |e: f32| 10.0 * e.max(1e-12).log10();
        let loudest = mix.energy.iter().fold(1e-9f32, |m, e| m.max(*e));
        let mut rows = [1e-9f32; PITCHES];
        for (i, e) in mix.energy.iter().enumerate() {
            rows[i % PITCHES] = rows[i % PITCHES].max(*e);
        }
        for (i, e) in mix.energy.iter().enumerate() {
            // High notes carry far less energy than they sound like: judge each row half by itself.
            let top = 0.5 * (db(loudest) + db(rows[i % PITCHES]));
            let glow = ((db(*e) - top + 38.0) / 38.0).clamp(0.0, 1.0);
            // Next to nothing in the whole chunk is silence, not music.
            let glow = if db(loudest) < -30.0 { 0.0 } else { glow };
            self.now[TIMES * PITCHES + i] = Lamp { glow: glow.powf(1.4), shares: self.before[i] };
        }
    }

    /// The network's current opinion, `done` of the way through the chunk. At the end
    /// nothing stays undecided. Moments that two chunks cover come out as the average
    /// of both, so an earlier opinion on them counts here as well. The chunk starts `early`
    /// columns before the matrix does.
    pub fn think(&mut self, looks: &[Look], done: f32, early: usize) {
        let early = early.min(TIMES) * PITCHES;
        let last = done >= 1.0;
        let place = |s: Stem| Stem::ALL.iter().position(|a| *a == s).unwrap_or(3);
        let sum = |i: usize| looks.iter().map(|l| l.energy[i]).sum::<f32>().max(1e-12);
        let even = 1.0 / looks.len() as f32;
        let (mut sure, mut weight) = (0.0, 0.0);
        for i in early..TIMES * PITCHES {
            let top = looks.iter().map(|l| l.energy[i]).fold(0.0, f32::max) / sum(i);
            sure += (top - even) / (1.0 - even) * sum(i).sqrt();
            weight += sum(i).sqrt();
        }
        self.sure = if weight > 0.0 { sure / weight } else { 0.0 };
        for look in looks {
            if let Some(stem) = look.stem {
                self.claims[place(stem)] = Some(look.energy.iter().enumerate().map(|(i, e)| e / sum(i)).collect());
            }
        }
        let rest = looks.iter().any(|l| l.stem.is_none());
        for (i, lamp) in self.now[TIMES * PITCHES..(2 * TIMES * PITCHES) - early].iter_mut().enumerate() {
            let mut shares = self.claims.each_ref().map(|c| c.as_ref().map_or(0.0, |c| c[i + early]));
            let claimed: f32 = shares.iter().sum();
            if claimed > 1.0 {
                shares.iter_mut().for_each(|s| *s /= claimed);
            } else if rest && last {
                shares[3] = 1.0 - claimed;
            }
            let before = self.before[i];
            let known = before.iter().sum::<f32>() > 0.0;
            lamp.shares = if known { std::array::from_fn(|s| (before[s] + shares[s] * done) / (1.0 + done)) } else { shares };
        }
    }

    /// Shows `film` from its column `left` on. While it plays, what sounds at column `at`
    /// lights up. Stems nobody hears are dim.
    pub fn replay(&mut self, film: &Film, left: f32, at: f32, playing: f32, audible: [bool; 4]) {
        self.again.fill(Lamp::default());
        self.past = left - left.floor();
        let left = left.floor() as i64;
        for (i, lamps) in self.again.chunks_mut(PITCHES).enumerate() {
            let column = left + i as i64;
            let behind = at - column as f32;
            let fresh = if (0.0..TRAIL).contains(&behind) { (1.0 - behind / TRAIL).powi(2) } else { 0.0 };
            let light = 1.0 + playing * (0.8 * fresh - 0.35);
            for (to, mut lamp) in lamps.iter_mut().zip(film.column(column)) {
                lamp.glow = (lamp.glow * light).min(1.25);
                if !audible[lamp.winner()] {
                    lamp.glow *= 0.07;
                }
                *to = lamp;
            }
        }
    }

    /// Columns the picture still has to glide. A fast GPU is done with it before it arrives.
    pub fn away(&self) -> f32 {
        self.scroll
    }

    /// Empties the lamps in `columns`. They go to `film`, from its column `to` on, and as
    /// sparks to whoever asked. Who played them is remembered for the next chunk.
    pub fn spill(&mut self, columns: std::ops::Range<usize>, most: usize, film: &mut Film, to: usize) -> Vec<Spark> {
        let mut sparks = Vec::new();
        let columns = columns.start..columns.end.min(TIMES);
        if !columns.is_empty() {
            film.put(to, &self.now[(TIMES + columns.start) * PITCHES..(TIMES + columns.end) * PITCHES]);
        }
        for column in columns {
            for row in 0..PITCHES {
                let i = (TIMES + column) * PITCHES + row;
                let lamp = self.now[i];
                self.now[i].glow = 0.0;
                self.shown[i].glow = 0.0;
                if lamp.glow > 0.12 {
                    sparks.push(Spark { time: column as f32, pitch: row as f32, stem: lamp.winner(), glow: lamp.glow });
                }
            }
        }
        // An even choice, if there are too many to draw.
        let step = sparks.len().div_ceil(most.max(1)).max(1);
        let mut i = 0;
        sparks.retain(|_| {
            i += 1;
            i % step == 0
        });
        sparks
    }

    /// Moves every lamp towards where it should be. Says whether any still moves.
    pub fn step(&mut self, dt: f32, still: bool) -> bool {
        let blend = if still { 1.0 } else { 1.0 - (-dt * 16.0).exp() };
        let mut moving = 0f32;
        for (shown, now) in self.shown.iter_mut().zip(&self.now) {
            let d = now.glow - shown.glow;
            moving = moving.max(d.abs());
            shown.glow += d * blend;
            for (s, n) in shown.shares.iter_mut().zip(now.shares) {
                moving = moving.max((n - *s).abs() * now.glow);
                *s += (n - *s) * blend;
            }
        }
        self.scroll *= if still { 0.0 } else { (-dt * 9.0).exp() };
        // Too little to see.
        if self.scroll < 0.01 {
            self.scroll = 0.0;
        }
        moving > 0.004 || self.scroll > 0.0
    }

    /// The largest matrix of whole-pixel lamps that fits into `space`. They are round if
    /// there is room, and up to twice as wide as high if not.
    pub fn fit(space: Rect, scale: f32) -> Rect {
        let most = |room: f32, count: usize| (room * scale / count as f32).floor().max(1.0);
        let (wide, high) = (most(space.width(), TIMES), most(space.height(), PITCHES));
        let (wide, high) = (wide.min(2.0 * high), high.min(wide));
        let size = vec2(TIMES as f32 * wide, PITCHES as f32 * high) / scale;
        let corner = pos2(space.center().x - size.x / 2.0, space.top());
        Rect::from_min_size(((corner.to_vec2() * scale).round() / scale).to_pos2(), size)
    }

    /// `again` shows what [`Self::replay`] put up.
    pub fn draw(&mut self, p: &Painter, rect: Rect, strength: f32, again: bool) {
        // The picture glides behind the lamps, which show what lies under them.
        let (picture, start) = if again { (&self.again, self.past) } else { (&self.shown, TIMES as f32 - self.scroll.min(TIMES as f32)) };
        let (first, part) = (start as usize, start.fract());
        let look = flat() as usize;
        let mut pixels = Vec::with_capacity(TIMES * PITCHES);
        for row in (0..PITCHES).rev() {
            for column in 0..TIMES {
                let i = (first + column) * PITCHES + row;
                pixels.push(if part > 0.0 { color(&picture[i].towards(&picture[i + PITCHES], part), strength) } else { color(&picture[i], strength) });
            }
        }
        self.texture[look].set(ColorImage::new([TIMES, PITCHES], pixels), TextureOptions::NEAREST);
        let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        p.image(self.texture[look].id(), rect, whole, Color32::WHITE);

        // A sheet with a round hole per lamp lies on top.
        let pixels = |size: f32, count: usize| (size / count as f32 * p.pixels_per_point()).round().max(1.0) as usize;
        let cell = [pixels(rect.width(), TIMES), pixels(rect.height(), PITCHES)];
        if self.mask[look].as_ref().is_none_or(|(c, _)| *c != cell) {
            let options = TextureOptions { wrap_mode: TextureWrapMode::Repeat, ..TextureOptions::NEAREST };
            self.mask[look] = Some((cell, p.ctx().load_texture("lens-mask", hole(cell), options)));
        }
        if let Some((_, mask)) = &self.mask[look] {
            let mut m = Mesh::with_texture(mask.id());
            for (pos, uv) in [(rect.left_top(), (0, 0)), (rect.right_top(), (TIMES, 0)), (rect.right_bottom(), (TIMES, PITCHES)), (rect.left_bottom(), (0, PITCHES))] {
                m.vertices.push(Vertex { pos, uv: pos2(uv.0 as f32, uv.1 as f32), color: Color32::WHITE });
            }
            m.indices = vec![0, 1, 2, 0, 2, 3];
            p.add(Shape::mesh(m));
        }
    }
}

/// One lamp's cell: clear in the middle, the well's colour in the corners.
fn hole([wide, high]: [usize; 2]) -> ColorImage {
    let middle = vec2(wide as f32, high as f32) / 2.0;
    let r = middle.min_elem();
    let pixels = (0..wide * high)
        .map(|i| {
            // Distance from the line between the centres of the two round ends.
            let d = (vec2((i % wide) as f32 + 0.5, (i / wide) as f32 + 0.5) - middle).abs();
            let d = vec2((d.x - (middle.x - r)).max(0.0), d.y).length();
            let cover = if high < 3 { if wide > 3 && (i % wide == 0) { 0.6 } else { 0.0 } } else { (d - (r - 0.55)).clamp(0.0, 1.0) };
            if flat() { Color32::BLACK } else { LAMP_BED }.gamma_multiply(cover)
        })
        .collect();
    ColorImage::new([wide, high], pixels)
}

const LAMP_BED: Color32 = Color32::from_rgb(0x17, 0x19, 0x1A);

fn color(lamp: &Lamp, strength: f32) -> Color32 {
    let top = lamp.shares.iter().fold(0f32, |a, b| a.max(*b));
    let off = if flat() { Color32::from_rgb(0x12, 0x12, 0x12) } else { Color32::from_rgb(0x20, 0x23, 0x24) };
    let glow = lamp.glow * strength;
    if glow < 0.01 {
        return off;
    }
    // Squares let the leader set the tone, so close calls look mixed but not muddy.
    let (mut rgb, mut sum) = ([0f32; 3], 1e-6);
    for (share, c) in lamp.shares.iter().zip(STEMS) {
        let w = share * share;
        sum += w;
        for (out, v) in rgb.iter_mut().zip([c.r(), c.g(), c.b()]) {
            *out += w * v as f32;
        }
    }
    let hue = Color32::from_rgb((rgb[0] / sum) as u8, (rgb[1] / sum) as u8, (rgb[2] / sum) as u8);
    let t = ((top - 0.28) / 0.4).clamp(0.0, 1.0);
    let sure = t * t * (3.0 - 2.0 * t);
    let lit = mix(shade(UNDECIDED, -0.25), hue, sure);
    let lit = if glow > 0.75 { shade(lit, (glow - 0.75) * 0.9) } else { lit };
    mix(off, lit, 0.08 + 0.92 * glow)
}

/// Five by seven, the top row first.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn even(stem: Option<Stem>, energy: f32) -> Look {
        Look { stem, energy: vec![energy; TIMES * PITCHES] }
    }

    #[test]
    fn colours_follow_the_network_and_sparks_land_with_the_winner() {
        let mut lens = Lens::new(&egui::Context::default());
        lens.hear(&even(None, 1.0));
        // One network that knows every stem.
        lens.think(&[even(Some(Stem::Drums), 0.1), even(Some(Stem::Bass), 0.7), even(Some(Stem::Other), 0.1), even(Some(Stem::Vocals), 0.1)], 1.0, 0);
        assert!((lens.sure - 0.6).abs() < 1e-3);
        let mut film = Film::default();
        let sparks = lens.spill(0..100, 500, &mut film, 30);
        assert!(sparks.len() <= 500 && sparks.len() > 200 && sparks.iter().all(|s| s.stem == 2));
        // They are gone from the matrix, and kept in the film.
        let glow = |c: i64| film.column(c).map(|l| l.glow).sum::<f32>();
        assert!(glow(29) == 0.0 && glow(130) == 0.0 && glow(-1) == 0.0 && film.columns() == 130);
        assert!(glow(30) > 0.0 && film.column(129).all(|l| l.winner() == 2));
        lens.replay(&film, 20.0, 40.5, 1.0, [true; 4]);
        let seen = |lens: &Lens, c: usize| lens.again[(c - 20) * PITCHES].glow;
        assert!(seen(&lens, 40) > seen(&lens, 35) && seen(&lens, 35) > seen(&lens, 60) && seen(&lens, 60) > 0.2 && seen(&lens, 29) == 0.0);
        lens.replay(&film, 20.0, 40.5, 1.0, [true, true, false, true]);
        assert!(seen(&lens, 60) < 0.1);
        assert!(lens.spill(0..100, 500, &mut Film::default(), 0).is_empty());

        // One network per stem: the rest is only decided at the very end.
        lens.advance(100);
        lens.hear(&even(None, 1.0));
        lens.think(&[even(Some(Stem::Vocals), 0.1), even(None, 0.9)], 0.5, 0);
        // The first half has been heard before, as bass, and that still counts.
        let heard = lens.now[TIMES * PITCHES].shares;
        assert!((heard[2] - 0.7 / 1.5).abs() < 1e-3 && (heard[0] - 0.15 / 1.5).abs() < 1e-3, "{heard:?}");
        let new = (TIMES + 150) * PITCHES;
        assert_eq!(lens.now[new].shares, [0.1, 0.0, 0.0, 0.0]);
        lens.think(&[even(Some(Stem::Drums), 0.1), even(None, 0.9)], 0.5, 0);
        lens.think(&[even(Some(Stem::Bass), 0.1), even(None, 0.9)], 1.0, 0);
        let rest = lens.spill(150..151, 50, &mut film, 0);
        assert!(!rest.is_empty() && rest.iter().all(|s| s.stem == 3));

        // A chunk that starts before the song only knows the first moments on show.
        lens.clear();
        lens.hear(&even(None, 1.0));
        lens.think(&[even(Some(Stem::Drums), 1.0)], 1.0, 150);
        let known = |lens: &Lens| (0..TIMES).filter(|c| lens.now[(TIMES + c) * PITCHES].shares[1] == 1.0).count();
        assert!(known(&lens) == 50 && lens.now[(TIMES + 49) * PITCHES].shares[1] == 1.0);
        // The next one leaves the matrix where it is.
        lens.advance(0);
        lens.hear(&even(None, 1.0));
        assert_eq!(known(&lens), 50);
        lens.think(&[even(Some(Stem::Drums), 1.0)], 1.0, 100);
        assert_eq!(known(&lens), 100);
    }

    #[test]
    fn the_matrix_comes_to_rest() {
        let mut lens = Lens::new(&egui::Context::default());
        lens.write("DROP A SONG", |i| i % 4);
        lens.advance(100);
        // It slows down without a last jump.
        let mut last = lens.scroll;
        let frames = (0..600).find(|_| {
            let moves = lens.step(0.016, false);
            let step = std::mem::replace(&mut last, lens.scroll) - lens.scroll;
            assert!(step >= 0.0 && (lens.scroll > 1.0 || step < 0.2));
            !moves
        });
        assert!(frames.is_some_and(|f| f > 5));
        assert!(!lens.step(0.016, true));
    }
}
