//! An on-screen sign that Freefall runs: a translucent pill at the top of
//! every monitor that says what it does (working, listening, speaking,
//! acting, waiting for an answer). It is an override-redirect X11 window
//! (XWayland on Wayland), so it stays above other windows, and its input
//! shape is empty, so clicks go through it to the window below.
//!
//! The text uses a small built-in font (DejaVu Sans Bold, 14 px, printable
//! ASCII; glyphs.bin) so it needs no font library.

use freefall_client_core::session::{Indicator, Status};
use std::sync::mpsc::Sender;
#[cfg(target_os = "linux")]
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

/// Opacity of the pill and of its text, 0..=1.
const PILL_ALPHA: f32 = 0.38;
const TEXT_ALPHA: f32 = 0.85;
/// Pill height and its distance from the top of the monitor (below a top bar).
const PILL_H: usize = 28;
#[cfg(target_os = "linux")]
const TOP: i16 = 42;
const PAD_LEFT: usize = 30;
const PAD_RIGHT: usize = 16;
#[cfg(target_os = "linux")]
/// Re-raise the windows this often, in case something was stacked above.
const RAISE_EVERY: Duration = Duration::from_secs(2);

static GLYPHS: &[u8] = include_bytes!("glyphs.bin");

/// The pill color of each status (RGB).
pub fn color(status: Status) -> [u8; 3] {
    match status {
        Status::Working => [20, 110, 120],
        Status::Listening => [200, 30, 30],
        Status::Hearing => [235, 45, 45],
        Status::Speaking => [40, 90, 200],
        Status::Acting => [210, 120, 0],
        Status::Asking => [125, 60, 190],
    }
}

struct Glyph<'a> {
    advance: usize,
    width: usize,
    alpha: &'a [u8],
}

/// The built-in font: (line height, glyphs for 32..=126).
fn font() -> (usize, Vec<Glyph<'static>>) {
    let h = GLYPHS[0] as usize;
    let mut at = 2;
    let mut glyphs = Vec::with_capacity(95);
    for _ in 32..127 {
        let (advance, width) = (GLYPHS[at] as usize, GLYPHS[at + 1] as usize);
        at += 2;
        glyphs.push(Glyph {
            advance,
            width,
            alpha: &GLYPHS[at..at + width * h],
        });
        at += width * h;
    }
    (h, glyphs)
}

fn glyph_index(c: char) -> usize {
    match c as u32 {
        n @ 32..=126 => (n - 32) as usize,
        _ => ('?' as u32 - 32) as usize,
    }
}

/// The pill as premultiplied BGRA pixels (the byte order of a 32-bit ARGB
/// X visual on a little-endian machine): (width, height, pixels).
pub fn render(text: &str, rgb: [u8; 3]) -> (usize, usize, Vec<u8>) {
    let (fh, glyphs) = font();
    let text_w: usize = text.chars().map(|c| glyphs[glyph_index(c)].advance).sum();
    let (w, h) = (PAD_LEFT + text_w + PAD_RIGHT, PILL_H);
    let mut px = vec![0u8; w * h * 4];
    // Source-over of a premultiplied color with coverage `a` onto pixel i.
    let blend = |px: &mut [u8], i: usize, rgb: [u8; 3], a: f32| {
        if a <= 0.0 {
            return;
        }
        let src = [rgb[2], rgb[1], rgb[0]];
        for (d, s) in px[i..i + 3].iter_mut().zip(src) {
            *d = (s as f32 * a + *d as f32 * (1.0 - a)).round().min(255.0) as u8;
        }
        px[i + 3] = (255.0 * a + px[i + 3] as f32 * (1.0 - a)).round().min(255.0) as u8;
    };
    // Rounded ends, anti-aliased by distance to the pill's centre line.
    let r = h as f32 / 2.0;
    for y in 0..h {
        for x in 0..w {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let nearest = cx.clamp(r, w as f32 - r);
            let d = ((cx - nearest).powi(2) + (cy - r).powi(2)).sqrt();
            let cover = (r - d + 0.5).clamp(0.0, 1.0);
            blend(&mut px, (y * w + x) * 4, rgb, cover * PILL_ALPHA);
        }
    }
    // A dot on the left.
    let (dx, dy, dr) = (16.0f32, r, 5.0f32);
    for y in 0..h {
        for x in 0..PAD_LEFT.min(w) {
            let d = ((x as f32 + 0.5 - dx).powi(2) + (y as f32 + 0.5 - dy).powi(2)).sqrt();
            let cover = (dr - d + 0.5).clamp(0.0, 1.0);
            blend(&mut px, (y * w + x) * 4, [255, 255, 255], cover * TEXT_ALPHA);
        }
    }
    // The text, vertically centred.
    let top = (h - fh) / 2;
    let mut pen = PAD_LEFT;
    for c in text.chars() {
        let g = &glyphs[glyph_index(c)];
        for gy in 0..fh {
            for gx in 0..g.width {
                let x = pen + gx;
                if x >= w {
                    continue;
                }
                let a = g.alpha[gy * g.width + gx] as f32 / 255.0;
                blend(&mut px, ((top + gy) * w + x) * 4, [255, 255, 255], a * TEXT_ALPHA);
            }
        }
        pen += g.advance;
    }
    (w, h, px)
}

/// The indicator the session drives. The windows live on their own thread
/// and X connection, so drawing never holds up the session.
pub struct Overlay {
    tx: Sender<Option<Status>>,
    last: Option<Option<Status>>,
}

impl Overlay {
    /// None when there is no X display (or `FREEFALL_INDICATOR=off`): the
    /// run goes on without the sign.
    pub fn start() -> Option<Overlay> {
        if std::env::var("FREEFALL_INDICATOR").is_ok_and(|v| v == "off" || v == "0") {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            let screen = x::Screen::open().map_err(|e| eprintln!("indicator off: {e}")).ok()?;
            let (tx, rx) = channel();
            std::thread::Builder::new()
                .name("freefall-indicator".into())
                .spawn(move || run(screen, rx))
                .ok()?;
            Some(Overlay { tx, last: None })
        }
        #[cfg(not(target_os = "linux"))]
        None
    }
}

impl Indicator for Overlay {
    fn show(&mut self, status: Option<Status>) {
        if self.last != Some(status) {
            self.last = Some(status);
            let _ = self.tx.send(status);
        }
    }
}

impl Drop for Overlay {
    fn drop(&mut self) {
        let _ = self.tx.send(None);
    }
}

#[cfg(target_os = "linux")]
fn run(mut screen: x::Screen, rx: Receiver<Option<Status>>) {
    let mut status = None;
    let mut raised = Instant::now();
    loop {
        let changed = match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(s) => {
                status = s;
                true
            }
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => {
                let _ = screen.hide();
                return;
            }
        };
        let exposed = screen.exposed();
        let result = if changed || exposed {
            match status {
                Some(s) => screen.show(&render(s.text(), color(s))),
                None => screen.hide(),
            }
        } else if status.is_some() && raised.elapsed() >= RAISE_EVERY {
            raised = Instant::now();
            screen.raise()
        } else {
            Ok(())
        };
        if let Err(e) = result {
            eprintln!("indicator off: {e}");
            return;
        }
    }
}

#[cfg(target_os = "linux")]
mod x {
    use x11rb::connection::Connection;
    use x11rb::protocol::Event;
    use x11rb::protocol::randr::ConnectionExt as _;
    use x11rb::protocol::shape::{self, ConnectionExt as _};
    use x11rb::protocol::xproto::{
        ClipOrdering, ColormapAlloc, ConfigureWindowAux, ConnectionExt as _, CreateGCAux, CreateWindowAux, EventMask,
        ImageFormat, StackMode, VisualClass, WindowClass,
    };
    use x11rb::rust_connection::RustConnection;

    fn e(err: impl std::fmt::Display) -> String {
        format!("X11: {err}")
    }

    struct Win {
        id: u32,
        gc: u32,
        /// The monitor's x, y and width.
        x: i16,
        y: i16,
        width: u16,
        mapped: bool,
    }

    /// One pill window per monitor.
    pub struct Screen {
        conn: RustConnection,
        wins: Vec<Win>,
        image: Option<(usize, usize, Vec<u8>)>,
    }

    impl Screen {
        pub fn open() -> Result<Screen, String> {
            let (conn, n) = RustConnection::connect(None).map_err(e)?;
            let root = conn.setup().roots[n].root;
            let visual = conn.setup().roots[n]
                .allowed_depths
                .iter()
                .filter(|d| d.depth == 32)
                .flat_map(|d| d.visuals.iter())
                .find(|v| v.class == VisualClass::TRUE_COLOR)
                .map(|v| v.visual_id)
                .ok_or("no 32-bit visual (no compositor)")?;
            conn.shape_query_version()
                .map_err(e)?
                .reply()
                .map_err(|_| "no SHAPE extension")?;
            let cmap = conn.generate_id().map_err(e)?;
            conn.create_colormap(ColormapAlloc::NONE, cmap, root, visual)
                .map_err(e)?;
            let monitors = conn
                .randr_get_monitors(root, true)
                .map_err(e)?
                .reply()
                .map_err(e)?
                .monitors;
            let rects: Vec<(i16, i16, u16)> = if monitors.is_empty() {
                let s = &conn.setup().roots[n];
                vec![(0, 0, s.width_in_pixels)]
            } else {
                monitors.iter().map(|m| (m.x, m.y, m.width)).collect()
            };
            let mut wins = Vec::new();
            for (x, y, width) in rects {
                let id = conn.generate_id().map_err(e)?;
                let aux = CreateWindowAux::new()
                    .override_redirect(1)
                    .background_pixel(0)
                    .border_pixel(0)
                    .colormap(cmap)
                    .event_mask(EventMask::EXPOSURE);
                conn.create_window(
                    32,
                    id,
                    root,
                    x,
                    y + super::TOP,
                    1,
                    1,
                    0,
                    WindowClass::INPUT_OUTPUT,
                    visual,
                    &aux,
                )
                .map_err(e)?;
                // An empty input shape: every click goes to the window below.
                conn.shape_rectangles(shape::SO::SET, shape::SK::INPUT, ClipOrdering::UNSORTED, id, 0, 0, &[])
                    .map_err(e)?;
                let gc = conn.generate_id().map_err(e)?;
                conn.create_gc(gc, id, &CreateGCAux::new()).map_err(e)?;
                wins.push(Win {
                    id,
                    gc,
                    x,
                    y,
                    width,
                    mapped: false,
                });
            }
            conn.flush().map_err(e)?;
            Ok(Screen {
                conn,
                wins,
                image: None,
            })
        }

        /// Drain events; true when a window needs drawing again.
        pub fn exposed(&mut self) -> bool {
            let mut any = false;
            while let Ok(Some(ev)) = self.conn.poll_for_event() {
                if matches!(ev, Event::Expose(_)) {
                    any = true;
                }
            }
            any
        }

        pub fn show(&mut self, image: &(usize, usize, Vec<u8>)) -> Result<(), String> {
            let (w, h, px) = image;
            let (w16, h16) = (*w as u16, *h as u16);
            for win in &mut self.wins {
                let x = win.x as i32 + (win.width as i32 - *w as i32) / 2;
                let aux = ConfigureWindowAux::new()
                    .x(x)
                    .y(win.y as i32 + super::TOP as i32)
                    .width(w16 as u32)
                    .height(h16 as u32)
                    .stack_mode(StackMode::ABOVE);
                self.conn.configure_window(win.id, &aux).map_err(e)?;
                if !win.mapped {
                    self.conn.map_window(win.id).map_err(e)?;
                    win.mapped = true;
                }
                self.conn
                    .put_image(ImageFormat::Z_PIXMAP, win.id, win.gc, w16, h16, 0, 0, 0, 32, px)
                    .map_err(e)?;
            }
            self.image = Some(image.clone());
            self.conn.flush().map_err(e)
        }

        pub fn hide(&mut self) -> Result<(), String> {
            for win in &mut self.wins {
                if win.mapped {
                    self.conn.unmap_window(win.id).map_err(e)?;
                    win.mapped = false;
                }
            }
            self.image = None;
            self.conn.flush().map_err(e)
        }

        pub fn raise(&mut self) -> Result<(), String> {
            for win in self.wins.iter().filter(|w| w.mapped) {
                let aux = ConfigureWindowAux::new().stack_mode(StackMode::ABOVE);
                self.conn.configure_window(win.id, &aux).map_err(e)?;
            }
            self.conn.flush().map_err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_status_renders_a_translucent_pill_with_text() {
        for s in [
            Status::Working,
            Status::Listening,
            Status::Hearing,
            Status::Speaking,
            Status::Acting,
            Status::Asking,
        ] {
            let (w, h, px) = render(s.text(), color(s));
            assert_eq!(px.len(), w * h * 4);
            assert!(w > 150 && w < 400, "{w}");
            // Corners are see-through; the pill body is translucent, never opaque.
            assert_eq!(px[3], 0);
            let mid = ((h / 2) * w + w - PAD_RIGHT / 2) * 4;
            let a = px[mid + 3];
            assert!(a > 60 && a < 140, "{a}");
            // Premultiplied: no channel exceeds alpha.
            assert!(px.chunks(4).all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]));
            // Some text pixels are close to the text opacity.
            assert!(px.chunks(4).any(|p| p[3] > 200));
        }
    }

    #[test]
    fn the_font_covers_printable_ascii() {
        let (h, glyphs) = font();
        assert_eq!(h, GLYPHS[0] as usize);
        assert_eq!(glyphs.len(), 95);
        assert!(glyphs[glyph_index('W')].advance > glyphs[glyph_index('i')].advance);
        assert_eq!(glyph_index('é'), glyph_index('?'));
    }

    #[test]
    fn show_sends_only_changes() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut o = Overlay { tx, last: None };
        o.show(Some(Status::Listening));
        o.show(Some(Status::Listening));
        o.show(Some(Status::Speaking));
        o.show(None);
        drop(o);
        let got: Vec<_> = rx.try_iter().collect();
        assert_eq!(got, vec![Some(Status::Listening), Some(Status::Speaking), None, None]);
    }
}
