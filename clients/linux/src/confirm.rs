//! On-screen confirmation: when the brain's safety gate asks before an action
//! (sending, deleting, paying, credentials, Return in a text area), show a
//! dialog and send the user's answer, instead of denying every confirmation.
//!
//! The dialog is zenity (GTK, present on GNOME and most desktops). It is
//! started with an argument list (no shell), its text is plain (`--no-markup`,
//! so model-written text cannot format or link), and it is closed a few
//! seconds before the brain's countdown runs out, by this client's own clock:
//! zenity's `--timeout` starts late (when its window is drawn), so on its own
//! the answer could arrive after the brain stopped waiting. The dialog runs on
//! its own thread, so the session keeps answering the brain meanwhile. Anything but an explicit Allow is a denial:
//! Deny, closing the window, the timeout, zenity failing or missing.
//! FREEFALL_CONFIRM=deny turns the dialog off (every confirmation denied).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use freefall_client_core::session::ConfirmAsker;

const TITLE: &str = "Freefall: allow this action?";
/// Longest summary shown; the brain's summaries are one line.
const MAX_SUMMARY: usize = 600;
/// Seconds kept back from the brain's countdown, so the answer arrives in time.
const MARGIN_S: f64 = 5.0;
/// How often the open dialog is checked.
const POLL: Duration = Duration::from_millis(100);

/// The dialog asker for a real run, or None when confirmations stay denied
/// (FREEFALL_CONFIRM=deny, or no zenity on an absolute PATH entry).
pub fn asker() -> Option<ConfirmAsker> {
    if std::env::var("FREEFALL_CONFIRM").is_ok_and(|v| v.eq_ignore_ascii_case("deny")) {
        return None;
    }
    let Some(zenity) = find_in_path("zenity", &std::env::var("PATH").unwrap_or_default()) else {
        eprintln!("note: no zenity found, so every confirmation is denied (install zenity to be asked)");
        return None;
    };
    Some(Box::new(move |summary: &str, countdown_s: f64| {
        // On its own thread: the session keeps answering the brain (and its
        // keep-alive pings) while the dialog is open.
        let (tx, rx) = std::sync::mpsc::channel();
        let (zenity, summary) = (zenity.clone(), summary.to_string());
        std::thread::spawn(move || {
            let _ = tx.send(ask(&zenity, &summary, countdown_s));
        });
        rx
    }))
}

fn ask(zenity: &Path, summary: &str, countdown_s: f64) -> Option<bool> {
    let timeout = dialog_timeout(countdown_s);
    let deadline = Instant::now() + Duration::from_secs(timeout);
    let mut child = Command::new(zenity)
        .args(dialog_args(summary, timeout))
        // The AppImage's own libraries must not leak into the system's GTK.
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return approved(status.code()),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(POLL),
            // Out of time (or unable to tell): close the dialog, deny.
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Some(false);
            }
        }
    }
}

/// Seconds the dialog stays open: the brain's countdown less the margin.
fn dialog_timeout(countdown_s: f64) -> u64 {
    if countdown_s.is_finite() {
        (countdown_s - MARGIN_S).clamp(5.0, 300.0) as u64
    } else {
        30
    }
}

/// zenity's exit code: 0 Allow; 1 Deny or closed; 5 timed out; else failed.
fn approved(code: Option<i32>) -> Option<bool> {
    match code {
        Some(0) => Some(true),
        Some(1) | Some(5) => Some(false),
        _ => None,
    }
}

fn dialog_args(summary: &str, timeout: u64) -> Vec<String> {
    let text = format!(
        "Freefall wants to:\n\n{}\n\nAllow only if you asked for this. \
         If you do not answer, this closes after {timeout} seconds and counts as Deny.",
        plain(summary)
    );
    vec![
        "--question".into(),
        "--no-markup".into(),
        "--title".into(),
        TITLE.into(),
        "--text".into(),
        text,
        "--ok-label".into(),
        "Allow".into(),
        "--cancel-label".into(),
        "Deny".into(),
        "--default-cancel".into(),
        "--timeout".into(),
        timeout.to_string(),
        "--width".into(),
        "460".into(),
    ]
}

/// One readable paragraph: control and format characters dropped (no hidden
/// or reordered text), length capped.
fn plain(summary: &str) -> String {
    let cleaned: String = summary
        .chars()
        .map(|c| if c == '\n' || c == '\t' { ' ' } else { c })
        .filter(|c| !c.is_control() && !is_format(*c))
        .collect();
    let mut out: String = cleaned.trim().chars().take(MAX_SUMMARY).collect();
    if cleaned.trim().chars().count() > MAX_SUMMARY {
        out.push('…');
    }
    out
}

/// Bidirectional overrides and zero-width characters, which can make the
/// shown text differ from what runs.
fn is_format(c: char) -> bool {
    matches!(c, '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{FEFF}')
}

/// `name` in an absolute PATH entry (never empty, relative or current-folder entries).
pub(crate) fn find_in_path(name: &str, path: &str) -> Option<PathBuf> {
    path.split(':')
        .filter(|dir| dir.starts_with('/'))
        .map(|dir| Path::new(dir).join(name))
        .find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_explicit_allow_approves() {
        assert_eq!(approved(Some(0)), Some(true));
        assert_eq!(approved(Some(1)), Some(false));
        assert_eq!(approved(Some(5)), Some(false));
        assert_eq!(approved(Some(255)), None);
        assert_eq!(approved(None), None);
    }

    #[test]
    fn dialog_is_plain_text_deny_by_default_and_times_out() {
        let args = dialog_args("press return (send) <b>now</b>", 55);
        assert!(args.contains(&"--no-markup".to_string()));
        assert!(args.contains(&"--default-cancel".to_string()));
        let t = args.iter().position(|a| a == "--timeout").unwrap();
        assert_eq!(args[t + 1], "55");
        assert!(args.iter().any(|a| a.contains("press return (send) <b>now</b>")));
        assert!(
            args.iter()
                .any(|a| a.contains("closes after 55 seconds and counts as Deny"))
        );
    }

    #[test]
    fn dialog_closes_before_the_brain_stops_waiting() {
        assert_eq!(dialog_timeout(60.0), 55);
        assert_eq!(dialog_timeout(1.0), 5);
        assert_eq!(dialog_timeout(f64::NAN), 30);
        assert_eq!(dialog_timeout(10_000.0), 300);
    }

    #[test]
    fn summary_drops_hidden_characters_and_is_capped() {
        assert_eq!(plain("send\u{202E}gnp.exe\u{200B} now\n"), "sendgnp.exe now");
        assert_eq!(plain("a\tb\x07c"), "a bc");
        let long = "x".repeat(MAX_SUMMARY + 10);
        assert_eq!(plain(&long).chars().count(), MAX_SUMMARY + 1);
    }

    #[test]
    fn path_lookup_skips_relative_entries() {
        assert_eq!(find_in_path("sh", "relative:.:"), None);
        #[cfg(unix)]
        assert!(find_in_path("sh", "/bin:/usr/bin").is_some());
    }
}
