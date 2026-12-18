//! Live mode audio through PipeWire's own tools: `pw-record` captures the
//! default microphone and `pw-play` plays the agent's voice, both as raw
//! PCM16 24 kHz mono over a pipe (no audio libraries linked in).
//!
//! Nothing blocks the session loop: a reader thread collects microphone
//! chunks (the oldest are dropped if the session falls behind), and a writer
//! thread feeds the player. `stop_playback` drops queued and playing speech
//! by ending the player; the next reply starts a new one. The microphone is
//! opened when the live run starts and closed when it ends (Drop).

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex};

use freefall_client_core::session::AudioIo;

use crate::confirm::find_in_path;

const RATE: &str = "24000";
/// 100 ms of PCM16 24 kHz mono.
const CHUNK: usize = 4800;
/// Microphone chunks kept while the session is busy (10 s).
const MIC_BACKLOG: usize = 100;

pub struct PwAudio {
    mic: Child,
    mic_rx: Receiver<Vec<u8>>,
    play_tx: Sender<(u64, Vec<u8>)>,
    generation: Arc<AtomicU64>,
    player: Arc<Mutex<Option<Child>>>,
}

fn pw(tool: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(tool);
    // --raw: without it pw-play guesses a file format from stdin (and fails),
    // and pw-record writes a file header before the samples.
    c.args(["--raw", "--rate", RATE, "--channels", "1", "--format", "s16"])
        .args(args)
        .arg("-")
        // The AppImage's own libraries must not leak into the system's PipeWire.
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .stderr(Stdio::null());
    c
}

impl PwAudio {
    /// Start the microphone. Fails when pw-record or pw-play is missing or
    /// the microphone cannot be opened.
    pub fn start() -> Result<PwAudio, String> {
        let path = std::env::var("PATH").unwrap_or_default();
        let find = |name: &str| {
            find_in_path(name, &path).ok_or(format!("{name} not found (install pipewire-bin for Live mode)"))
        };
        let (record, play) = (find("pw-record")?, find("pw-play")?);
        let mut mic = pw(&record, &["--media-role", "Communication"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start pw-record: {e}"))?;
        let mut out = mic.stdout.take().ok_or("pw-record has no output")?;
        let (mic_tx, mic_rx) = sync_channel::<Vec<u8>>(MIC_BACKLOG);
        std::thread::spawn(move || read_mic(&mut out, &mic_tx));

        let (play_tx, play_rx) = channel::<(u64, Vec<u8>)>();
        let generation = Arc::new(AtomicU64::new(0));
        let player: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let (g, p) = (generation.clone(), player.clone());
        std::thread::spawn(move || write_player(&play, &play_rx, &g, &p));
        Ok(PwAudio {
            mic,
            mic_rx,
            play_tx,
            generation,
            player,
        })
    }
}

fn read_mic(out: &mut impl Read, tx: &SyncSender<Vec<u8>>) {
    let mut buf = vec![0u8; CHUNK];
    loop {
        match out.read_exact(&mut buf) {
            Ok(()) => {
                // Full: the session is behind; this chunk is dropped.
                let _ = tx.try_send(buf.clone());
            }
            Err(_) => return, // pw-record ended
        }
    }
}

/// Feed the player in order; speech from before the last stop is skipped.
fn write_player(tool: &Path, rx: &Receiver<(u64, Vec<u8>)>, generation: &AtomicU64, player: &Mutex<Option<Child>>) {
    let mut stdin: Option<(u64, ChildStdin)> = None;
    while let Ok((g, pcm)) = rx.recv() {
        if g != generation.load(Ordering::SeqCst) {
            continue;
        }
        if stdin.as_ref().is_none_or(|(sg, _)| *sg != g) {
            stdin = start_player(tool, player).map(|s| (g, s));
        }
        // Blocks while the pipe is full: the player takes it in real time.
        if let Some((_, s)) = stdin.as_mut()
            && s.write_all(&pcm).is_err()
        {
            stdin = None; // stopped meanwhile; the next reply starts a new player
        }
    }
}

fn start_player(tool: &Path, player: &Mutex<Option<Child>>) -> Option<ChildStdin> {
    let mut child = pw(tool, &["--media-role", "Communication"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .ok()?;
    let stdin = child.stdin.take();
    if let Some(mut old) = player.lock().ok()?.replace(child) {
        let _ = old.kill();
        let _ = old.wait();
    }
    stdin
}

impl AudioIo for PwAudio {
    fn take_mic(&mut self) -> Vec<Vec<u8>> {
        self.mic_rx.try_iter().collect()
    }

    fn play(&mut self, pcm: &[u8]) {
        let _ = self
            .play_tx
            .send((self.generation.load(Ordering::SeqCst), pcm.to_vec()));
    }

    fn stop_playback(&mut self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut p) = self.player.lock()
            && let Some(mut child) = p.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for PwAudio {
    fn drop(&mut self) {
        let _ = self.mic.kill();
        let _ = self.mic.wait();
        self.stop_playback();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microphone_chunks_are_whole_and_dropped_when_behind() {
        let (tx, rx) = sync_channel(2);
        let mut audio = std::io::Cursor::new(vec![7u8; CHUNK * 3 + 10]);
        read_mic(&mut audio, &tx);
        let got: Vec<Vec<u8>> = rx.try_iter().collect();
        assert_eq!(got.len(), 2, "the third chunk is dropped, the partial tail never sent");
        assert!(got.iter().all(|c| c.len() == CHUNK));
    }

    #[test]
    fn tools_get_raw_pcm_args_and_a_clean_environment() {
        let c = pw(Path::new("/usr/bin/pw-play"), &["--media-role", "Communication"]);
        let args: Vec<_> = c.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args,
            [
                "--raw",
                "--rate",
                "24000",
                "--channels",
                "1",
                "--format",
                "s16",
                "--media-role",
                "Communication",
                "-"
            ]
        );
        let removed: Vec<_> = c
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k.to_owned())
            .collect();
        assert!(removed.iter().any(|k| k == "LD_LIBRARY_PATH"));
    }
}
