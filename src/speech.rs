//! Speech to text.
//!
//! Whisper runs in a program of its own, `slp-speech` (the `speech/` crate),
//! because whisper.cpp and llama.cpp each carry a copy of ggml and cannot be
//! linked into one binary.  This module finds that program and its model,
//! starts it the first time someone speaks, hands it samples over a pipe and
//! reads back what was said.  It is let go of after a few idle minutes, and
//! exits by itself when the framework does (its input closes).
//!
//! The model is one file, fetched like the embedding model: a copy shipped
//! beside the executable is used as is, else it is downloaded once from our
//! bucket into `<slp home>/models/speech/`.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::Value;

use crate::auth::credential_store::slp_home;
use crate::config::AppSettings;
use crate::db::llama_embeddings::cdn_gguf_path;

const LOG_TARGET: &str = "smartloop.speech";

/// What Whisper takes: mono samples at this rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// Where a packaged build keeps the model, beside the executable.
pub const BUNDLE_SUBDIR: &str = "speech";

/// Where a downloaded model is kept, under the framework's home.
pub const CACHE_SUBDIR: &str = "models/speech";

/// How long the program is kept after it was last used.
const KEEP_ALIVE: Duration = Duration::from_secs(300);

/// The longest recording one request may carry, in seconds.
pub const MAX_SECONDS: usize = 120;

/// Why speech can't be transcribed, in words a person can act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechError {
    /// This build has no `slp-speech` beside it.
    NotInstalled,
    /// The model isn't on this machine and couldn't be fetched.
    NoModel,
    /// The audio isn't something this reads.
    BadAudio(String),
    /// The program failed.
    Failed(String),
}

impl std::fmt::Display for SpeechError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpeechError::NotInstalled => write!(f, "Voice input isn't part of this build."),
            SpeechError::NoModel => {
                write!(
                    f,
                    "The speech model could not be downloaded. Check your connection and try again."
                )
            }
            SpeechError::BadAudio(why) => write!(f, "{why}"),
            SpeechError::Failed(why) => write!(f, "Speech could not be transcribed: {why}"),
        }
    }
}

impl std::error::Error for SpeechError {}

/// Something that turns samples into text (test seam for the program).
pub type Transcriber = Arc<dyn Fn(&[f32]) -> Result<String, SpeechError> + Send + Sync>;

static TRANSCRIBER: Lazy<Mutex<Option<Transcriber>>> = Lazy::new(|| Mutex::new(None));

/// Install (or clear with `None`) a stand-in for the program.
pub fn set_transcriber(transcriber: Option<Transcriber>) {
    *TRANSCRIBER.lock() = transcriber;
}

/// The running program and the two ends of its pipe.
struct Engine {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    used: Instant,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

static ENGINE: Lazy<Mutex<Option<Engine>>> = Lazy::new(|| Mutex::new(None));
static REAPER: std::sync::Once = std::sync::Once::new();

/// `SLP_SPEECH_BIN`, else `slp-speech` beside this executable.
pub fn program_path() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("SLP_SPEECH_BIN") {
        if !path.is_empty() {
            let path = PathBuf::from(path);
            return path.is_file().then_some(path);
        }
    }
    let exe = std::env::current_exe().ok()?;
    let name = if cfg!(windows) {
        "slp-speech.exe"
    } else {
        "slp-speech"
    };
    let path = exe.parent()?.join(name);
    path.is_file().then_some(path)
}

/// The model if it is already on this machine: `SLP_SPEECH_MODEL`, a copy
/// shipped beside the executable, or one downloaded before.
pub fn local_model_path(settings: &AppSettings) -> Option<PathBuf> {
    if let Ok(path) = std::env::var("SLP_SPEECH_MODEL") {
        if !path.is_empty() {
            let path = PathBuf::from(path);
            return path.is_file().then_some(path);
        }
    }
    let file = &settings.speech_model_file;
    let bundled = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join(BUNDLE_SUBDIR).join(file)));
    if let Some(path) = bundled.filter(|p| p.is_file()) {
        return Some(path);
    }
    let cached = slp_home().join(CACHE_SUBDIR).join(file);
    cached.is_file().then_some(cached)
}

/// The model, downloaded first if it isn't here yet.  Blocking.
fn model_path(settings: &AppSettings) -> Result<PathBuf, SpeechError> {
    if let Some(path) = local_model_path(settings) {
        return Ok(path);
    }
    let cache = slp_home().join(CACHE_SUBDIR);
    cdn_gguf_path(
        Some(&cache.to_string_lossy()),
        &settings.speech_model_base_url,
        &settings.speech_model_file,
    )
    .map(PathBuf::from)
    .ok_or(SpeechError::NoModel)
}

/// Whether speech can be transcribed here, and whether the model is on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Status {
    /// `slp-speech` is part of this build.
    pub available: bool,
    /// The model needs no download.
    pub model_ready: bool,
}

pub fn status() -> Status {
    if TRANSCRIBER.lock().is_some() {
        return Status {
            available: true,
            model_ready: true,
        };
    }
    Status {
        available: program_path().is_some(),
        model_ready: local_model_path(&AppSettings::new()).is_some(),
    }
}

fn start(program: &Path, model: &Path) -> Result<Engine, SpeechError> {
    let mut command = Command::new(program);
    command
        .arg("--model")
        .arg(model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = command
        .spawn()
        .map_err(|e| SpeechError::Failed(e.to_string()))?;
    let input = child
        .stdin
        .take()
        .ok_or_else(|| SpeechError::Failed("no pipe to slp-speech".into()))?;
    let output = child
        .stdout
        .take()
        .ok_or_else(|| SpeechError::Failed("no pipe from slp-speech".into()))?;
    let mut engine = Engine {
        child,
        input,
        output: BufReader::new(output),
        used: Instant::now(),
    };
    // The first line says the model loaded, or why it didn't.
    let hello = read_reply(&mut engine.output)?;
    if hello.get("ready").and_then(Value::as_bool) != Some(true) {
        return Err(SpeechError::Failed(
            reply_error(&hello).unwrap_or_else(|| "slp-speech did not start".into()),
        ));
    }
    tracing::info!(target: LOG_TARGET, "[speech] started {} with {}", program.display(), model.display());
    Ok(engine)
}

fn read_reply(output: &mut BufReader<ChildStdout>) -> Result<Value, SpeechError> {
    let mut line = String::new();
    match output.read_line(&mut line) {
        Ok(0) => Err(SpeechError::Failed("slp-speech stopped".into())),
        Ok(_) => parse_reply(&line),
        Err(e) => Err(SpeechError::Failed(e.to_string())),
    }
}

/// One line the program wrote, as JSON.
pub fn parse_reply(line: &str) -> Result<Value, SpeechError> {
    serde_json::from_str(line.trim())
        .map_err(|_| SpeechError::Failed("slp-speech answered with something unreadable".into()))
}

fn reply_error(reply: &Value) -> Option<String> {
    reply
        .get("error")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// What a reply says was spoken.
pub fn reply_text(reply: &Value) -> Result<String, SpeechError> {
    if let Some(why) = reply_error(reply) {
        return Err(SpeechError::Failed(why));
    }
    Ok(reply
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string())
}

fn ask(engine: &mut Engine, samples: &[f32]) -> Result<String, SpeechError> {
    let failed = |e: std::io::Error| SpeechError::Failed(e.to_string());
    let mut bytes = Vec::with_capacity(4 + samples.len() * 4);
    bytes.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    engine.input.write_all(&bytes).map_err(failed)?;
    engine.input.flush().map_err(failed)?;
    let reply = read_reply(&mut engine.output)?;
    engine.used = Instant::now();
    reply_text(&reply)
}

/// Let go of the program once it has sat unused for [`KEEP_ALIVE`].
fn reap_when_idle() {
    REAPER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("slp-speech-idle".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(30));
                    let mut engine = ENGINE.lock();
                    if engine
                        .as_ref()
                        .is_some_and(|e| e.used.elapsed() >= KEEP_ALIVE)
                    {
                        tracing::info!(target: LOG_TARGET, "[speech] idle: stopping slp-speech");
                        *engine = None;
                    }
                }
            });
    });
}

/// With the engine running (model fetched and loaded first if need be).
fn with_engine<T>(f: impl Fn(&mut Engine) -> Result<T, SpeechError>) -> Result<T, SpeechError> {
    let program = program_path().ok_or(SpeechError::NotInstalled)?;
    let model = model_path(&AppSettings::new())?;
    reap_when_idle();
    let mut slot = ENGINE.lock();
    // A program that died since it was last used is started again, once.
    for attempt in 0..2 {
        if slot.is_none() {
            *slot = Some(start(&program, &model)?);
        }
        let engine = slot.as_mut().expect("engine was just started");
        match f(engine) {
            Ok(value) => return Ok(value),
            Err(e) => {
                tracing::warn!(target: LOG_TARGET, "[speech] {e}");
                *slot = None;
                if attempt == 1 {
                    return Err(e);
                }
            }
        }
    }
    unreachable!("the second attempt returns")
}

/// Fetch the model if it isn't here and load it, ahead of the first words.
/// Blocking.
pub fn prepare() -> Result<(), SpeechError> {
    if TRANSCRIBER.lock().is_some() {
        return Ok(());
    }
    with_engine(|engine| {
        engine.used = Instant::now();
        Ok(())
    })
}

/// What `samples` (mono, [`SAMPLE_RATE`]) say.  Blocking.
pub fn transcribe(samples: &[f32]) -> Result<String, SpeechError> {
    if samples.len() > SAMPLE_RATE as usize * MAX_SECONDS {
        return Err(SpeechError::BadAudio(format!(
            "The recording is longer than {MAX_SECONDS} seconds."
        )));
    }
    if samples.is_empty() {
        return Ok(String::new());
    }
    let stand_in = TRANSCRIBER.lock().clone();
    if let Some(transcriber) = stand_in {
        return transcriber(samples);
    }
    with_engine(|engine| ask(engine, samples))
}

/// The samples of a WAV file, as Whisper takes them: mono at [`SAMPLE_RATE`].
///
/// Reads 16-bit, 24-bit and 32-bit integer PCM and 32-bit float, any number of
/// channels (averaged) at any rate (resampled).
pub fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, SpeechError> {
    let bad = |why: &str| SpeechError::BadAudio(why.to_string());
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("The audio must be a WAV file."));
    }
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);

    let mut format: Option<(u16, usize, u32, usize)> = None; // tag, channels, rate, bits
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let size = u32_at(at + 4) as usize;
        let body = at + 8;
        match &bytes[at..at + 4] {
            b"fmt " if size >= 16 && body + 16 <= bytes.len() => {
                let mut tag = u16_at(body);
                // WAVE_FORMAT_EXTENSIBLE: the real format opens the sub-format id.
                if tag == 0xFFFE && size >= 26 && body + 26 <= bytes.len() {
                    tag = u16_at(body + 24);
                }
                format = Some((
                    tag,
                    u16_at(body + 2) as usize,
                    u32_at(body + 4),
                    u16_at(body + 14) as usize,
                ));
            }
            b"data" => {
                let (tag, channels, rate, bits) =
                    format.ok_or_else(|| bad("The WAV file has no format."))?;
                if channels == 0 || rate == 0 {
                    return Err(bad("The WAV file has no format."));
                }
                // A streamed file may leave the length unset; take what is there.
                let data = &bytes[body..(body.saturating_add(size)).min(bytes.len())];
                let width = bits / 8;
                let sample: fn(&[u8]) -> f32 = match (tag, bits) {
                    (1, 16) => |b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32_768.0,
                    (1, 24) => {
                        |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0
                    }
                    (1, 32) => {
                        |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0
                    }
                    (3, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    _ => {
                        return Err(bad(
                            "The WAV file must be 16, 24 or 32-bit PCM, or 32-bit float.",
                        ));
                    }
                };
                let mono: Vec<f32> = data
                    .chunks_exact(width * channels)
                    .map(|frame| {
                        frame.chunks_exact(width).map(sample).sum::<f32>() / channels as f32
                    })
                    .collect();
                return Ok(resample(&mono, rate, SAMPLE_RATE));
            }
            _ => {}
        }
        at = body + size + (size & 1);
    }
    Err(bad("The WAV file has no audio in it."))
}

/// `samples` at `from` Hz as samples at `to` Hz, each read off the line
/// between its two neighbours.  Speech keeps what Whisper listens for.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let step = from as f64 / to as f64;
    let count = (samples.len() as f64 / step).floor() as usize;
    (0..count)
        .map(|i| {
            let at = i as f64 * step;
            let left = at.floor() as usize;
            let right = (left + 1).min(samples.len() - 1);
            let t = (at - left as f64) as f32;
            samples[left] * (1.0 - t) + samples[right] * t
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        out.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn sixteen_bit_mono_at_whisper_rate_is_read_as_is() {
        let data: Vec<u8> = [0i16, 16_384, -16_384, 32_767]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let samples = decode_wav(&wav(1, 1, 16_000, 16, &data)).unwrap();
        assert_eq!(samples.len(), 4);
        assert_eq!(samples[0], 0.0);
        assert_eq!(samples[1], 0.5);
        assert_eq!(samples[2], -0.5);
    }

    #[test]
    fn stereo_float_is_averaged_to_one_channel() {
        let data: Vec<u8> = [1.0f32, 0.0, 0.5, -0.5]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(
            decode_wav(&wav(3, 2, 16_000, 32, &data)).unwrap(),
            vec![0.5, 0.0]
        );
    }

    #[test]
    fn a_recording_at_another_rate_is_brought_to_whisper_rate() {
        let data: Vec<u8> = (0..48_000).flat_map(|_| 1000i16.to_le_bytes()).collect();
        let samples = decode_wav(&wav(1, 1, 48_000, 16, &data)).unwrap();
        assert_eq!(samples.len(), 16_000);
    }

    #[test]
    fn a_chunk_before_the_audio_is_stepped_over() {
        let mut file = wav(1, 1, 16_000, 16, &[]);
        file.truncate(36);
        file.extend_from_slice(b"LIST");
        file.extend_from_slice(&3u32.to_le_bytes());
        file.extend_from_slice(&[1, 2, 3, 0]); // odd length, padded
        file.extend_from_slice(b"data");
        file.extend_from_slice(&2u32.to_le_bytes());
        file.extend_from_slice(&16_384i16.to_le_bytes());
        assert_eq!(decode_wav(&file).unwrap(), vec![0.5]);
    }

    #[test]
    fn what_is_not_a_wav_file_is_said_to_be_so() {
        assert_eq!(
            decode_wav(b"OggS not a wav file at all"),
            Err(SpeechError::BadAudio(
                "The audio must be a WAV file.".into()
            ))
        );
        assert!(matches!(
            decode_wav(&wav(6, 1, 8_000, 8, &[0, 0])),
            Err(SpeechError::BadAudio(_))
        ));
    }

    #[test]
    fn a_reply_gives_its_text_or_its_error() {
        assert_eq!(
            reply_text(&parse_reply("{\"text\":\" hello there \",\"ms\":12}\n").unwrap()).unwrap(),
            "hello there"
        );
        assert_eq!(
            reply_text(&parse_reply("{\"error\":\"no\"}").unwrap()),
            Err(SpeechError::Failed("no".into()))
        );
        assert!(parse_reply("whisper_init: loading").is_err());
    }

    /// The real program, when a build of it and a model are at hand:
    /// `SLP_SPEECH_BIN=… SLP_SPEECH_MODEL=… SLP_SPEECH_WAV=… cargo test --lib speech -- --ignored`.
    #[test]
    #[ignore = "needs slp-speech, a model and a recording"]
    fn the_program_says_what_a_recording_says_and_comes_back_after_dying() {
        let wav = std::fs::read(std::env::var("SLP_SPEECH_WAV").unwrap()).unwrap();
        let samples = decode_wav(&wav).unwrap();
        prepare().unwrap();
        let first = transcribe(&samples).unwrap();
        assert!(!first.is_empty());
        // Killed behind our back, it is started again for the next sentence.
        ENGINE.lock().as_mut().unwrap().child.kill().unwrap();
        assert_eq!(transcribe(&samples).unwrap(), first);
        println!("{first}");
    }

    #[test]
    fn a_recording_too_long_is_refused_before_anything_runs() {
        let long = vec![0.0f32; SAMPLE_RATE as usize * MAX_SECONDS + 1];
        assert!(matches!(transcribe(&long), Err(SpeechError::BadAudio(_))));
    }
}
