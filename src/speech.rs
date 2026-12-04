//! Speech to text.
//!
//! Whisper runs in a program of its own, `slp-speech` (the `speech/` crate),
//! because whisper.cpp and llama.cpp each carry a copy of ggml and cannot be
//! linked into one binary.  This module finds that program and its model,
//! starts it the first time someone speaks, hands it samples over a pipe and
//! reads back what was said.  It is let go of after a few idle minutes, and
//! exits by itself when the framework does (its input closes).
//!
//! The model is one of [`MODELS`], a ggml file each.  The default ships
//! beside the executable; the others are downloaded on request into the
//! workspace's `models/speech/`, beside the embedding model, by the shared
//! model downloader, from our
//! bucket or else Hugging Face, and kept only if their SHA-256 matches.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use indexmap::IndexMap;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::AppSettings;
use crate::model::downloader::artifact_downloader::{SLPArtifactDownloader, discard_partial_file};
use crate::model::downloader::cancellation::{self, CancelToken};
use crate::model::downloader::inflight;
use crate::model::downloader::slp_downloader::DownloadProgress;
use crate::utils::logging_setup::get_logger;
use crate::workspace::workspace::Workspace;

const LOG_TARGET: &str = "smartloop.speech";

/// What Whisper takes: mono samples at this rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// Where a packaged build keeps the model, beside the executable.
pub const BUNDLE_SUBDIR: &str = "speech";

/// Where a downloaded model is kept, under the workspace directory.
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
    /// No model goes by this id.
    UnknownModel(String),
    /// The model can't be changed right now; says why.
    Conflict(String),
    /// A download was stopped by its caller.
    Cancelled,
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
            SpeechError::UnknownModel(id) => write!(f, "There is no speech model called {id}."),
            SpeechError::Conflict(why) => write!(f, "{why}"),
            SpeechError::Cancelled => write!(f, "The download was cancelled."),
        }
    }
}

impl std::error::Error for SpeechError {}

/// Hugging Face's copies of whisper.cpp's models, tried after our bucket.
pub const HF_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

/// A Whisper model that can be chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechModel {
    pub id: &'static str,
    pub label: &'static str,
    pub file: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

/// The models on offer, smallest first.  The first is the default and the
/// one packaged builds ship with.
pub const MODELS: &[SpeechModel] = &[
    SpeechModel {
        id: "base",
        label: "Base",
        file: "ggml-base-q5_1.bin",
        bytes: 59_707_625,
        sha256: "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
    },
    SpeechModel {
        id: "small",
        label: "Small",
        file: "ggml-small-q5_1.bin",
        bytes: 190_085_487,
        sha256: "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    },
    SpeechModel {
        id: "large-v3-turbo",
        label: "Large v3 Turbo",
        file: "ggml-large-v3-turbo-q5_0.bin",
        bytes: 574_041_195,
        sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    },
];

pub const DEFAULT_MODEL: &str = "base";

/// The model for `id`; none or blank is the default.
pub fn find_model(id: Option<&str>) -> Result<&'static SpeechModel, SpeechError> {
    let id = id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_MODEL);
    MODELS
        .iter()
        .find(|m| m.id == id)
        .ok_or_else(|| SpeechError::UnknownModel(id.to_string()))
}

/// Something that turns samples into text (test seam for the program).
pub type Transcriber = Arc<dyn Fn(&[f32]) -> Result<String, SpeechError> + Send + Sync>;

static TRANSCRIBER: Lazy<Mutex<Option<Transcriber>>> = Lazy::new(|| Mutex::new(None));

/// Install (or clear with `None`) a stand-in for the program.
pub fn set_transcriber(transcriber: Option<Transcriber>) {
    *TRANSCRIBER.lock() = transcriber;
}

/// The running program and the two ends of its pipe.
struct Engine {
    /// The model file it loaded.
    model: PathBuf,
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

/// A copy shipped beside the executable.
fn bundled_path(model: &SpeechModel) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let path = exe.parent()?.join(BUNDLE_SUBDIR).join(model.file);
    path.is_file().then_some(path)
}

/// Where a download of `model` is kept; `None` before there is a workspace.
pub fn cached_path(model: &SpeechModel) -> Option<PathBuf> {
    let (_, workspace_dir) = Workspace::stored_location()?;
    Some(Path::new(&workspace_dir).join(CACHE_SUBDIR).join(model.file))
}

/// The model if it is already on this machine: `SLP_SPEECH_MODEL` (in place
/// of the default), a copy shipped beside the executable, or a whole download.
pub fn local_model_path(model: &SpeechModel) -> Option<PathBuf> {
    if model.id == DEFAULT_MODEL {
        if let Ok(path) = std::env::var("SLP_SPEECH_MODEL") {
            if !path.is_empty() {
                let path = PathBuf::from(path);
                return path.is_file().then_some(path);
            }
        }
    }
    if let Some(path) = bundled_path(model) {
        return Some(path);
    }
    cached_path(model).filter(|cached| {
        std::fs::metadata(cached).is_ok_and(|m| m.is_file() && m.len() == model.bytes)
    })
}

/// The model, downloaded first if it isn't here yet.  Blocking.
fn model_path(model: &'static SpeechModel) -> Result<PathBuf, SpeechError> {
    if let Some(path) = local_model_path(model) {
        return Ok(path);
    }
    download_model(model, &AppSettings::new().speech_model_base_url, |_, _| {})
}

/// The key a speech model's download goes by in the shared cancel registry.
fn download_key(id: &str) -> String {
    format!("speech:{id}")
}

pub fn is_downloading(id: &str) -> bool {
    cancellation::find(&download_key(id)).is_some()
}

/// Ask a download under way to stop; whether there was one.
pub fn cancel_download(id: &str) -> bool {
    cancellation::request_cancel(&download_key(id)).is_some()
}

/// Releases a download's place in the cancel registry, however it ends.
struct Registration {
    key: String,
    token: CancelToken,
}

impl Drop for Registration {
    fn drop(&mut self) {
        cancellation::end(&self.key, &self.token);
    }
}

/// Fetch `model` into the cache from `base_url`, else Hugging Face, keeping
/// it only if its SHA-256 matches.  `on_progress` is handed bytes so far and
/// the total.  Blocking.
pub fn download_model(
    model: &'static SpeechModel,
    base_url: &str,
    on_progress: impl Fn(u64, u64) + Send + Sync + 'static,
) -> Result<PathBuf, SpeechError> {
    let mut sources: Vec<String> = Vec::new();
    for base in [base_url, HF_BASE_URL] {
        let url = format!("{}/{}", base.trim_end_matches('/'), model.file);
        if !base.is_empty() && !sources.contains(&url) {
            sources.push(url);
        }
    }
    download_from(model, &sources, on_progress)
}

/// [`download_model`] from these URLs, tried in turn.  Blocking.
pub fn download_from(
    model: &'static SpeechModel,
    sources: &[String],
    on_progress: impl Fn(u64, u64) + Send + Sync + 'static,
) -> Result<PathBuf, SpeechError> {
    if let Some(path) = local_model_path(model) {
        return Ok(path);
    }
    let key = download_key(model.id);
    let token = cancellation::begin(&key).map_err(|_| {
        SpeechError::Conflict(format!("{} is already downloading.", model.label))
    })?;
    let _registration = Registration {
        key,
        token: token.clone(),
    };
    let target = cached_path(model).ok_or_else(|| {
        SpeechError::Conflict("Speech models can be downloaded once the workspace is set up.".into())
    })?;
    let dir = target.parent().expect("cache path has a parent").to_path_buf();
    std::fs::create_dir_all(&dir).map_err(|e| SpeechError::Failed(e.to_string()))?;
    let _mark = inflight::downloading(&dir);

    let downloader = SLPArtifactDownloader::system(
        dir.clone(),
        Arc::new(get_logger(LOG_TARGET)),
        Some(token.clone()),
    );
    let progress = Arc::new(move |p: DownloadProgress| on_progress(p.downloaded, p.total));

    for url in sources {
        let artifacts = IndexMap::from([(model.file.to_string(), url.clone())]);
        let outcome = downloader.download_artifacts(
            &artifacts,
            &dir,
            Some(progress.clone()),
            "[speech]",
            &dir,
            model.label,
        );
        match outcome {
            Ok(_) => match sha256_of(&target) {
                Ok(sum) if sum == model.sha256 => {
                    tracing::info!(target: LOG_TARGET, "[speech] downloaded {} from {url}", model.file);
                    return Ok(target);
                }
                Ok(_) => {
                    tracing::warn!(target: LOG_TARGET, "[speech] {} from {url} does not match its checksum", model.file);
                    let _ = std::fs::remove_file(&target);
                }
                Err(e) => tracing::warn!(target: LOG_TARGET, "[speech] could not read {}: {e}", model.file),
            },
            Err(e) if e.is_cancelled() && token.interrupted() => {
                // Shutting down: the bytes stay for the next try to resume.
                return Err(SpeechError::Failed(
                    "the download was interrupted because the server is shutting down".into(),
                ));
            }
            // A cancel can land after the last byte, with the file already
            // in place; nothing is kept either way.
            Err(e) if e.is_cancelled() => {
                let _ = discard_partial_file(&dir, model.file);
                let _ = std::fs::remove_file(&target);
                return Err(SpeechError::Cancelled);
            }
            // Not every source has every model (our bucket only has the
            // default), so a miss here is the next source's turn.
            Err(e) => {
                tracing::warn!(target: LOG_TARGET, "[speech] could not download {} from {url}: {e}", model.file);
            }
        }
    }
    Err(SpeechError::NoModel)
}

/// The hex SHA-256 of the file at `path`.
fn sha256_of(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Remove a downloaded model.  The one shipped with the app stays.
pub fn delete_model(id: &str) -> Result<(), SpeechError> {
    let model = find_model(Some(id))?;
    if is_downloading(model.id) {
        return Err(SpeechError::Conflict(format!(
            "{} is still downloading.",
            model.label
        )));
    }
    let Some(cached) = cached_path(model).filter(|c| c.is_file()) else {
        if bundled_path(model).is_some() {
            return Err(SpeechError::Conflict(format!(
                "{} comes with the app and can't be removed.",
                model.label
            )));
        }
        return Ok(());
    };
    {
        let mut engine = ENGINE.lock();
        if engine.as_ref().is_some_and(|e| e.model == cached) {
            *engine = None;
        }
    }
    std::fs::remove_file(&cached).map_err(|e| SpeechError::Failed(e.to_string()))
}

/// A model on offer and where it stands on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInfo {
    pub model: &'static SpeechModel,
    /// On disk, ready to load.
    pub downloaded: bool,
    /// Shipped with the app (can't be removed).
    pub bundled: bool,
    pub downloading: bool,
}

pub fn models() -> Vec<ModelInfo> {
    MODELS
        .iter()
        .map(|model| ModelInfo {
            model,
            downloaded: local_model_path(model).is_some(),
            bundled: bundled_path(model).is_some(),
            downloading: is_downloading(model.id),
        })
        .collect()
}

/// Whether speech can be transcribed here, and whether the model is on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Status {
    /// `slp-speech` is part of this build.
    pub available: bool,
    /// The model needs no download.
    pub model_ready: bool,
}

/// For the model `id` (the default when `None`).
pub fn status(id: Option<&str>) -> Result<Status, SpeechError> {
    let model = find_model(id)?;
    if TRANSCRIBER.lock().is_some() {
        return Ok(Status {
            available: true,
            model_ready: true,
        });
    }
    Ok(Status {
        available: program_path().is_some(),
        model_ready: local_model_path(model).is_some(),
    })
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
        model: model.to_path_buf(),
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

/// With the engine running `id` (fetched and loaded first if need be).
fn with_engine<T>(
    id: Option<&str>,
    f: impl Fn(&mut Engine) -> Result<T, SpeechError>,
) -> Result<T, SpeechError> {
    let model = find_model(id)?;
    let program = program_path().ok_or(SpeechError::NotInstalled)?;
    let model = model_path(model)?;
    reap_when_idle();
    let mut slot = ENGINE.lock();
    // Another model was asked for: let go of the one loaded.
    if slot.as_ref().is_some_and(|e| e.model != model) {
        *slot = None;
    }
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
pub fn prepare(id: Option<&str>) -> Result<(), SpeechError> {
    find_model(id)?;
    if TRANSCRIBER.lock().is_some() {
        return Ok(());
    }
    with_engine(id, |engine| {
        engine.used = Instant::now();
        Ok(())
    })
}

/// What `samples` (mono, [`SAMPLE_RATE`]) say.  Blocking.
pub fn transcribe(samples: &[f32], id: Option<&str>) -> Result<String, SpeechError> {
    find_model(id)?;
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
    with_engine(id, |engine| ask(engine, samples))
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
        prepare(None).unwrap();
        let first = transcribe(&samples, None).unwrap();
        assert!(!first.is_empty());
        // Killed behind our back, it is started again for the next sentence.
        ENGINE.lock().as_mut().unwrap().child.kill().unwrap();
        assert_eq!(transcribe(&samples, None).unwrap(), first);
        println!("{first}");
    }

    #[test]
    fn a_recording_too_long_is_refused_before_anything_runs() {
        let long = vec![0.0f32; SAMPLE_RATE as usize * MAX_SECONDS + 1];
        assert!(matches!(
            transcribe(&long, None),
            Err(SpeechError::BadAudio(_))
        ));
    }

    #[test]
    fn a_model_is_found_by_id_and_none_means_the_default() {
        assert_eq!(find_model(None).unwrap().id, DEFAULT_MODEL);
        assert_eq!(find_model(Some(" ")).unwrap().id, DEFAULT_MODEL);
        assert_eq!(
            find_model(Some("small")).unwrap().file,
            "ggml-small-q5_1.bin"
        );
        assert_eq!(
            find_model(Some("huge")),
            Err(SpeechError::UnknownModel("huge".into()))
        );
    }

    #[test]
    fn every_model_is_bigger_than_the_one_before() {
        assert_eq!(MODELS[0].id, DEFAULT_MODEL);
        assert!(MODELS.windows(2).all(|w| w[0].bytes < w[1].bytes));
        assert!(MODELS.iter().all(|m| m.sha256.len() == 64));
    }
}
