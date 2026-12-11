//! Speech to text, and reading text aloud.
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
//!
//! Reading aloud is the same program started with `--voice` (Kokoro, run by
//! ONNX Runtime, which carries no ggml).  Its model is several files (the
//! network, two pronunciation dictionaries and a voice), listed in
//! [`MODELS`] with [`Kind::Speak`] and kept beside the Whisper models, so it
//! is bundled, downloaded, counted and removed the same way.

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

/// What Kokoro reads aloud at.
pub const VOICE_SAMPLE_RATE: u32 = 24_000;

/// The longest text read aloud in one request, in characters.
pub const MAX_TEXT_CHARS: usize = 20_000;

/// Where a packaged build keeps the model, beside the executable.
pub const BUNDLE_SUBDIR: &str = "speech";

/// Where a downloaded model is kept, under the workspace directory.
pub const CACHE_SUBDIR: &str = "models/speech";

/// How long a program is kept after it was last used: `None` until
/// shutdown, zero to stop it as soon as a request completes
/// (`SLP_SPEECH_KEEP_ALIVE`).
fn keep_alive() -> Option<Duration> {
    let secs = AppSettings::new().speech_keep_alive;
    (secs >= 0).then(|| Duration::from_secs(secs as u64))
}

/// How often the idle programs are looked for, at most.
const REAP_EVERY: Duration = Duration::from_secs(30);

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
    /// The text can't be read aloud; says why.
    BadText(String),
    /// Reading aloud failed.
    SpeakFailed(String),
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
            SpeechError::BadAudio(why) | SpeechError::BadText(why) => write!(f, "{why}"),
            SpeechError::SpeakFailed(why) => write!(f, "The reply could not be read aloud: {why}"),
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

/// What a model does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Speech to text (Whisper).
    Transcribe,
    /// Text to speech (Kokoro).
    Speak,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Transcribe => "transcribe",
            Kind::Speak => "speak",
        }
    }

    pub fn parse(s: &str) -> Option<Kind> {
        match s {
            "transcribe" => Some(Kind::Transcribe),
            "speak" => Some(Kind::Speak),
            _ => None,
        }
    }

    /// The model used when none is named.
    pub fn default_model(self) -> &'static str {
        match self {
            Kind::Transcribe => DEFAULT_MODEL,
            Kind::Speak => DEFAULT_VOICE_MODEL,
        }
    }
}

/// One file of a model: its name on disk (and in our bucket), where it is
/// published besides our bucket (empty for nowhere), size and SHA-256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub file: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

/// A speech model that can be chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechModel {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    /// The main file: Whisper's ggml, Kokoro's network.
    pub file: &'static str,
    /// Where the main file is published besides our bucket (empty for nowhere).
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    /// Files needed beside the main one.
    pub extras: &'static [ModelFile],
}

impl SpeechModel {
    /// Every file, the main one first.
    pub fn files(&self) -> Vec<ModelFile> {
        let main = ModelFile {
            file: self.file,
            url: self.url,
            bytes: self.bytes,
            sha256: self.sha256,
        };
        std::iter::once(main).chain(self.extras.iter().copied()).collect()
    }

    /// Download size, every file together.
    pub fn total_bytes(&self) -> u64 {
        self.bytes + self.extras.iter().map(|f| f.bytes).sum::<u64>()
    }
}

/// The models on offer, smallest first within each kind.  The first of each
/// kind is its default and the one packaged builds ship with.
pub const MODELS: &[SpeechModel] = &[
    SpeechModel {
        id: "base",
        label: "Base",
        kind: Kind::Transcribe,
        file: "ggml-base-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin",
        bytes: 59_707_625,
        sha256: "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
        extras: &[],
    },
    SpeechModel {
        id: "small",
        label: "Small",
        kind: Kind::Transcribe,
        file: "ggml-small-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        bytes: 190_085_487,
        sha256: "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
        extras: &[],
    },
    SpeechModel {
        id: "large-v3-turbo",
        label: "Large v3 Turbo",
        kind: Kind::Transcribe,
        file: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        bytes: 574_041_195,
        sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        extras: &[],
    },
    SpeechModel {
        id: "kokoro",
        label: "Base",
        kind: Kind::Speak,
        // int8 weights, fp16 elsewhere: a quarter of fp32's size, as clear
        // and faster on the CPU.
        file: "kokoro-q8f16.onnx",
        url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model_q8f16.onnx",
        bytes: 86_033_585,
        sha256: "04c658aec1b6008857c2ad10f8c589d4180d0ec427e7e6118ceb487e215c3cd0",
        extras: KOKORO_SHARED,
    },
    SpeechModel {
        id: "kokoro-hq",
        label: "High quality",
        kind: Kind::Speak,
        // The full-precision network, with the same dictionaries and voices.
        file: "kokoro-fp32.onnx",
        url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model.onnx",
        bytes: 325_532_232,
        sha256: "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb",
        extras: KOKORO_SHARED,
    },
];

/// One of Kokoro's voices: 510 style vectors, the same size for every voice.
macro_rules! voice {
    ($id:literal, $sha256:literal) => {
        ModelFile {
            file: concat!("kokoro-voices-", $id, ".bin"),
            url: concat!(
                "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/",
                $id,
                ".bin"
            ),
            bytes: 522_240,
            sha256: $sha256,
        }
    };
}

/// What names a voice file among a model's files.
const VOICE_PREFIX: &str = "kokoro-voices-";

/// Kokoro's dictionaries and its English voices (American and British),
/// shared by both networks.
const KOKORO_SHARED: &[ModelFile] = &[
    ModelFile {
        file: "kokoro-us_gold.json",
        url: "https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_gold.json",
        bytes: 3_000_469,
        sha256: "dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f",
    },
    ModelFile {
        file: "kokoro-us_silver.json",
        url: "https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_silver.json",
        bytes: 3_099_517,
        sha256: "de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475",
    },
    voice!("af_alloy", "c4a6b876047fd7fb472edf4ebd63cfac7c3b958a7cae7c106e8f038ca6308c45"),
    voice!("af_aoede", "4a004c33430762e2461eedb2013fad808ef4ab3121f5300f554476caf58d8361"),
    voice!("af_bella", "f69d836209b78eb8c66e75e3cda491e26ea838a3674257e9d4e5703cbaf55c8b"),
    voice!("af_heart", "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b"),
    voice!("af_jessica", "a240a5e3c15b43563d6e923bdca8ef5613a23471d9b77653694012435df23bd8"),
    voice!("af_kore", "9be5221b6a941c04b561959b8ff0b06e809444dcc4ab7e75a7b23606f691819e"),
    voice!("af_nicole", "cd2191ab31b914ed7b318416b0e4440fdf392ddad9106a060819aa600a64f59a"),
    voice!("af_nova", "18778272caa0d0eebaea251c35fd635f038434f9eee5e691d02a174bd328414f"),
    voice!("af_river", "00a2bcf82b1d86e8f19902ede58c65ccf6c0e43b44b7d74fad54e5d8933c9c30"),
    voice!("af_sarah", "4409fbc125afabacc615d94db5398d847006a737b0247d6892b7a9a0007a2f0a"),
    voice!("af_sky", "4435255c9744f3f31659e0d714ab7689bf65d9e77ec1cce060f083912614f0b9"),
    voice!("am_adam", "162b035ed91cfc48b6046982184c645f72edcdd1b82843347f605d7bf7b15716"),
    voice!("am_echo", "3968b92c3c4cd1c4416dbded36c13eaa388a90d5788d02a13e4d781f5f8cf3c3"),
    voice!("am_eric", "e8b5be17edd1e3636901ce7598baafe2dc8dd8ff707a0c23bf9e461add7e2832"),
    voice!("am_fenrir", "c27989f741f7ee34d273a39d8a595cc0837d35f5ced9a29b7cc162614616df43"),
    voice!("am_liam", "52403be32fd047c6a44517cb0bcd6b134f2a18baa73e70ef41651e0eab921ade"),
    voice!("am_michael", "1d1f21dd8da39c30705cd4c75d039d265e9bc4a2a93ed09bc9e1b1225eb95ba1"),
    voice!("am_onyx", "da5d135b424164916d75a68ffb4c2abce3d7d5ccc82dd1ee6cf447ce286145e6"),
    voice!("am_puck", "fcf73c989033e9233e0b98713eca600c8c74dcc1614b37009d5450ff4a2274a0"),
    voice!("am_santa", "61150cf726ab6c5ed7a99f90a304f91f5a72c00c592e89ec94e5df11c319227a"),
    voice!("bf_alice", "08afa6ba24da61ea5e8efa139e5aadc938d83f0a6da5a900adaf763ac1da5573"),
    voice!("bf_emma", "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73"),
    voice!("bf_isabella", "3754352c4aaa46d17f27654ab7518d65b62ad6163a0f55a5f4330c2da2c4e94f"),
    voice!("bf_lily", "5e0ee32ebe64a467124976b14e69590746f1c4ce41a12b587a50c862edfea335"),
    voice!("bm_daniel", "6b3194bbceffb746733cbc22c8f593dd44e401a71d53895a2dca891bc595a1e8"),
    voice!("bm_fable", "f889083196807b4adb15e9204252165f503b8d33d3982e681c52443c49d798f1"),
    voice!("bm_george", "c4b235a4c1f2cd3b939fed08b899ce9385638b763f7b73a59616c4fc9bd6c9bc"),
    voice!("bm_lewis", "b8f671cef828c30e66fdf0b0756a76bba58f6bb3398cbbf27058642acbcedb97"),
];

pub const DEFAULT_MODEL: &str = "base";
pub const DEFAULT_VOICE_MODEL: &str = "kokoro";
/// The voice read with when none is named.
pub const DEFAULT_VOICE: &str = "af_heart";

/// A voice of a read-aloud model, described from its id (`af_heart`:
/// American, female, Heart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Voice {
    pub id: &'static str,
    /// `american` or `british`.
    pub accent: &'static str,
    /// `female` or `male`.
    pub gender: &'static str,
}

impl Voice {
    /// The name after the prefix, capitalised: `af_heart` is `Heart`.
    pub fn name(&self) -> String {
        let name = self.id.split_once('_').map_or(self.id, |(_, n)| n);
        let mut chars = name.chars();
        chars
            .next()
            .map(|c| c.to_uppercase().chain(chars).collect())
            .unwrap_or_default()
    }
}

/// The voices `model` reads with, as its files list them; none for a
/// speech-to-text model.
pub fn voices(model: &SpeechModel) -> Vec<Voice> {
    model
        .extras
        .iter()
        .filter_map(|f| f.file.strip_prefix(VOICE_PREFIX)?.strip_suffix(".bin"))
        .map(|id| {
            let mut code = id.chars();
            let accent = match code.next() {
                Some('b') => "british",
                _ => "american",
            };
            let gender = match code.next() {
                Some('m') => "male",
                _ => "female",
            };
            Voice { id, accent, gender }
        })
        .collect()
}

/// The model for `id`; none or blank is the default speech-to-text model.
pub fn find_model(id: Option<&str>) -> Result<&'static SpeechModel, SpeechError> {
    find_model_of(id, Kind::Transcribe)
}

/// The model for `id`, of any kind; none or blank is `kind`'s default.
fn find_model_of(id: Option<&str>, kind: Kind) -> Result<&'static SpeechModel, SpeechError> {
    let id = id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(kind.default_model());
    MODELS
        .iter()
        .find(|m| m.id == id)
        .ok_or_else(|| SpeechError::UnknownModel(id.to_string()))
}

/// The model for `id` that is of `kind`; one of the other kind is unknown here.
fn find_kind(id: Option<&str>, kind: Kind) -> Result<&'static SpeechModel, SpeechError> {
    let model = find_model_of(id, kind)?;
    if model.kind != kind {
        return Err(SpeechError::UnknownModel(model.id.to_string()));
    }
    Ok(model)
}

/// Something that turns samples into text (test seam for the program).
pub type Transcriber = Arc<dyn Fn(&[f32]) -> Result<String, SpeechError> + Send + Sync>;

static TRANSCRIBER: Lazy<Mutex<Option<Transcriber>>> = Lazy::new(|| Mutex::new(None));

/// Install (or clear with `None`) a stand-in for the program.
pub fn set_transcriber(transcriber: Option<Transcriber>) {
    *TRANSCRIBER.lock() = transcriber;
}

/// Something that reads text aloud (test seam for the program): it hands
/// mono samples at [`VOICE_SAMPLE_RATE`] to the callback a piece at a time,
/// and stops when the callback answers `false`.
pub type Speaker =
    Arc<dyn Fn(&str, &mut dyn FnMut(&[f32]) -> bool) -> Result<(), SpeechError> + Send + Sync>;

static SPEAKER: Lazy<Mutex<Option<Speaker>>> = Lazy::new(|| Mutex::new(None));

/// Install (or clear with `None`) a stand-in for reading aloud.
pub fn set_speaker(speaker: Option<Speaker>) {
    *SPEAKER.lock() = speaker;
}

/// The running program and the two ends of its pipe.
struct Engine {
    /// The main model file it loaded.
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

/// One program for speech to text, another for reading aloud, so neither
/// unloads the other's model.
static ENGINE: Lazy<Mutex<Option<Engine>>> = Lazy::new(|| Mutex::new(None));
static VOICE_ENGINE: Lazy<Mutex<Option<Engine>>> = Lazy::new(|| Mutex::new(None));
static REAPER: std::sync::Once = std::sync::Once::new();

fn slot(kind: Kind) -> &'static Mutex<Option<Engine>> {
    match kind {
        Kind::Transcribe => &ENGINE,
        Kind::Speak => &VOICE_ENGINE,
    }
}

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

/// A copy of `file` shipped beside the executable.
fn bundled_file(file: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let path = exe.parent()?.join(BUNDLE_SUBDIR).join(file);
    path.is_file().then_some(path)
}

/// Where a download of `file` is kept; `None` before there is a workspace.
fn cached_file(file: &str) -> Option<PathBuf> {
    let (_, workspace_dir) = Workspace::stored_location()?;
    Some(Path::new(&workspace_dir).join(CACHE_SUBDIR).join(file))
}

/// The main file shipped beside the executable.
fn bundled_path(model: &SpeechModel) -> Option<PathBuf> {
    bundled_file(model.file)
}

/// Where a download of `model`'s main file is kept; `None` before there is a
/// workspace.
pub fn cached_path(model: &SpeechModel) -> Option<PathBuf> {
    cached_file(model.file)
}

/// `part` of `model` if it is on this machine: `SLP_SPEECH_MODEL` (in place
/// of the default Whisper model), a copy shipped beside the executable, or a
/// whole download.
fn local_file(model: &SpeechModel, part: &ModelFile) -> Option<PathBuf> {
    if model.id == DEFAULT_MODEL && part.file == model.file {
        if let Ok(path) = std::env::var("SLP_SPEECH_MODEL") {
            if !path.is_empty() {
                let path = PathBuf::from(path);
                return path.is_file().then_some(path);
            }
        }
    }
    if let Some(path) = bundled_file(part.file) {
        return Some(path);
    }
    cached_file(part.file).filter(|cached| {
        std::fs::metadata(cached).is_ok_and(|m| m.is_file() && m.len() == part.bytes)
    })
}

/// Every file of `model`, the main one first, if all are on this machine.
pub fn local_files(model: &SpeechModel) -> Option<Vec<PathBuf>> {
    model.files().iter().map(|part| local_file(model, part)).collect()
}

/// The main file of `model` if the whole model is on this machine.
pub fn local_model_path(model: &SpeechModel) -> Option<PathBuf> {
    local_files(model).map(|files| files[0].clone())
}

/// Every file of the model, downloaded first if need be.  Blocking.
fn model_files(model: &'static SpeechModel) -> Result<Vec<PathBuf>, SpeechError> {
    if let Some(files) = local_files(model) {
        return Ok(files);
    }
    download_model(model, &AppSettings::new().speech_model_base_url, |_, _| {})?;
    local_files(model).ok_or(SpeechError::NoModel)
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

/// Fetch `model` into the cache from `base_url`, else where each file is
/// published, keeping a file only if its SHA-256 matches.  `on_progress` is
/// handed bytes so far and the total.  Blocking.
pub fn download_model(
    model: &'static SpeechModel,
    base_url: &str,
    on_progress: impl Fn(u64, u64) + Send + Sync + 'static,
) -> Result<PathBuf, SpeechError> {
    let bases: Vec<String> = [base_url]
        .into_iter()
        .filter(|b| !b.is_empty())
        .map(str::to_string)
        .collect();
    download_from(model, &bases, on_progress)
}

/// [`download_model`] from these base URLs, tried in turn for each file
/// before the place it is published.  Blocking.
pub fn download_from(
    model: &'static SpeechModel,
    bases: &[String],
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
    let total = model.total_bytes();
    let on_progress = Arc::new(on_progress);
    let mut done_before = 0u64;

    for part in model.files() {
        if local_file(model, &part).is_some() {
            done_before += part.bytes;
            on_progress(done_before, total);
            continue;
        }
        let path = dir.join(part.file);
        let mut sources: Vec<String> = bases
            .iter()
            .map(|base| format!("{}/{}", base.trim_end_matches('/'), part.file))
            .collect();
        if !part.url.is_empty() && !sources.iter().any(|u| u == part.url) {
            sources.push(part.url.to_string());
        }
        let report = Arc::clone(&on_progress);
        let progress = Arc::new(move |p: DownloadProgress| report(done_before + p.downloaded, total));
        let mut fetched = false;
        for url in &sources {
            let artifacts = IndexMap::from([(part.file.to_string(), url.clone())]);
            let outcome = downloader.download_artifacts(
                &artifacts,
                &dir,
                Some(progress.clone()),
                "[speech]",
                &dir,
                model.label,
            );
            match outcome {
                Ok(_) => match sha256_of(&path) {
                    Ok(sum) if sum == part.sha256 => {
                        tracing::info!(target: LOG_TARGET, "[speech] downloaded {} from {url}", part.file);
                        fetched = true;
                        break;
                    }
                    Ok(_) => {
                        tracing::warn!(target: LOG_TARGET, "[speech] {} from {url} does not match its checksum", part.file);
                        let _ = std::fs::remove_file(&path);
                    }
                    Err(e) => tracing::warn!(target: LOG_TARGET, "[speech] could not read {}: {e}", part.file),
                },
                Err(e) if e.is_cancelled() && token.interrupted() => {
                    // Shutting down: the bytes stay for the next try to resume.
                    return Err(SpeechError::Failed(
                        "the download was interrupted because the server is shutting down".into(),
                    ));
                }
                // A cancel can land after the last byte, with the file already
                // in place; nothing of the model is kept either way.
                Err(e) if e.is_cancelled() => {
                    for part in model.files() {
                        let _ = discard_partial_file(&dir, part.file);
                        if !needed_elsewhere(model, part.file) {
                            let _ = std::fs::remove_file(dir.join(part.file));
                        }
                    }
                    return Err(SpeechError::Cancelled);
                }
                // Not every source has every file (our bucket only has the
                // defaults), so a miss here is the next source's turn.
                Err(e) => {
                    tracing::warn!(target: LOG_TARGET, "[speech] could not download {} from {url}: {e}", part.file);
                }
            }
        }
        if !fetched {
            return Err(SpeechError::NoModel);
        }
        done_before += part.bytes;
    }
    local_model_path(model).ok_or(SpeechError::NoModel)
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

/// Whether `file` of `model` is also part of another model that is on this
/// machine, so removing `model` must leave it.
fn needed_elsewhere(model: &SpeechModel, file: &str) -> bool {
    MODELS.iter().any(|other| {
        other.id != model.id
            && other.files().iter().any(|f| f.file == file)
            && local_files(other).is_some()
    })
}

/// Remove a downloaded model.  The one shipped with the app stays, and so
/// does any file another model on this machine shares.
pub fn delete_model(id: &str) -> Result<(), SpeechError> {
    let model = find_model(Some(id))?;
    if is_downloading(model.id) {
        return Err(SpeechError::Conflict(format!(
            "{} is still downloading.",
            model.label
        )));
    }
    let cached: Vec<PathBuf> = model
        .files()
        .iter()
        .filter(|part| !needed_elsewhere(model, part.file))
        .filter_map(|part| cached_file(part.file))
        .filter(|path| path.is_file())
        .collect();
    if cached.is_empty() {
        if bundled_path(model).is_some() {
            return Err(SpeechError::Conflict(format!(
                "{} comes with the app and can't be removed.",
                model.label
            )));
        }
        return Ok(());
    }
    {
        let mut engine = slot(model.kind).lock();
        if engine.as_ref().is_some_and(|e| cached.contains(&e.model)) {
            *engine = None;
        }
    }
    for path in cached {
        std::fs::remove_file(&path).map_err(|e| SpeechError::Failed(e.to_string()))?;
    }
    Ok(())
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

/// The models on offer, of `kind` or of every kind.
pub fn models(kind: Option<Kind>) -> Vec<ModelInfo> {
    MODELS
        .iter()
        .filter(|model| kind.is_none_or(|k| model.kind == k))
        .map(|model| ModelInfo {
            model,
            downloaded: local_files(model).is_some(),
            bundled: bundled_path(model).is_some(),
            downloading: is_downloading(model.id),
        })
        .collect()
}

/// The speech-to-text models on offer.
pub fn transcription_models() -> Vec<ModelInfo> {
    models(Some(Kind::Transcribe))
}

/// The read-aloud models on offer.
pub fn voice_models() -> Vec<ModelInfo> {
    models(Some(Kind::Speak))
}

/// Whether speech can be transcribed here, and whether the model is on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Status {
    /// `slp-speech` is part of this build.
    pub available: bool,
    /// The model needs no download.
    pub model_ready: bool,
}

/// For the model `id` of either kind (the speech-to-text default when `None`).
pub fn status(id: Option<&str>) -> Result<Status, SpeechError> {
    let model = find_model(id)?;
    let stood_in = match model.kind {
        Kind::Transcribe => TRANSCRIBER.lock().is_some(),
        Kind::Speak => SPEAKER.lock().is_some(),
    };
    if stood_in {
        return Ok(Status {
            available: true,
            model_ready: true,
        });
    }
    Ok(Status {
        available: program_path().is_some(),
        model_ready: local_files(model).is_some(),
    })
}

/// The program's arguments for `model`, whose files are `files`.
fn program_args(model: &SpeechModel, files: &[PathBuf]) -> Vec<std::ffi::OsString> {
    match model.kind {
        Kind::Transcribe => vec!["--model".into(), files[0].clone().into()],
        // The network, then the dictionaries; voices are named per request.
        Kind::Speak => vec![
            "--voice".into(),
            files[0].clone().into(),
            "--dict".into(),
            files[1].clone().into(),
            "--dict".into(),
            files[2].clone().into(),
        ],
    }
}

fn start(program: &Path, model: &Path, args: &[std::ffi::OsString]) -> Result<Engine, SpeechError> {
    let mut command = Command::new(program);
    command
        .args(args)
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

/// Have the program read `text` with the voice in `style`, a sentence at a
/// time: each is handed to `on_chunk`, and when that answers `false` the
/// program is told to stop.  Either way the reply is read to its end, so the
/// pipe stays in step for the next request.
fn ask_to_speak(
    engine: &mut Engine,
    text: &str,
    style: &Path,
    speed: f32,
    on_chunk: &mut dyn FnMut(&[f32]) -> bool,
) -> Result<(), SpeechError> {
    let failed = |e: std::io::Error| SpeechError::SpeakFailed(e.to_string());
    let request = serde_json::json!({"text": text, "style": style, "speed": speed});
    writeln!(engine.input, "{request}").map_err(failed)?;
    engine.input.flush().map_err(failed)?;
    let mut stopped = false;
    loop {
        let reply = read_reply(&mut engine.output)?;
        if let Some(why) = reply_error(&reply) {
            return Err(SpeechError::SpeakFailed(why));
        }
        if reply.get("last").and_then(Value::as_bool) == Some(true) {
            break;
        }
        let count = reply
            .get("samples")
            .and_then(Value::as_u64)
            .ok_or_else(|| SpeechError::SpeakFailed("slp-speech said nothing of the samples".into()))?
            as usize;
        let mut bytes = vec![0u8; count * 4];
        engine.output.read_exact(&mut bytes).map_err(failed)?;
        if stopped {
            continue;
        }
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if !on_chunk(&samples) {
            stopped = true;
            writeln!(engine.input, "{}", serde_json::json!({"cancel": true})).map_err(failed)?;
            engine.input.flush().map_err(failed)?;
        }
    }
    engine.used = Instant::now();
    Ok(())
}

/// Let go of either program once it has sat unused for [`keep_alive`].
fn reap_when_idle() {
    REAPER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("slp-speech-idle".into())
            .spawn(|| {
                loop {
                    let limit = keep_alive();
                    let wait = limit.map_or(REAP_EVERY, |l| l.clamp(Duration::from_secs(1), REAP_EVERY));
                    std::thread::sleep(wait);
                    let Some(limit) = keep_alive() else { continue };
                    for slot in [&ENGINE, &VOICE_ENGINE] {
                        let mut engine = slot.lock();
                        if engine.as_ref().is_some_and(|e| e.used.elapsed() >= limit) {
                            tracing::info!(target: LOG_TARGET, "[speech] idle: stopping slp-speech");
                            *engine = None;
                        }
                    }
                }
            });
    });
}

/// With the program running `model` (fetched and loaded first if need be),
/// handed the model's files.
fn with_engine<T>(
    model: &'static SpeechModel,
    mut f: impl FnMut(&mut Engine, &[PathBuf]) -> Result<T, SpeechError>,
) -> Result<T, SpeechError> {
    let program = program_path().ok_or(SpeechError::NotInstalled)?;
    let files = model_files(model)?;
    let main = files[0].clone();
    reap_when_idle();
    let mut slot = slot(model.kind).lock();
    // Another model was asked for: let go of the one loaded.
    if slot.as_ref().is_some_and(|e| e.model != main) {
        *slot = None;
    }
    // A program that died since it was last used is started again, once.
    for attempt in 0..2 {
        if slot.is_none() {
            *slot = Some(start(&program, &main, &program_args(model, &files))?);
        }
        let engine = slot.as_mut().expect("engine was just started");
        match f(engine, &files) {
            Ok(value) => {
                if keep_alive().is_some_and(|l| l.is_zero()) {
                    *slot = None;
                }
                return Ok(value);
            }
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

/// Fetch the model (of either kind) if it isn't here and load it, ahead of
/// first use.  Blocking.
pub fn prepare(id: Option<&str>) -> Result<(), SpeechError> {
    let model = find_model(id)?;
    let stood_in = match model.kind {
        Kind::Transcribe => TRANSCRIBER.lock().is_some(),
        Kind::Speak => SPEAKER.lock().is_some(),
    };
    if stood_in {
        return Ok(());
    }
    with_engine(model, |engine, _| {
        engine.used = Instant::now();
        Ok(())
    })
}

/// What `samples` (mono, [`SAMPLE_RATE`]) say.  Blocking.
pub fn transcribe(samples: &[f32], id: Option<&str>) -> Result<String, SpeechError> {
    let model = find_kind(id, Kind::Transcribe)?;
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
    with_engine(model, |engine, _| ask(engine, samples))
}

/// `text` read aloud by the model `id` (the default voice model when `None`)
/// in `voice` (its default when `None`), at `speed` (1 = normal): mono
/// samples at [`VOICE_SAMPLE_RATE`], all at once.  Blocking.
pub fn synthesize(
    text: &str,
    id: Option<&str>,
    voice: Option<&str>,
    speed: f32,
) -> Result<Vec<f32>, SpeechError> {
    let mut samples = Vec::new();
    synthesize_each(text, id, voice, speed, &mut |chunk| {
        samples.extend_from_slice(chunk);
        true
    })?;
    Ok(samples)
}

/// [`synthesize`] a sentence at a time: each is handed to `on_chunk` as soon
/// as it is made, and reading stops after one it answers `false` to.  A
/// failure after the first sentence is not retried, as that would repeat
/// what was heard.  Blocking.
pub fn synthesize_each(
    text: &str,
    id: Option<&str>,
    voice: Option<&str>,
    speed: f32,
    on_chunk: &mut dyn FnMut(&[f32]) -> bool,
) -> Result<(), SpeechError> {
    let model = find_kind(id, Kind::Speak)?;
    let text = text.trim();
    if text.is_empty() {
        return Err(SpeechError::BadText("There is nothing to read aloud.".into()));
    }
    if text.chars().count() > MAX_TEXT_CHARS {
        return Err(SpeechError::BadText(format!(
            "The text is longer than {MAX_TEXT_CHARS} characters."
        )));
    }
    let voice = voice.map(str::trim).filter(|v| !v.is_empty()).unwrap_or(DEFAULT_VOICE);
    let style_file = format!("{VOICE_PREFIX}{voice}.bin");
    let Some(style_index) = model.files().iter().position(|f| f.file == style_file) else {
        return Err(SpeechError::BadText(format!("There is no voice called {voice}.")));
    };
    let stand_in = SPEAKER.lock().clone();
    if let Some(speaker) = stand_in {
        return speaker(text, on_chunk);
    }
    let speed = if speed.is_finite() { speed.clamp(0.5, 2.0) } else { 1.0 };
    let mut heard = false;
    with_engine(model, |engine, files| {
        let mut count = |chunk: &[f32]| {
            heard = true;
            on_chunk(chunk)
        };
        match ask_to_speak(engine, text, &files[style_index], speed, &mut count) {
            // Part was heard: a retry would read it again.
            Err(e) if heard => Ok(Err(e)),
            outcome => outcome.map(Ok),
        }
    })?
}

/// Mono samples as 16-bit little-endian PCM.
pub fn encode_pcm16(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// Mono samples as a 16-bit PCM WAV file.
pub fn encode_wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend(encode_pcm16(samples));
    out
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
    fn within_a_kind_every_model_is_bigger_than_the_one_before() {
        for kind in [Kind::Transcribe, Kind::Speak] {
            let of_kind: Vec<_> = MODELS.iter().filter(|m| m.kind == kind).collect();
            assert_eq!(of_kind[0].id, kind.default_model());
            assert!(of_kind.windows(2).all(|w| w[0].total_bytes() < w[1].total_bytes()));
        }
        assert!(MODELS.iter().flat_map(|m| m.files()).all(|f| f.sha256.len() == 64));
    }

    #[test]
    fn a_voice_model_is_not_one_to_transcribe_with_and_the_other_way_round() {
        assert_eq!(
            transcribe(&[0.0; 16], Some("kokoro")),
            Err(SpeechError::UnknownModel("kokoro".into()))
        );
        assert_eq!(
            synthesize("Hello.", Some("base"), None, 1.0),
            Err(SpeechError::UnknownModel("base".into()))
        );
    }

    #[test]
    fn kokoro_is_the_network_then_the_dictionaries_then_a_voice() {
        let kokoro = find_model(Some(DEFAULT_VOICE_MODEL)).unwrap();
        let files: Vec<_> = kokoro.files().iter().map(|f| f.file).collect();
        assert_eq!(files[..3], ["kokoro-q8f16.onnx", "kokoro-us_gold.json", "kokoro-us_silver.json"]);
        assert!(files[3..].iter().all(|f| f.starts_with(VOICE_PREFIX)));
        let listed = voices(kokoro);
        assert_eq!(listed.len(), 28);
        assert!(listed.iter().any(|v| v.id == DEFAULT_VOICE));
        let george = listed.iter().find(|v| v.id == "bm_george").unwrap();
        assert_eq!((george.accent, george.gender, george.name().as_str()), ("british", "male", "George"));
        assert!(voices(find_model(Some("base")).unwrap()).is_empty());
    }

    /// The real program reading aloud over the pipe: `SLP_SPEECH_BIN` and
    /// `SLP_TEST_KOKORO_DIR` (holding Kokoro's four files) must be set.
    #[test]
    #[ignore = "needs slp-speech and Kokoro's files"]
    fn the_program_reads_text_aloud_over_the_pipe() {
        let program = program_path().expect("SLP_SPEECH_BIN");
        let dir = PathBuf::from(std::env::var("SLP_TEST_KOKORO_DIR").expect("SLP_TEST_KOKORO_DIR"));
        let kokoro = find_model(Some(DEFAULT_VOICE_MODEL)).unwrap();
        let files: Vec<PathBuf> = kokoro.files().iter().map(|f| dir.join(f.file)).collect();
        let mut engine = start(&program, &files[0], &program_args(kokoro, &files)).expect("starts");
        let voice = dir.join(format!("{VOICE_PREFIX}{DEFAULT_VOICE}.bin"));
        // Every sentence, each as its own chunk.
        let mut read = |engine: &mut Engine, text: &str, style: &Path, stop_after: usize| {
            let mut chunks: Vec<usize> = Vec::new();
            ask_to_speak(engine, text, style, 1.0, &mut |c| {
                chunks.push(c.len());
                chunks.len() < stop_after
            })
            .map(|()| chunks)
        };
        let first = read(&mut engine, "Hello there. This is a test.", &voice, usize::MAX).unwrap();
        assert_eq!(first.len(), 2, "{first:?}");
        // Two sentences at 24 kHz: well over a second, well under ten.
        let total: usize = first.iter().sum();
        assert!(total > VOICE_SAMPLE_RATE as usize, "{total}");
        assert!(total < 10 * VOICE_SAMPLE_RATE as usize, "{total}");
        // Stopped after the first of four sentences: no more arrive.
        let stopped = read(&mut engine, "One. Two. Three. Four.", &voice, 1).unwrap();
        assert_eq!(stopped.len(), 1, "{stopped:?}");
        // The pipe stays in step for the next request.
        let again = read(&mut engine, "Again.", &voice, usize::MAX).unwrap();
        assert_eq!(again.len(), 1);
        // A bad voice is an error, and the program keeps going.
        assert!(read(&mut engine, "Hi.", &dir.join("nope.bin"), usize::MAX).is_err());
        assert_eq!(read(&mut engine, "Still here.", &voice, usize::MAX).unwrap().len(), 1);
    }

    #[test]
    fn a_wav_written_reads_back() {
        let samples = [0.0f32, 0.5, -0.5, 0.25];
        let back = decode_wav(&encode_wav(&samples, SAMPLE_RATE)).unwrap();
        assert_eq!(back.len(), samples.len());
        assert!((back[1] - 0.5).abs() < 1e-3);
    }
}
