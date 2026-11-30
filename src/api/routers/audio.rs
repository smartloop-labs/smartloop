//! Speech to text over HTTP.
//!
//! `POST /v1/audio/transcriptions` takes a recording and answers with what
//! was said, in the shape of OpenAI's endpoint of the same name, so a client
//! written for that works here.  The recording is a WAV file; nothing leaves
//! the machine.
//!
//! `GET /v1/audio/status` says whether this build can do it and whether the
//! model is on disk yet, and `POST /v1/audio/prepare` fetches and loads the
//! model ahead of the first words, so a client can say it is doing so rather
//! than seem to hang on the first sentence.

use axum::extract::multipart::MultipartRejection;
use axum::extract::{DefaultBodyLimit, Multipart};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use crate::speech::{self, SpeechError};

use super::_errors::{HTTPException, read_form, run_blocking};

/// Logger name used by this router.
pub const LOGGER: &str = "smartloop.api.routers.audio";

/// Two minutes of 32-bit stereo at 48 kHz, with room to spare.
const MAX_UPLOAD: usize = 64 * 1024 * 1024;

/// What was said.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, utoipa::ToSchema)]
pub struct TranscriptionResponse {
    pub text: String,
}

/// Whether speech can be transcribed on this machine.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, utoipa::ToSchema)]
pub struct AudioStatusResponse {
    /// Speech to text is part of this build.
    pub available: bool,
    /// The speech model is on disk: the first use needs no download.
    pub model_ready: bool,
}

/// Routes under `/v1/audio` (tag `audio`).
pub fn router() -> Router {
    Router::new()
        .route("/v1/audio/transcriptions", post(create_transcription))
        .route("/v1/audio/status", get(get_audio_status))
        .route("/v1/audio/prepare", post(prepare_audio))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
}

fn failure(err: SpeechError) -> HTTPException {
    let status = match err {
        SpeechError::BadAudio(_) => 400,
        SpeechError::NotInstalled | SpeechError::NoModel => 503,
        SpeechError::Failed(_) => {
            tracing::error!(target: LOGGER, "{err}");
            500
        }
    };
    HTTPException::new(status, err.to_string())
}

/// `POST /v1/audio/transcriptions` — what a recording says.
#[utoipa::path(
    post,
    path = "/v1/audio/transcriptions",
    tag = "audio",
    summary = "Transcribe a recording",
    description = "Multipart form with `file`, a WAV recording (16, 24 or 32-bit PCM, or 32-bit float; any rate, any channels; up to two minutes). The language is detected. Runs on this machine.",
    responses((status = 200, description = "OK", body = TranscriptionResponse), (status = 400, description = "Not a WAV file this reads"), (status = 422, description = "No file"), (status = 500, description = "Server error"), (status = 503, description = "Speech to text is not available"))
)]
pub async fn create_transcription(
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<TranscriptionResponse>, HTTPException> {
    let form = read_form(multipart).await?;
    form.require(&["file"])?;
    let file = form.get("file").cloned().unwrap_or_default();
    let result = run_blocking(move || {
        speech::decode_wav(&file.data).and_then(|samples| speech::transcribe(&samples))
    })
    .await?;
    result
        .map(|text| Json(TranscriptionResponse { text }))
        .map_err(failure)
}

/// `GET /v1/audio/status` — whether speech can be transcribed here.
#[utoipa::path(
    get,
    path = "/v1/audio/status",
    tag = "audio",
    summary = "Whether speech to text is available",
    description = "",
    responses((status = 200, description = "OK", body = AudioStatusResponse), (status = 500, description = "Server error"))
)]
pub async fn get_audio_status() -> Result<Json<AudioStatusResponse>, HTTPException> {
    let status = run_blocking(speech::status).await?;
    Ok(Json(AudioStatusResponse {
        available: status.available,
        model_ready: status.model_ready,
    }))
}

/// `POST /v1/audio/prepare` — fetch the speech model if need be, and load it.
#[utoipa::path(
    post,
    path = "/v1/audio/prepare",
    tag = "audio",
    summary = "Get speech to text ready",
    description = "Downloads the speech model the first time (about 60 MB) and loads it. Answers when it is ready.",
    responses((status = 200, description = "OK", body = AudioStatusResponse), (status = 500, description = "Server error"), (status = 503, description = "Speech to text is not available"))
)]
pub async fn prepare_audio() -> Result<Json<AudioStatusResponse>, HTTPException> {
    run_blocking(speech::prepare).await?.map_err(failure)?;
    Ok(Json(AudioStatusResponse {
        available: true,
        model_ready: true,
    }))
}
