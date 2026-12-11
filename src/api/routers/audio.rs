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
//!
//! Each takes the Whisper model to use (`model`, the default when left out).
//! `/v1/audio/models` lists the ones on offer; a larger one is downloaded
//! with progress, cancelled, or removed again there.
//!
//! `POST /v1/audio/speech` reads text aloud (Kokoro), in the shape of
//! OpenAI's endpoint of the same name: a WAV file, or raw PCM streamed a
//! sentence at a time.  Its models
//! are listed beside Whisper's with `kind` "speak" (`?kind=` filters), and are
//! prepared, downloaded and removed by the same routes.

use std::time::{Duration, Instant};

use axum::extract::multipart::MultipartRejection;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use parking_lot::Mutex;
use serde_json::json;

use crate::config::AppSettings;
use crate::speech::{self, Kind, ModelInfo, SpeechError};

use super::_errors::{HTTPException, read_form, run_blocking};
use super::init::{sse_event, sse_response};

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

/// The Whisper model a request is for.
#[derive(Debug, Clone, Deserialize, Default, utoipa::IntoParams)]
#[into_params(parameter_in = Query)]
pub struct ModelQuery {
    /// A model id from `GET /v1/audio/models`; the default when left out.
    pub model: Option<String>,
}

/// Which models to list.
#[derive(Debug, Clone, Deserialize, Default, utoipa::IntoParams)]
#[into_params(parameter_in = Query)]
pub struct ModelsQuery {
    /// `transcribe` (Whisper) or `speak` (read aloud); every kind when left out.
    pub kind: Option<String>,
}

/// What to read aloud.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
pub struct SpeechRequest {
    /// The text, plain (no markdown).
    pub input: String,
    /// A model id of kind `speak`; the default when left out.
    pub model: Option<String>,
    /// A voice of that model; its default when left out.
    pub voice: Option<String>,
    /// 0.25 to 4, as OpenAI takes it; Kokoro reads between 0.5 and 2, so
    /// it is held to that.  1 when left out.
    pub speed: Option<f32>,
    /// `wav` (the default): a whole 16-bit mono WAV file at 24 kHz.  `pcm`:
    /// the same samples raw (16-bit little endian), streamed a sentence at a
    /// time, so playing can start before the rest is made.
    pub response_format: Option<String>,
}

/// A speech model on offer and where it stands on this machine.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, utoipa::ToSchema)]
pub struct SpeechModelResponse {
    pub id: String,
    pub label: String,
    /// `transcribe` or `speak`.
    pub kind: String,
    /// Download size, every file together.
    pub bytes: u64,
    /// On disk, ready to use.
    pub downloaded: bool,
    /// Shipped with the app; can't be removed.
    pub bundled: bool,
    pub downloading: bool,
    /// Used when no model is named.
    pub default: bool,
    /// What a `speak` model can read with; empty for `transcribe`.
    #[serde(default)]
    pub voices: Vec<VoiceResponse>,
}

/// A voice of a read-aloud model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, utoipa::ToSchema)]
pub struct VoiceResponse {
    /// What `voice` takes in `POST /v1/audio/speech`.
    pub id: String,
    pub name: String,
    /// `american` or `british`.
    pub accent: String,
    /// `female` or `male`.
    pub gender: String,
    /// Used when no voice is named.
    pub default: bool,
}

impl From<ModelInfo> for SpeechModelResponse {
    fn from(info: ModelInfo) -> Self {
        SpeechModelResponse {
            id: info.model.id.to_string(),
            label: info.model.label.to_string(),
            kind: info.model.kind.as_str().to_string(),
            bytes: info.model.total_bytes(),
            downloaded: info.downloaded,
            bundled: info.bundled,
            downloading: info.downloading,
            default: info.model.id == info.model.kind.default_model(),
            voices: speech::voices(info.model)
                .into_iter()
                .map(|v| VoiceResponse {
                    id: v.id.to_string(),
                    name: v.name(),
                    accent: v.accent.to_string(),
                    gender: v.gender.to_string(),
                    default: v.id == speech::DEFAULT_VOICE,
                })
                .collect(),
        }
    }
}

/// Routes under `/v1/audio` (tag `audio`).
pub fn router() -> Router {
    Router::new()
        .route("/v1/audio/transcriptions", post(create_transcription))
        .route("/v1/audio/speech", post(create_speech))
        .route("/v1/audio/status", get(get_audio_status))
        .route("/v1/audio/prepare", post(prepare_audio))
        .route("/v1/audio/models", get(list_speech_models))
        .route("/v1/audio/models/{id}", delete(delete_speech_model))
        .route(
            "/v1/audio/models/{id}/download",
            post(download_speech_model).delete(cancel_speech_model_download),
        )
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
}

fn failure(err: SpeechError) -> HTTPException {
    let status = match err {
        SpeechError::BadAudio(_) | SpeechError::BadText(_) => 400,
        SpeechError::UnknownModel(_) => 404,
        SpeechError::Conflict(_) => 409,
        SpeechError::Cancelled => 499,
        SpeechError::NotInstalled | SpeechError::NoModel => 503,
        SpeechError::Failed(_) | SpeechError::SpeakFailed(_) => {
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
    description = "Multipart form with `file`, a WAV recording (16, 24 or 32-bit PCM, or 32-bit float; any rate, any channels; up to two minutes), and optionally `model`, a speech model id. The language is detected. Runs on this machine.",
    responses((status = 200, description = "OK", body = TranscriptionResponse), (status = 400, description = "Not a WAV file this reads"), (status = 404, description = "No such model"), (status = 422, description = "No file"), (status = 500, description = "Server error"), (status = 503, description = "Speech to text is not available"))
)]
pub async fn create_transcription(
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<TranscriptionResponse>, HTTPException> {
    let form = read_form(multipart).await?;
    form.require(&["file"])?;
    let file = form.get("file").cloned().unwrap_or_default();
    let model = form.get("model").map(|f| f.text());
    let result = run_blocking(move || {
        speech::decode_wav(&file.data)
            .and_then(|samples| speech::transcribe(&samples, model.as_deref()))
    })
    .await?;
    result
        .map(|text| Json(TranscriptionResponse { text }))
        .map_err(failure)
}

/// `POST /v1/audio/speech` — text read aloud.
#[utoipa::path(
    post,
    path = "/v1/audio/speech",
    tag = "audio",
    summary = "Read text aloud",
    description = "JSON with `input` (plain text) and optionally `model` (kind `speak`), `voice`, `speed` (0.25 to 4) and `response_format`. `wav` (the default) answers with a 16-bit mono WAV file at 24 kHz; `pcm` streams the same samples raw (16-bit little endian) a sentence at a time, and closing the connection stops the reading. OpenAI's `instructions` is accepted and ignored. The model is downloaded first if it isn't here. Runs on this machine.",
    request_body = SpeechRequest,
    responses((status = 200, description = "A WAV file, or raw PCM", content_type = "audio/wav"), (status = 400, description = "Nothing to read, too long, no such voice, or a speed or format not taken"), (status = 404, description = "No such model"), (status = 500, description = "Server error"), (status = 503, description = "Reading aloud is not available"))
)]
pub async fn create_speech(Json(request): Json<SpeechRequest>) -> Result<Response, HTTPException> {
    let speed = request.speed.unwrap_or(1.0);
    if !(0.25..=4.0).contains(&speed) {
        return Err(HTTPException::new(400, "speed must be between 0.25 and 4."));
    }
    match request.response_format.as_deref().map(str::trim).unwrap_or("wav") {
        "" | "wav" => {
            let samples = run_blocking(move || {
                speech::synthesize(&request.input, request.model.as_deref(), request.voice.as_deref(), speed)
            })
            .await?
            .map_err(failure)?;
            let wav = speech::encode_wav(&samples, speech::VOICE_SAMPLE_RATE);
            Ok(([(header::CONTENT_TYPE, "audio/wav")], wav).into_response())
        }
        "pcm" => stream_pcm(request, speed).await,
        _ => Err(HTTPException::new(400, "Supported formats: wav, pcm.")),
    }
}

/// The reading as raw PCM, each sentence sent as soon as it is made.  A
/// failure before the first is answered as an error; one after it ends the
/// stream.  When the client goes, the next sentence finds no one to send to,
/// and the reading stops there.
async fn stream_pcm(request: SpeechRequest, speed: f32) -> Result<Response, HTTPException> {
    let (sender, mut chunks) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, SpeechError>>(16);
    tokio::task::spawn_blocking(move || {
        let outcome = speech::synthesize_each(
            &request.input,
            request.model.as_deref(),
            request.voice.as_deref(),
            speed,
            &mut |samples| sender.blocking_send(Ok(speech::encode_pcm16(samples).into())).is_ok(),
        );
        if let Err(e) = outcome {
            let _ = sender.blocking_send(Err(e));
        }
    });
    let first = match chunks.recv().await {
        Some(Ok(first)) => first,
        Some(Err(e)) => return Err(failure(e)),
        None => return Err(HTTPException::new(500, "The reply could not be read aloud.")),
    };
    let body = async_stream::stream! {
        yield Ok::<_, SpeechError>(first);
        while let Some(chunk) = chunks.recv().await {
            if let Err(e) = &chunk {
                tracing::error!(target: LOGGER, "{e}");
            }
            let failed = chunk.is_err();
            yield chunk;
            if failed {
                break;
            }
        }
    };
    Ok(([(header::CONTENT_TYPE, "audio/pcm")], axum::body::Body::from_stream(body)).into_response())
}

/// `GET /v1/audio/status` — whether speech can be transcribed here.
#[utoipa::path(
    get,
    path = "/v1/audio/status",
    tag = "audio",
    summary = "Whether speech to text is available",
    description = "For `model`, or the default.",
    params(ModelQuery),
    responses((status = 200, description = "OK", body = AudioStatusResponse), (status = 404, description = "No such model"), (status = 500, description = "Server error"))
)]
pub async fn get_audio_status(
    Query(query): Query<ModelQuery>,
) -> Result<Json<AudioStatusResponse>, HTTPException> {
    let status = run_blocking(move || speech::status(query.model.as_deref()))
        .await?
        .map_err(failure)?;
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
    description = "Downloads `model` (or the default) if it isn't here yet and loads it. Answers when it is ready.",
    params(ModelQuery),
    responses((status = 200, description = "OK", body = AudioStatusResponse), (status = 404, description = "No such model"), (status = 500, description = "Server error"), (status = 503, description = "Speech to text is not available"))
)]
pub async fn prepare_audio(
    Query(query): Query<ModelQuery>,
) -> Result<Json<AudioStatusResponse>, HTTPException> {
    run_blocking(move || speech::prepare(query.model.as_deref()))
        .await?
        .map_err(failure)?;
    Ok(Json(AudioStatusResponse {
        available: true,
        model_ready: true,
    }))
}

/// `GET /v1/audio/models` — the speech models on offer.
#[utoipa::path(
    get,
    path = "/v1/audio/models",
    tag = "audio",
    summary = "List speech models",
    description = "Smallest first within each kind; the default of each kind ships with the app. `kind` filters to `transcribe` or `speak`.",
    params(ModelsQuery),
    responses((status = 200, description = "OK", body = Vec<SpeechModelResponse>), (status = 400, description = "No such kind"), (status = 500, description = "Server error"))
)]
pub async fn list_speech_models(
    Query(query): Query<ModelsQuery>,
) -> Result<Json<Vec<SpeechModelResponse>>, HTTPException> {
    let kind = match query.kind.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        None => None,
        Some(k) => Some(Kind::parse(k).ok_or_else(|| {
            HTTPException::new(400, format!("There is no kind of speech model called {k}."))
        })?),
    };
    let models = run_blocking(move || speech::models(kind)).await?;
    Ok(Json(models.into_iter().map(Into::into).collect()))
}

fn model_response(id: &str) -> Option<SpeechModelResponse> {
    speech::models(None)
        .into_iter()
        .find(|m| m.model.id == id)
        .map(Into::into)
}

/// How often a download reports its progress.
const PROGRESS_EVERY: Duration = Duration::from_millis(250);
/// Silence after which a keepalive is sent, so the stream isn't timed out.
const KEEPALIVE_AFTER: Duration = Duration::from_secs(5);

/// `POST /v1/audio/models/{id}/download` — fetch a speech model, with progress.
#[utoipa::path(
    post,
    path = "/v1/audio/models/{id}/download",
    tag = "audio",
    summary = "Download a speech model",
    description = "An SSE stream: `progress` events (`downloaded`, `total`, `percent`), then one of `completed` (with `model`), `cancelled` or `error` (`code`, `message`). The file is kept only if its checksum matches. The download goes on if the stream is closed.",
    params(("id" = String, Path, description = "Speech model id")),
    responses((status = 200, description = "Progress as an SSE stream", content_type = "text/event-stream"), (status = 404, description = "No such model"), (status = 409, description = "Already downloading"))
)]
pub async fn download_speech_model(Path(id): Path<String>) -> Result<Response, HTTPException> {
    let model = speech::find_model(Some(&id)).map_err(failure)?;
    if speech::is_downloading(model.id) {
        return Err(failure(SpeechError::Conflict(format!(
            "{} is already downloading.",
            model.label
        ))));
    }
    let base_url = AppSettings::new().speech_model_base_url;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(u64, u64)>();
    let task = tokio::task::spawn_blocking(move || {
        let last: Mutex<Option<Instant>> = Mutex::new(None);
        speech::download_model(model, &base_url, move |done, total| {
            let mut last = last.lock();
            let due = last.is_none_or(|t| t.elapsed() >= PROGRESS_EVERY) || done == total;
            if due {
                *last = Some(Instant::now());
                let _ = tx.send((done, total));
            }
        })
    });

    let stream = async_stream::stream! {
        yield sse_event(
            &json!({"status": "downloading", "downloaded": 0, "total": model.total_bytes(), "percent": 0.0}),
            "progress",
        );
        loop {
            match tokio::time::timeout(KEEPALIVE_AFTER, rx.recv()).await {
                Ok(Some((done, total))) => {
                    let percent = if total > 0 { (done as f64 / total as f64 * 1000.0).round() / 10.0 } else { 0.0 };
                    yield sse_event(
                        &json!({"status": "downloading", "downloaded": done, "total": total, "percent": percent}),
                        "progress",
                    );
                }
                // The sender went with the download: it has finished.
                Ok(None) => break,
                Err(_) => yield ": keepalive\n\n".to_string(),
            }
        }
        let outcome = task.await.unwrap_or_else(|e| Err(SpeechError::Failed(e.to_string())));
        yield match outcome {
            Ok(_) => sse_event(
                &json!({"status": "completed", "model": model_response(model.id)}),
                "completed",
            ),
            Err(SpeechError::Cancelled) => sse_event(
                &json!({"status": "cancelled", "message": format!("Download of {} cancelled.", model.label)}),
                "cancelled",
            ),
            Err(e) => {
                let code = failure(e.clone()).status_code;
                sse_event(&json!({"status": "error", "code": code, "message": e.to_string()}), "error")
            }
        };
    };
    Ok(sse_response(stream))
}

/// `DELETE /v1/audio/models/{id}/download` — stop a download under way.
#[utoipa::path(
    delete,
    path = "/v1/audio/models/{id}/download",
    tag = "audio",
    summary = "Cancel a speech model download",
    description = "The download's stream ends with a `cancelled` event and nothing is kept.",
    params(("id" = String, Path, description = "Speech model id")),
    responses((status = 200, description = "OK"), (status = 404, description = "No such model, or nothing downloading"))
)]
pub async fn cancel_speech_model_download(
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, HTTPException> {
    let model = speech::find_model(Some(&id)).map_err(failure)?;
    if !speech::cancel_download(model.id) {
        return Err(HTTPException::new(
            404,
            format!("{} isn't downloading.", model.label),
        ));
    }
    Ok(Json(json!({"cancelled": true})))
}

/// `DELETE /v1/audio/models/{id}` — remove a downloaded speech model.
#[utoipa::path(
    delete,
    path = "/v1/audio/models/{id}",
    tag = "audio",
    summary = "Remove a speech model",
    description = "Frees the disk space; it can be downloaded again. The model shipped with the app stays.",
    params(("id" = String, Path, description = "Speech model id")),
    responses((status = 200, description = "OK", body = SpeechModelResponse), (status = 404, description = "No such model"), (status = 409, description = "Shipped with the app, or downloading"))
)]
pub async fn delete_speech_model(
    Path(id): Path<String>,
) -> Result<Json<SpeechModelResponse>, HTTPException> {
    let id2 = id.clone();
    run_blocking(move || speech::delete_model(&id2))
        .await?
        .map_err(failure)?;
    model_response(&id)
        .map(Json)
        .ok_or_else(|| failure(SpeechError::UnknownModel(id)))
}
