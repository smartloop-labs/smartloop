//! API tests for the `/v1/audio` router: speech to text.
//!
//! The program that runs Whisper is stood in for (`speech::set_transcriber`),
//! so nothing is started, downloaded or read from the framework's home.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, Request};
use http_body_util::BodyExt;
use serde_json::Value;
use serial_test::serial;
use smartloop::speech;
use tower::ServiceExt;

use crate::common::core_support::get;

/// Clears the stand-in when a test ends, however it ends.
struct StandIn;

impl StandIn {
    /// Answers with how many samples it was handed.
    fn counting() -> Self {
        speech::set_transcriber(Some(Arc::new(|samples: &[f32]| {
            Ok(format!("heard {} samples", samples.len()))
        })));
        StandIn
    }
}

impl Drop for StandIn {
    fn drop(&mut self) {
        speech::set_transcriber(None);
    }
}

/// A 16-bit mono WAV file of `samples` zeros at `rate`.
fn wav(rate: u32, samples: usize) -> Vec<u8> {
    let data = vec![0u8; samples * 2];
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

/// `POST /v1/audio/transcriptions` with `file` as the form's one field (or
/// no field at all).
async fn transcribe(file: Option<&[u8]>) -> (u16, Value) {
    let boundary = "speech-test-boundary";
    let mut body = Vec::new();
    if let Some(file) = file {
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(file);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/transcriptions")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap();
    let response = smartloop::api::app()
        .oneshot(request)
        .await
        .expect("the app answers");
    let status = response.status().as_u16();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("a readable body")
        .to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
#[serial]
async fn test_a_recording_is_answered_with_what_was_said() {
    let _stand_in = StandIn::counting();
    let (status, body) = transcribe(Some(&wav(16_000, 8_000))).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["text"], "heard 8000 samples");
}

#[tokio::test]
#[serial]
async fn test_a_recording_at_another_rate_reaches_whisper_at_its_own() {
    let _stand_in = StandIn::counting();
    let (status, body) = transcribe(Some(&wav(48_000, 48_000))).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["text"], "heard 16000 samples");
}

#[tokio::test]
#[serial]
async fn test_what_is_not_a_wav_file_is_refused_in_words() {
    let _stand_in = StandIn::counting();
    let (status, body) = transcribe(Some(b"OggS this is some other format")).await;
    assert_eq!(status, 400);
    assert_eq!(body["detail"], "The audio must be a WAV file.");
}

#[tokio::test]
#[serial]
async fn test_a_request_with_no_recording_is_a_validation_error() {
    let _stand_in = StandIn::counting();
    let (status, _) = transcribe(None).await;
    assert_eq!(status, 422);
}

#[tokio::test]
#[serial]
async fn test_a_failure_of_the_program_is_a_server_error_that_says_why() {
    speech::set_transcriber(Some(Arc::new(|_: &[f32]| {
        Err(speech::SpeechError::Failed("slp-speech stopped".into()))
    })));
    let _stand_in = StandIn;
    let (status, body) = transcribe(Some(&wav(16_000, 8_000))).await;
    assert_eq!(status, 500);
    assert_eq!(
        body["detail"],
        "Speech could not be transcribed: slp-speech stopped"
    );
}

#[tokio::test]
#[serial]
async fn test_status_says_speech_is_ready_when_it_is() {
    let _stand_in = StandIn::counting();
    let response = get("/v1/audio/status").await;
    assert_eq!(response.status_code(), 200);
    assert_eq!(response.json()["available"], true);
    assert_eq!(response.json()["model_ready"], true);
}

// ---------------------------------------------------------------------------
// Speech models: listing, downloading, cancelling, removing.
// ---------------------------------------------------------------------------

use sha2::{Digest, Sha256};
use smartloop::workspace::workspace::Workspace;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::shared::misc_isolation::IsolatedHome;

/// A temp home with a saved workspace, which is where downloads are kept.
fn speech_home() -> IsolatedHome {
    let home = IsolatedHome::new();
    Workspace::new("ws-speech").save().expect("save the workspace");
    home
}

/// A model of `body`, under an id and file of its own so tests don't meet.
fn fake_model(id: &str, body: &[u8]) -> &'static speech::SpeechModel {
    Box::leak(Box::new(speech::SpeechModel {
        id: Box::leak(id.to_string().into_boxed_str()),
        label: "Fake",
        kind: speech::Kind::Transcribe,
        file: Box::leak(format!("ggml-{id}.bin").into_boxed_str()),
        url: "",
        bytes: body.len() as u64,
        sha256: Box::leak(hex::encode(Sha256::digest(body)).into_boxed_str()),
        extras: &[],
    }))
}

async fn serving(file: &str, body: Vec<u8>) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(format!("/{file}")))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(body))
        .mount(&server)
        .await;
    server
}

#[tokio::test]
#[serial]
async fn test_a_download_is_kept_once_its_checksum_matches() {
    let _home = speech_home();
    let body = vec![7u8; 300_000];
    let model = fake_model("dl-ok", &body);
    let server = serving(model.file, body).await;
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let url = server.uri();
    let record = Arc::clone(&seen);
    let path = tokio::task::spawn_blocking(move || {
        speech::download_from(model, &[url], move |done, total| {
            record.lock().unwrap().push((done, total))
        })
    })
    .await
    .unwrap()
    .expect("downloads");
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 300_000);
    assert_eq!(speech::local_model_path(model), Some(path.clone()));
    assert_eq!(seen.lock().unwrap().last(), Some(&(300_000, 300_000)));
    assert!(!path.with_file_name(format!("{}.part", model.file)).exists());
}

#[tokio::test]
#[serial]
async fn test_a_file_that_does_not_match_is_dropped_for_the_next_source() {
    let _home = speech_home();
    let body = vec![1u8; 4096];
    let model = fake_model("dl-mirror", &body);
    let bad = serving(model.file, vec![2u8; 4096]).await;
    let good = serving(model.file, body).await;
    let sources = [bad.uri(), good.uri()];
    let path = tokio::task::spawn_blocking(move || speech::download_from(model, &sources, |_, _| {}))
        .await
        .unwrap()
        .expect("second source");
    assert_eq!(std::fs::read(path).unwrap(), vec![1u8; 4096]);
}

#[tokio::test]
#[serial]
async fn test_no_source_with_the_right_file_is_no_model_and_leaves_nothing() {
    let _home = speech_home();
    let model = fake_model("dl-none", b"the real thing");
    let bad = serving(model.file, b"something else".to_vec()).await;
    let url = bad.uri();
    let result = tokio::task::spawn_blocking(move || speech::download_from(model, &[url], |_, _| {}))
        .await
        .unwrap();
    assert_eq!(result, Err(speech::SpeechError::NoModel));
    let cached = speech::cached_path(model).expect("a workspace");
    assert!(!cached.exists());
    assert!(
        !cached
            .with_file_name(format!("{}.part", model.file))
            .exists()
    );
}

#[tokio::test]
#[serial]
async fn test_a_cancelled_download_stops_and_keeps_nothing() {
    let _home = speech_home();
    let body = vec![3u8; 2_000_000];
    let model = fake_model("dl-cancel", &body);
    let server = serving(model.file, body).await;
    let url = server.uri();
    let result = tokio::task::spawn_blocking(move || {
        speech::download_from(model, &[url], |done, _| {
            if done > 0 {
                speech::cancel_download("dl-cancel");
            }
        })
    })
    .await
    .unwrap();
    assert_eq!(result, Err(speech::SpeechError::Cancelled));
    assert!(!speech::is_downloading("dl-cancel"));
    assert!(speech::local_model_path(model).is_none());
}

#[tokio::test]
#[serial]
async fn test_the_models_on_offer_are_listed_smallest_first() {
    let _home = speech_home();
    let response = get("/v1/audio/models?kind=transcribe").await;
    assert_eq!(response.status_code(), 200);
    let models = response.json();
    let ids: Vec<&str> = models
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["base", "small", "large-v3-turbo"]);
    assert_eq!(models[0]["default"], true);
    assert_eq!(models[1]["default"], false);
    assert_eq!(models[1]["downloaded"], false);
    assert_eq!(models[1]["bytes"], 190_085_487);
}

async fn call(method: Method, uri: &str) -> (u16, Value) {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let response = smartloop::api::app()
        .oneshot(request)
        .await
        .expect("the app answers");
    let status = response.status().as_u16();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
#[serial]
async fn test_an_unknown_model_is_not_found_everywhere() {
    let _stand_in = StandIn::counting();
    for (verb, uri) in [
        (Method::GET, "/v1/audio/status?model=huge"),
        (Method::POST, "/v1/audio/prepare?model=huge"),
        (Method::POST, "/v1/audio/models/huge/download"),
        (Method::DELETE, "/v1/audio/models/huge/download"),
        (Method::DELETE, "/v1/audio/models/huge"),
    ] {
        let (status, body) = call(verb.clone(), uri).await;
        assert_eq!(status, 404, "{verb} {uri}: {body}");
    }
}

#[tokio::test]
#[serial]
async fn test_cancelling_what_is_not_downloading_says_so_and_removing_what_is_not_there_is_fine() {
    let _home = speech_home();
    let (status, body) = call(Method::DELETE, "/v1/audio/models/small/download").await;
    assert_eq!(status, 404);
    assert_eq!(body["detail"], "Small isn't downloading.");
    let (status, body) = call(Method::DELETE, "/v1/audio/models/small").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["downloaded"], false);
}

#[tokio::test]
#[serial]
async fn test_removing_a_downloaded_model_frees_it() {
    let _home = speech_home();
    let small = speech::find_model(Some("small")).unwrap();
    let cached = speech::cached_path(small).expect("a workspace");
    std::fs::create_dir_all(cached.parent().unwrap()).unwrap();
    std::fs::write(&cached, b"pretend").unwrap();
    let (status, _) = call(Method::DELETE, "/v1/audio/models/small").await;
    assert_eq!(status, 200);
    assert!(!cached.exists());
}

#[tokio::test]
#[serial]
async fn test_a_named_model_reaches_the_transcriber() {
    let _stand_in = StandIn::counting();
    let response = get("/v1/audio/status?model=small").await;
    assert_eq!(response.status_code(), 200);
    assert_eq!(response.json()["model_ready"], true);
}

#[tokio::test]
#[serial]
async fn test_the_read_aloud_models_are_listed_by_their_kind() {
    let _home = speech_home();
    let response = get("/v1/audio/models?kind=speak").await;
    let listed = response.json();
    let models = listed.as_array().unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0]["id"], "kokoro");
    assert_eq!(models[0]["kind"], "speak");
    assert_eq!(models[0]["default"], true);
    // The network, both dictionaries and the voice.
    assert_eq!(models[0]["bytes"], 86_033_585u64 + 3_000_469 + 3_099_517 + 28 * 522_240);
    let voices = models[0]["voices"].as_array().unwrap();
    assert_eq!(voices.len(), 28);
    let heart = voices.iter().find(|v| v["id"] == "af_heart").unwrap();
    assert_eq!(heart["name"], "Heart");
    assert_eq!(heart["accent"], "american");
    assert_eq!(heart["gender"], "female");
    assert_eq!(heart["default"], true);
    assert_eq!(voices.iter().filter(|v| v["default"] == true).count(), 1);
    assert_eq!(models[1]["voices"].as_array().unwrap().len(), 28);
    assert_eq!(models[1]["id"], "kokoro-hq");
    assert_eq!(models[1]["default"], false);
    assert_eq!(models[1]["bytes"], 325_532_232u64 + 3_000_469 + 3_099_517 + 28 * 522_240);

    let response = get("/v1/audio/models").await;
    let every = response.json();
    assert_eq!(every.as_array().unwrap().len(), 5);
    assert_eq!(get("/v1/audio/models?kind=sing").await.status_code(), 400);
}

/// Clears the read-aloud stand-in when a test ends.
struct SpeakerStandIn;

impl SpeakerStandIn {
    /// Answers with a tenth of a second of quiet per character, a word at a
    /// time.
    fn quiet() -> Self {
        speech::set_speaker(Some(Arc::new(|text: &str, on_chunk: &mut dyn FnMut(&[f32]) -> bool| {
            for word in text.split_whitespace() {
                if !on_chunk(&vec![0.0; word.chars().count() * 2_400]) {
                    break;
                }
            }
            Ok(())
        })));
        SpeakerStandIn
    }

    /// Reads without end until told to stop, then raises `stopped`.
    fn endless(stopped: Arc<std::sync::atomic::AtomicBool>) -> Self {
        speech::set_speaker(Some(Arc::new(move |_: &str, on_chunk: &mut dyn FnMut(&[f32]) -> bool| {
            for _ in 0..100_000 {
                if !on_chunk(&[0.0; 2_400]) {
                    stopped.store(true, std::sync::atomic::Ordering::SeqCst);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Ok(())
        })));
        SpeakerStandIn
    }
}

impl Drop for SpeakerStandIn {
    fn drop(&mut self) {
        speech::set_speaker(None);
    }
}

async fn speak(body: Value) -> (u16, Option<String>, Vec<u8>) {
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/speech")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = smartloop::api::app()
        .oneshot(request)
        .await
        .expect("the app answers");
    let status = response.status().as_u16();
    let kind = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, kind, bytes.to_vec())
}

#[tokio::test]
#[serial]
async fn test_text_is_read_aloud_into_a_wav_file() {
    let _stand_in = SpeakerStandIn::quiet();
    let (status, kind, body) = speak(serde_json::json!({"input": "Hello."})).await;
    assert_eq!(status, 200);
    assert_eq!(kind.as_deref(), Some("audio/wav"));
    assert_eq!(&body[..4], b"RIFF");
    // Six characters at 24 kHz, 16-bit, after the 44-byte header.
    assert_eq!(body.len(), 44 + 6 * 2_400 * 2);
}

#[tokio::test]
#[serial]
async fn test_what_cannot_be_read_aloud_says_why() {
    let _stand_in = SpeakerStandIn::quiet();
    let (status, _, _) = speak(serde_json::json!({"input": "   "})).await;
    assert_eq!(status, 400);
    let (status, _, _) = speak(serde_json::json!({"input": "Hi.", "voice": "nobody"})).await;
    assert_eq!(status, 400);
    let (status, _, _) = speak(serde_json::json!({"input": "Hi.", "model": "base"})).await;
    assert_eq!(status, 404);
    let (status, _, _) = speak(serde_json::json!({"input": "Hi.", "model": "huge"})).await;
    assert_eq!(status, 404);
}

/// Every file of `model` in the download cache, at its listed size (sparse).
fn pretend_downloaded(model: &speech::SpeechModel) -> Vec<std::path::PathBuf> {
    model
        .files()
        .iter()
        .map(|part| {
            let path = speech::cached_path(&speech::SpeechModel { file: part.file, ..*model }).unwrap();
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::File::create(&path).unwrap().set_len(part.bytes).unwrap();
            path
        })
        .collect()
}

#[tokio::test]
#[serial]
async fn test_removing_one_kokoro_keeps_what_the_other_shares() {
    let _home = speech_home();
    let kokoro = speech::find_model(Some("kokoro")).unwrap();
    let hq = speech::find_model(Some("kokoro-hq")).unwrap();
    let standard = pretend_downloaded(kokoro);
    let full = pretend_downloaded(hq);

    // The standard model is here, so only the full network goes.
    let (status, _) = call(Method::DELETE, "/v1/audio/models/kokoro-hq").await;
    assert_eq!(status, 200);
    assert!(!full[0].exists());
    assert!(standard.iter().all(|p| p.exists()));

    // With neither left, the dictionaries and voice go too.
    let (status, _) = call(Method::DELETE, "/v1/audio/models/kokoro").await;
    assert_eq!(status, 200);
    assert!(standard.iter().all(|p| !p.exists()));
}

#[tokio::test]
#[serial]
async fn test_pcm_is_streamed_a_piece_at_a_time() {
    let _stand_in = SpeakerStandIn::quiet();
    let (status, kind, body) = speak(serde_json::json!({"input": "Hello there.", "response_format": "pcm"})).await;
    assert_eq!(status, 200);
    assert_eq!(kind.as_deref(), Some("audio/pcm"));
    // "Hello" and "there." at 24 kHz, 16-bit, with no header.
    assert_eq!(body.len(), (5 + 6) * 2_400 * 2);
}

#[tokio::test]
#[serial]
async fn test_a_speed_or_format_not_taken_says_so() {
    let _stand_in = SpeakerStandIn::quiet();
    let (status, _, _) = speak(serde_json::json!({"input": "Hi.", "response_format": "mp3"})).await;
    assert_eq!(status, 400);
    let (status, _, _) = speak(serde_json::json!({"input": "Hi.", "speed": 5.0})).await;
    assert_eq!(status, 400);
    // OpenAI's range is taken, and so is its instructions field.
    let (status, _, _) = speak(serde_json::json!({"input": "Hi.", "speed": 3.0, "instructions": "Cheerful."})).await;
    assert_eq!(status, 200);
}

#[tokio::test]
#[serial]
async fn test_a_failure_before_the_first_sentence_is_an_error_not_a_stream() {
    let _stand_in = SpeakerStandIn::quiet();
    let (status, _, _) = speak(serde_json::json!({"input": "Hi.", "voice": "nobody", "response_format": "pcm"})).await;
    assert_eq!(status, 400);
}

#[tokio::test]
#[serial]
async fn test_a_client_that_goes_stops_the_reading() {
    let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _stand_in = SpeakerStandIn::endless(Arc::clone(&stopped));
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/speech")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::json!({"input": "On and on.", "response_format": "pcm"}).to_string()))
        .unwrap();
    let response = smartloop::api::app().oneshot(request).await.expect("the app answers");
    assert_eq!(response.status().as_u16(), 200);
    let mut body = response.into_body();
    assert!(body.frame().await.is_some(), "a first piece arrives");
    drop(body);
    for _ in 0..200 {
        if stopped.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("the reading went on after the client left");
}
