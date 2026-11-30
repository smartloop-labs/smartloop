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
