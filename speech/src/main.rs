//! Speech to text, and text to speech, one model each, over a pipe.
//!
//! `slp-speech --model <ggml file>` loads the model, writes `{"ready":true}`
//! and then answers requests until its input closes.  A request is a count of
//! samples (u32, little endian) followed by that many samples (f32, little
//! endian, mono, 16 kHz); the answer is one line of JSON, `{"text":…,"ms":…}`
//! or `{"error":…}`.  Nothing else is written to stdout.
//!
//! `--wav <file>` transcribes one 16 kHz mono 16-bit file instead and exits:
//! for measuring, and for checking a build by hand.
//!
//! `slp-speech --voice <kokoro onnx> --dict <us_gold> --dict <us_silver>`
//! reads aloud instead (see [`voice`]).  It writes `{"ready":true}` too; a
//! request is one line of JSON, `{"text":…,"style":<voice file>,"speed":1.0}`,
//! answered a sentence at a time: a line `{"samples":N,"last":false}` followed
//! by N samples (f32, little endian, mono, 24 kHz) for each, then
//! `{"samples":0,"last":true,"ms":…}`.  A line `{"cancel":true}` sent while
//! it reads stops it after the sentence in hand, and the closing line says
//! `"cancelled":true`; one that arrives after the closing line is ignored.
//! A failure is `{"error":…}`, which also ends the request.  `--say <text>
//! --style <voice file> --out <wav>` reads one text into a file and exits.

mod g2p;
mod voice;

use std::io::{self, BufRead, BufWriter, Read, Write};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;

use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

/// The most a request may carry: Whisper reads thirty seconds at a time, and
/// the caller settles a sentence long before that.
const MAX_SAMPLES: usize = 16_000 * 120;

/// The longest text one request may carry, in bytes.
const MAX_TEXT: usize = 64 * 1024;

fn main() {
    let mut model = None;
    let mut wav = None;
    let mut voice_model = None;
    let mut dicts = Vec::new();
    let mut say_text = None;
    let mut style = None;
    let mut out_path = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = args.next(),
            "--wav" => wav = args.next(),
            "--voice" => voice_model = args.next(),
            "--dict" => dicts.extend(args.next()),
            "--say" => say_text = args.next(),
            "--style" => style = args.next(),
            "--out" => out_path = args.next(),
            _ => {}
        }
    }
    if let Some(voice_model) = voice_model {
        let [gold, silver] = dicts.as_slice() else {
            eprintln!("usage: slp-speech --voice <onnx> --dict <us_gold> --dict <us_silver>");
            std::process::exit(2);
        };
        return speak_main(&voice_model, gold, silver, say_text, style, out_path);
    }
    let Some(model) = model else {
        eprintln!("usage: slp-speech --model <ggml file> [--wav <16 kHz mono wav>]");
        eprintln!("       slp-speech --voice <onnx> --dict <us_gold> --dict <us_silver> [--say <text> --style <voice> --out <wav>]");
        std::process::exit(2);
    };

    // whisper.cpp narrates to stderr; routed to a logger nobody installed, it is quiet.
    whisper_rs::install_logging_hooks();
    let started = Instant::now();
    let context = match WhisperContext::new_with_params(&model, WhisperContextParameters::default())
    {
        Ok(context) => context,
        Err(e) => fail(&format!("could not load {model}: {e}")),
    };
    let mut state = match context.create_state() {
        Ok(state) => state,
        Err(e) => fail(&format!("could not start the model: {e}")),
    };

    if let Some(path) = wav {
        let samples = read_wav(&path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
        eprintln!("loaded in {} ms", started.elapsed().as_millis());
        for pass in 1..=3 {
            let at = Instant::now();
            let text = transcribe(&mut state, &samples).unwrap_or_else(|e| fail(&e));
            eprintln!(
                "pass {pass}: {} ms for {:.1} s",
                at.elapsed().as_millis(),
                samples.len() as f32 / 16_000.0
            );
            if pass == 3 {
                println!("{text}");
            }
        }
        return;
    }

    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut out = BufWriter::new(io::stdout().lock());
    say(&mut out, "{\"ready\":true}");
    loop {
        let mut count = [0u8; 4];
        if input.read_exact(&mut count).is_err() {
            return; // the framework closed the pipe: nothing more to hear
        }
        let count = u32::from_le_bytes(count) as usize;
        if count > MAX_SAMPLES {
            say(&mut out, &error("the recording is too long"));
            return; // the stream can't be trusted past a count that size
        }
        let mut bytes = vec![0u8; count * 4];
        if input.read_exact(&mut bytes).is_err() {
            return;
        }
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let at = Instant::now();
        match transcribe(&mut state, &samples) {
            Ok(text) => say(
                &mut out,
                &format!(
                    "{{\"text\":{},\"ms\":{}}}",
                    quote(&text),
                    at.elapsed().as_millis()
                ),
            ),
            Err(e) => say(&mut out, &error(&e)),
        }
    }
}

/// Read aloud: one text from `--say`, or requests over the pipe.
fn speak_main(
    model: &str,
    gold: &str,
    silver: &str,
    say_text: Option<String>,
    style: Option<String>,
    out_path: Option<String>,
) {
    let started = Instant::now();
    let mut kokoro = voice::Kokoro::load(Path::new(model), Path::new(gold), Path::new(silver))
        .unwrap_or_else(|e| fail(&format!("could not load {model}: {e}")));

    if let Some(text) = say_text {
        let (Some(style), Some(out_path)) = (style, out_path) else {
            fail("--say needs --style <voice file> and --out <wav>");
        };
        eprintln!("loaded in {} ms", started.elapsed().as_millis());
        let at = Instant::now();
        let samples = kokoro
            .speak(&text, Path::new(&style), 1.0)
            .unwrap_or_else(|e| fail(&e.to_string()));
        let seconds = samples.len() as f32 / voice::SAMPLE_RATE as f32;
        eprintln!("{} ms for {seconds:.1} s", at.elapsed().as_millis());
        write_wav(&out_path, &samples).unwrap_or_else(|e| fail(&format!("{out_path}: {e}")));
        return;
    }

    // Lines are read on a thread of their own, so a cancel can be heard
    // while a request is being read aloud.
    let (lines, incoming) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { return };
            if lines.send(line).is_err() {
                return;
            }
        }
    });
    let mut pending: VecDeque<String> = VecDeque::new();
    let mut out = BufWriter::new(io::stdout().lock());
    say(&mut out, "{\"ready\":true}");
    loop {
        let line = match pending.pop_front() {
            Some(line) => line,
            None => match incoming.recv() {
                Ok(line) => line,
                Err(_) => return, // the framework closed the pipe
            },
        };
        if line.len() > MAX_TEXT {
            say(&mut out, &error("the text is too long"));
            continue;
        }
        let request: serde_json::Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                say(&mut out, &error(&format!("unreadable request: {e}")));
                continue;
            }
        };
        // A cancel for a request that has already ended.
        if request.get("cancel").is_some() {
            continue;
        }
        let text = request.get("text").and_then(|v| v.as_str()).unwrap_or("");
        let Some(style) = request.get("style").and_then(|v| v.as_str()) else {
            say(&mut out, &error("no voice was given"));
            continue;
        };
        let speed = request.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let at = Instant::now();
        let mut cancelled = false;
        let outcome = kokoro.speak_each(text, Path::new(style), speed.clamp(0.5, 2.0), |chunk| {
            say(&mut out, &format!("{{\"samples\":{},\"last\":false}}", chunk.len()));
            let mut bytes = Vec::with_capacity(chunk.len() * 4);
            for s in &chunk {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            let _ = out.write_all(&bytes);
            let _ = out.flush();
            // Anything other than a cancel waits for its turn.
            while let Ok(line) = incoming.try_recv() {
                if serde_json::from_str::<serde_json::Value>(line.trim())
                    .is_ok_and(|v| v.get("cancel").is_some())
                {
                    cancelled = true;
                } else {
                    pending.push_back(line);
                }
            }
            !cancelled
        });
        match outcome {
            Ok(_) => say(
                &mut out,
                &format!(
                    "{{\"samples\":0,\"last\":true,\"cancelled\":{cancelled},\"ms\":{}}}",
                    at.elapsed().as_millis()
                ),
            ),
            Err(e) => say(&mut out, &error(&e.to_string())),
        }
    }
}

/// Write mono 24 kHz samples as a 16-bit WAV file.
fn write_wav(path: &str, samples: &[f32]) -> io::Result<()> {
    let rate = voice::SAMPLE_RATE;
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, out)
}

/// What `samples` say.  No language is given: Whisper hears which one it is.
fn transcribe(state: &mut WhisperState, samples: &[f32]) -> Result<String, String> {
    if samples.is_empty() {
        return Ok(String::new());
    }
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_language(Some("auto"));
    params.set_n_threads(std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) as i32);
    // Each request is a sentence of its own; the one before is not context.
    params.set_no_context(true);
    params.set_suppress_blank(true);
    // "[BLANK_AUDIO]", "(music)": not something said.
    params.set_suppress_nst(true);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    state.full(params, samples).map_err(|e| e.to_string())?;

    let mut text = String::new();
    for i in 0..state.full_n_segments() {
        if let Some(segment) = state.get_segment(i) {
            text.push_str(&segment.to_str_lossy().map_err(|e| e.to_string())?);
        }
    }
    Ok(text.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// The samples of a 16 kHz mono 16-bit PCM file.
fn read_wav(path: &str) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let size = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]])
            as usize;
        let body = at + 8;
        if &bytes[at..at + 4] == b"data" {
            let end = (body + size).min(bytes.len());
            return Ok(bytes[body..end]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .collect());
        }
        at = body + size + (size & 1);
    }
    Err("no audio in the file".into())
}

fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn error(why: &str) -> String {
    format!("{{\"error\":{}}}", quote(why))
}

fn say(out: &mut impl Write, line: &str) {
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn fail(why: &str) -> ! {
    println!("{}", error(why));
    std::process::exit(1);
}
