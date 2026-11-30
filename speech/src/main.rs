//! Speech to text, one model, over a pipe.
//!
//! `slp-speech --model <ggml file>` loads the model, writes `{"ready":true}`
//! and then answers requests until its input closes.  A request is a count of
//! samples (u32, little endian) followed by that many samples (f32, little
//! endian, mono, 16 kHz); the answer is one line of JSON, `{"text":…,"ms":…}`
//! or `{"error":…}`.  Nothing else is written to stdout.
//!
//! `--wav <file>` transcribes one 16 kHz mono 16-bit file instead and exits:
//! for measuring, and for checking a build by hand.

use std::io::{self, BufWriter, Read, Write};
use std::time::Instant;

use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

/// The most a request may carry: Whisper reads thirty seconds at a time, and
/// the caller settles a sentence long before that.
const MAX_SAMPLES: usize = 16_000 * 120;

fn main() {
    let mut model = None;
    let mut wav = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = args.next(),
            "--wav" => wav = args.next(),
            _ => {}
        }
    }
    let Some(model) = model else {
        eprintln!("usage: slp-speech --model <ggml file> [--wav <16 kHz mono wav>]");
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
