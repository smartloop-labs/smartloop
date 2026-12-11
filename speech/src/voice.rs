//! Text to speech with Kokoro-82M (Apache-2.0), run by ONNX Runtime.
//!
//! From ScreenForge's `sf-tts`: each sentence is turned into phonemes with
//! misaki's dictionaries (see [`crate::g2p`]), synthesised at 24 kHz with a
//! voice's style vectors, trimmed, and joined with a short pause.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::g2p;

pub const SAMPLE_RATE: u32 = 24_000;

/// Pause between sentences, and after a paragraph (a blank line) (s).
const SENTENCE_GAP: f64 = 0.22;
const PARAGRAPH_GAP: f64 = 0.45;
/// Kokoro reads at most 510 phonemes at once; sentences longer than this are split.
const MAX_PHONEMES: usize = 400;
/// Peak level of each sentence read.
const PEAK: f32 = 0.89;

/// Kokoro's phoneme ids (from the model's `config.json`).
const VOCAB: &str = include_str!("vocab.json");

pub struct Kokoro {
    session: ort::session::Session,
    dict: g2p::Dict,
    vocab: std::collections::HashMap<char, i64>,
}

impl Kokoro {
    /// Load the model and the two dictionaries (`us_gold`, then `us_silver`).
    pub fn load(model: &Path, gold: &Path, silver: &Path) -> Result<Kokoro> {
        let read = |p: &Path| std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()));
        let dict = g2p::Dict::from_json(&read(gold)?, &read(silver)?)?;
        let vocab: serde_json::Map<String, serde_json::Value> = serde_json::from_str(VOCAB)?;
        let vocab = vocab.into_iter().filter_map(|(k, v)| Some((k.chars().next()?, v.as_i64()?))).collect();
        let env = ort::init().with_name("slp-speech").build().map_err(|e| anyhow::anyhow!("starting ONNX Runtime: {e}"))?;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
        let session = ort::session::Session::builder(&env)
            .and_then(|b| b.with_intra_threads(threads).map_err(Into::into))
            .and_then(|mut b| b.commit_from_file(model))
            .map_err(|e| anyhow::anyhow!("loading the voice model: {e}"))?;
        Ok(Kokoro { session, dict, vocab })
    }

    /// Read `text` aloud with the voice in `style` at `speed` (1 = normal),
    /// all of it at once.
    pub fn speak(&mut self, text: &str, style: &Path, speed: f32) -> Result<Vec<f32>> {
        let mut samples = Vec::new();
        self.speak_each(text, style, speed, |chunk| {
            samples.extend(chunk);
            true
        })?;
        Ok(samples)
    }

    /// Read `text` aloud a sentence at a time, handing each to `on_chunk` as
    /// soon as it is made, the pause before it included.  Blank lines are
    /// longer pauses.  `on_chunk` answers whether to go on; the answer is
    /// whether every sentence was read.
    pub fn speak_each(
        &mut self,
        text: &str,
        style: &Path,
        speed: f32,
        mut on_chunk: impl FnMut(Vec<f32>) -> bool,
    ) -> Result<bool> {
        let styles = read_styles(style)?;
        let gap = |s: f64| (s * SAMPLE_RATE as f64) as usize;
        let mut pause = 0;
        let mut any = false;
        for paragraph in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
            if any {
                pause = gap(PARAGRAPH_GAP);
            }
            for sentence in sentences(paragraph) {
                for phrase in split_long(self.dict.phrase(&sentence)) {
                    if phrase.is_empty() {
                        continue;
                    }
                    let audio = trim(self.synthesize(&phrase.phonemes, &styles, speed)?);
                    let mut chunk = vec![0f32; pause];
                    chunk.extend(level(audio));
                    any = true;
                    if !on_chunk(chunk) {
                        return Ok(false);
                    }
                    pause = gap(SENTENCE_GAP);
                }
            }
        }
        if !any {
            bail!("there is nothing to say in the text");
        }
        Ok(true)
    }

    fn synthesize(&mut self, phonemes: &str, styles: &[f32], speed: f32) -> Result<Vec<f32>> {
        let mut ids: Vec<i64> = vec![0];
        ids.extend(phonemes.chars().filter_map(|c| self.vocab.get(&c).copied()));
        ids.push(0);
        // A style vector per phoneme count.
        let rows = styles.len() / 256;
        let row = (ids.len() - 2).saturating_sub(1).min(rows.saturating_sub(1));
        let style = styles[row * 256..(row + 1) * 256].to_vec();
        let n = ids.len();
        let inputs = ort::inputs![
            "input_ids" => ort::value::Tensor::from_array(([1usize, n], ids))?,
            "style" => ort::value::Tensor::from_array(([1usize, 256], style))?,
            "speed" => ort::value::Tensor::from_array(([1usize], vec![speed]))?,
        ];
        let out = self.session.run(inputs)?;
        let (_, wave) = out["waveform"].try_extract_tensor::<f32>()?;
        Ok(wave.to_vec())
    }
}

/// A voice file: 510 style vectors of 256 floats (little-endian f32).
fn read_styles(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() % (256 * 4) != 0 || bytes.is_empty() {
        bail!("{} is not a voice file", path.display());
    }
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Sentences of a paragraph, each with its closing punctuation.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(if c == '\n' { ' ' } else { c });
        // "1.5" and "e.g." are not ends; a stop followed by a space or the end is.
        if matches!(c, '.' | '!' | '?') && chars.get(i + 1).is_none_or(|n| n.is_whitespace() || *n == '"' || *n == '”') {
            let s = cur.trim().to_string();
            if !s.is_empty() {
                out.push(s);
            }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// A phrase too long for the model, cut between words (at a comma when there is one).
fn split_long(p: g2p::Phrase) -> Vec<g2p::Phrase> {
    if p.len() <= MAX_PHONEMES || p.words.len() < 2 {
        return vec![p];
    }
    let chars: Vec<char> = p.phonemes.chars().collect();
    let half = p.len() / 2;
    // The word end nearest the middle, preferring one before a comma.
    let cut = p.words[..p.words.len() - 1]
        .iter()
        .enumerate()
        .min_by_key(|(_, (c, r))| (r.end as i64 - half as i64).unsigned_abs() / if c.ends_with(',') { 4 } else { 1 })
        .map(|(i, _)| i)
        .unwrap_or(0);
    let end = p.words[cut + 1].1.start;
    let left_words: Vec<_> = p.words[..=cut].to_vec();
    let right_words: Vec<_> = p.words[cut + 1..].iter().map(|(c, r)| (c.clone(), r.start - end..r.end - end)).collect();
    let left = g2p::Phrase { phonemes: chars[..end].iter().collect::<String>().trim_end().to_string(), words: left_words };
    let right = g2p::Phrase { phonemes: chars[end..].iter().collect(), words: right_words };
    let mut out = split_long(left);
    out.extend(split_long(right));
    out
}

/// A sentence brought to [`PEAK`]: each is levelled on its own, since what
/// follows isn't made yet when it is sent.
fn level(mut audio: Vec<f32>) -> Vec<f32> {
    let peak = audio.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    audio.iter_mut().for_each(|v| *v *= PEAK / peak);
    audio
}

/// Cut the silence around a sentence, keeping a little.
fn trim(audio: Vec<f32>) -> Vec<f32> {
    const QUIET: f32 = 1e-3;
    let keep = |ms: f64| (ms * SAMPLE_RATE as f64 / 1000.0) as usize;
    let first = audio.iter().position(|v| v.abs() > QUIET).unwrap_or(0);
    let last = audio.iter().rposition(|v| v.abs() > QUIET).unwrap_or(audio.len().saturating_sub(1));
    let start = first.saturating_sub(keep(30.0));
    let end = (last + keep(60.0)).min(audio.len());
    audio[start..end.max(start)].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_end_at_stops_not_inside_numbers() {
        assert_eq!(sentences("It runs at 1.5x. Really? Yes!\nDone"), ["It runs at 1.5x.", "Really?", "Yes!", "Done"]);
    }
}
