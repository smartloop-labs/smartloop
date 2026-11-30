//! Reads a GGUF file's metadata header without loading the model.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

/// Arrays longer than this keep only their length (vocab tables, merges);
/// per-layer arrays are far shorter.
const MAX_KEPT_ARRAY_LEN: u64 = 4096;

/// A metadata string longer than this is a corrupt header.
const MAX_STRING_LEN: u64 = 1 << 30;

const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;

/// One metadata value. Integer widths and bools all read as `Int`.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Int(i64),
    Float(f64),
    Str(String),
    IntArray(Vec<i64>),
    FloatArray(Vec<f64>),
    /// A string, nested or overlong array, kept only as its length.
    ArrayLen(u64),
}

/// The key/value metadata of a GGUF file.
#[derive(Debug, Clone, Default)]
pub struct GgufHeader {
    values: HashMap<String, GgufValue>,
}

impl GgufHeader {
    /// Parse the header of the GGUF at `path`; `None` if it is missing,
    /// truncated, or not GGUF v2+.
    pub fn read(path: &str) -> Option<Self> {
        let file = File::open(path).ok()?;
        Self::parse(&mut BufReader::new(file))
    }

    fn parse<R: Read + Seek>(r: &mut R) -> Option<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).ok()?;
        if &magic != b"GGUF" {
            return None;
        }
        // GGUF v1 used 32-bit counts; nothing we ship is that old.
        if read_u32(r)? < 2 {
            return None;
        }
        let _tensor_count = read_u64(r)?;
        let kv_count = read_u64(r)?;
        let mut values = HashMap::new();
        for _ in 0..kv_count {
            let key = String::from_utf8_lossy(&read_bytes(r)?).into_owned();
            let ty = read_u32(r)?;
            values.insert(key, read_value(r, ty)?);
        }
        Some(Self { values })
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.values.get(key)
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }

    /// An integer (or bool) scalar.
    pub fn int(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            GgufValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// A numeric scalar of any type.
    pub fn float(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            GgufValue::Int(v) => Some(*v as f64),
            GgufValue::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// An integer (or bool) array.
    pub fn int_array(&self, key: &str) -> Option<&[i64]> {
        match self.get(key)? {
            GgufValue::IntArray(v) => Some(v),
            _ => None,
        }
    }

    /// Element count of any array value.
    pub fn array_len(&self, key: &str) -> Option<u64> {
        match self.get(key)? {
            GgufValue::IntArray(v) => Some(v.len() as u64),
            GgufValue::FloatArray(v) => Some(v.len() as u64),
            GgufValue::ArrayLen(n) => Some(*n),
            _ => None,
        }
    }

    /// `general.architecture`, e.g. `qwen35`.
    pub fn arch(&self) -> Option<&str> {
        self.str("general.architecture")
    }

    /// An `{arch}.{suffix}` key, e.g. `arch_key("block_count")`.
    pub fn arch_key(&self, suffix: &str) -> Option<&GgufValue> {
        self.get(&format!("{}.{suffix}", self.arch()?))
    }

    pub fn arch_int(&self, suffix: &str) -> Option<i64> {
        self.int(&format!("{}.{suffix}", self.arch()?))
    }

    pub fn arch_int_array(&self, suffix: &str) -> Option<&[i64]> {
        self.int_array(&format!("{}.{suffix}", self.arch()?))
    }
}

fn read_u32(r: &mut impl Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_bytes(r: &mut impl Read) -> Option<Vec<u8>> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).ok()?;
    Some(buf)
}

/// Byte width of a fixed-size GGUF value type.
fn scalar_size(ty: u32) -> Option<usize> {
    Some(match ty {
        0 | 1 | 7 => 1, // u8, i8, bool
        2 | 3 => 2,     // u16, i16
        4..=6 => 4,     // u32, i32, f32
        10..=12 => 8,   // u64, i64, f64
        _ => return None,
    })
}

fn is_float(ty: u32) -> bool {
    matches!(ty, 6 | 12)
}

/// Decode one little-endian fixed-size value of type `ty` from `b`.
fn decode_scalar(ty: u32, b: &[u8]) -> Option<GgufValue> {
    Some(match ty {
        0 | 7 => GgufValue::Int(i64::from(b[0])),
        1 => GgufValue::Int(i64::from(b[0] as i8)),
        2 => GgufValue::Int(i64::from(u16::from_le_bytes(b.try_into().ok()?))),
        3 => GgufValue::Int(i64::from(i16::from_le_bytes(b.try_into().ok()?))),
        4 => GgufValue::Int(i64::from(u32::from_le_bytes(b.try_into().ok()?))),
        5 => GgufValue::Int(i64::from(i32::from_le_bytes(b.try_into().ok()?))),
        6 => GgufValue::Float(f64::from(f32::from_le_bytes(b.try_into().ok()?))),
        10 => GgufValue::Int(i64::try_from(u64::from_le_bytes(b.try_into().ok()?)).unwrap_or(i64::MAX)),
        11 => GgufValue::Int(i64::from_le_bytes(b.try_into().ok()?)),
        12 => GgufValue::Float(f64::from_le_bytes(b.try_into().ok()?)),
        _ => return None,
    })
}

fn read_value<R: Read + Seek>(r: &mut R, ty: u32) -> Option<GgufValue> {
    match ty {
        TYPE_STRING => Some(GgufValue::Str(String::from_utf8_lossy(&read_bytes(r)?).into_owned())),
        TYPE_ARRAY => read_array(r),
        other => {
            let size = scalar_size(other)?;
            let mut b = [0u8; 8];
            r.read_exact(&mut b[..size]).ok()?;
            decode_scalar(other, &b[..size])
        }
    }
}

fn read_array<R: Read + Seek>(r: &mut R) -> Option<GgufValue> {
    let item_ty = read_u32(r)?;
    let count = read_u64(r)?;
    let Some(size) = scalar_size(item_ty) else {
        for _ in 0..count {
            skip_value(r, item_ty)?;
        }
        return Some(GgufValue::ArrayLen(count));
    };
    let bytes = usize::try_from(count).ok()?.checked_mul(size)?;
    if count > MAX_KEPT_ARRAY_LEN {
        r.seek(SeekFrom::Current(i64::try_from(bytes).ok()?)).ok()?;
        return Some(GgufValue::ArrayLen(count));
    }
    let mut buf = vec![0u8; bytes];
    r.read_exact(&mut buf).ok()?;
    let items = buf.chunks_exact(size).map(|b| decode_scalar(item_ty, b));
    if is_float(item_ty) {
        let floats = items
            .map(|v| match v? {
                GgufValue::Float(f) => Some(f),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Some(GgufValue::FloatArray(floats))
    } else {
        let ints = items
            .map(|v| match v? {
                GgufValue::Int(i) => Some(i),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Some(GgufValue::IntArray(ints))
    }
}

fn skip_value<R: Read + Seek>(r: &mut R, ty: u32) -> Option<()> {
    match ty {
        TYPE_STRING => {
            let len = read_u64(r)?;
            r.seek(SeekFrom::Current(i64::try_from(len).ok()?)).ok()?;
        }
        TYPE_ARRAY => {
            read_array(r)?;
        }
        other => {
            let size = scalar_size(other)?;
            r.seek(SeekFrom::Current(size as i64)).ok()?;
        }
    }
    Some(())
}

#[doc(hidden)]
pub mod test_support {
    //! Builds synthetic GGUF headers for tests.

    pub enum V<'a> {
        U32(u32),
        F32(f32),
        Str(&'a str),
        U32s(&'a [u32]),
        I32s(&'a [i32]),
        Bools(&'a [bool]),
        Strs(&'a [&'a str]),
    }

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn array_head(out: &mut Vec<u8>, item_ty: u32, n: usize) {
        out.extend(9u32.to_le_bytes());
        out.extend(item_ty.to_le_bytes());
        out.extend((n as u64).to_le_bytes());
    }

    /// Serialise `kvs` as a GGUF v3 header with no tensors.
    pub fn header(kvs: &[(&str, V)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((kvs.len() as u64).to_le_bytes());
        for (key, value) in kvs {
            string(&mut out, key);
            match value {
                V::U32(v) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                V::F32(v) => {
                    out.extend(6u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                V::Str(s) => {
                    out.extend(8u32.to_le_bytes());
                    string(&mut out, s);
                }
                V::U32s(vs) => {
                    array_head(&mut out, 4, vs.len());
                    vs.iter().for_each(|v| out.extend(v.to_le_bytes()));
                }
                V::I32s(vs) => {
                    array_head(&mut out, 5, vs.len());
                    vs.iter().for_each(|v| out.extend(v.to_le_bytes()));
                }
                V::Bools(vs) => {
                    array_head(&mut out, 7, vs.len());
                    vs.iter().for_each(|v| out.push(u8::from(*v)));
                }
                V::Strs(vs) => {
                    array_head(&mut out, 8, vs.len());
                    vs.iter().for_each(|s| string(&mut out, s));
                }
            }
        }
        out
    }

    /// Write `bytes` to a temp file that lives as long as the handle.
    pub fn temp_gguf(bytes: &[u8]) -> tempfile::NamedTempFile {
        use std::io::Write;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(bytes).unwrap();
        file
    }

    /// Write a GGUF at `path` whose model costs 128KiB of KV cache per
    /// token (0.5GB per 4096) and nothing else, padded to `size_bytes` to
    /// stand in for its weights.
    pub fn write_flat_gguf(path: &std::path::Path, size_bytes: u64) {
        use std::io::Write;
        let bytes = header(&[
            ("general.architecture", V::Str("llama")),
            ("llama.block_count", V::U32(1)),
            // No query heads, so no KQ tile is charged without flash attention.
            ("llama.attention.head_count", V::U32(0)),
            ("llama.attention.head_count_kv", V::U32(1)),
            ("llama.attention.key_length", V::U32(32768)),
            ("llama.attention.value_length", V::U32(32768)),
        ]);
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len(size_bytes.max(bytes.len() as u64)).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{header, temp_gguf, V};
    use super::*;

    #[test]
    fn reads_scalars_and_short_arrays() {
        let long: Vec<i32> = (0..5000).collect();
        let file = temp_gguf(&header(&[
            ("tokenizer.ggml.tokens", V::Strs(&["a", "bc", "d"])),
            ("tokenizer.ggml.token_type", V::I32s(&long)),
            ("general.architecture", V::Str("gemma4")),
            ("gemma4.block_count", V::U32(6)),
            ("gemma4.rope.freq_base", V::F32(10000.0)),
            ("gemma4.attention.head_count_kv", V::U32s(&[8, 8, 1])),
            ("gemma4.attention.sliding_window_pattern", V::Bools(&[true, true, false])),
        ]));
        let h = GgufHeader::read(file.path().to_str().unwrap()).unwrap();

        assert_eq!(h.arch(), Some("gemma4"));
        assert_eq!(h.arch_int("block_count"), Some(6));
        assert_eq!(h.float("gemma4.rope.freq_base"), Some(10000.0));
        assert_eq!(h.float("gemma4.block_count"), Some(6.0));
        assert_eq!(h.arch_int_array("attention.head_count_kv"), Some(&[8, 8, 1][..]));
        assert_eq!(h.arch_int_array("attention.sliding_window_pattern"), Some(&[1, 1, 0][..]));
        assert_eq!(h.array_len("tokenizer.ggml.tokens"), Some(3));
        assert_eq!(h.array_len("tokenizer.ggml.token_type"), Some(5000));
        assert_eq!(h.int_array("tokenizer.ggml.token_type"), None);
        assert_eq!(h.int("gemma4.missing"), None);
    }

    #[test]
    fn rejects_non_gguf_and_truncated_files() {
        assert!(GgufHeader::read("/nonexistent").is_none());
        let not_gguf = temp_gguf(b"GGML\x03\0\0\0");
        assert!(GgufHeader::read(not_gguf.path().to_str().unwrap()).is_none());
        let mut bytes = header(&[("general.architecture", V::Str("llama"))]);
        bytes.truncate(bytes.len() - 2);
        let truncated = temp_gguf(&bytes);
        assert!(GgufHeader::read(truncated.path().to_str().unwrap()).is_none());
    }
}
