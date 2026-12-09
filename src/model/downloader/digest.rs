//! Checking a downloaded file against the digest its server published.
//!
//! Single-part objects carry their MD5 as the ETag.  Objects uploaded in
//! parts (S3, R2, GCS XML multipart) carry `"<md5>-<n>"` instead: the MD5 of
//! the n part digests concatenated.  Reproducing that needs the part size,
//! which is not published, so it is worked out from the file size and part
//! count.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use md5::{Digest, Md5};
use parking_lot::Mutex;

use crate::model::downloader::artifact_downloader::{CHUNK_SIZE, DownloadError, DownloadResult};
use crate::model::downloader::cancellation::CancelToken;

const MIB: u64 = 1024 * 1024;

/// Part sizes uploaders commonly use, tried when matching a multipart ETag.
pub const PART_SIZE_CANDIDATES: &[u64] =
    &[5 * MIB, 8 * MIB, 10 * MIB, 15 * MIB, 16 * MIB, 32 * MIB, 64 * MIB, 100 * MIB, 128 * MIB, 256 * MIB, 512 * MIB];

/// The digest a server published for an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteDigest {
    /// Hex MD5 of the whole object.
    Md5(String),
    /// Hex MD5 of the concatenated part MD5s, and the part count.
    Multipart { md5: String, parts: u64 },
}

impl RemoteDigest {
    /// Read a digest from a strong ETag (quoted or not); `None` for a weak
    /// one or anything else.
    pub fn from_etag(etag: &str) -> Option<Self> {
        let etag = etag.trim();
        if etag.starts_with("W/") {
            return None;
        }
        let etag = etag.trim_matches('"');
        let is_md5 = |s: &str| s.len() == 32 && s.chars().all(|c| c.is_ascii_hexdigit());
        if is_md5(etag) {
            return Some(Self::Md5(etag.to_lowercase()));
        }
        let (md5, parts) = etag.split_once('-')?;
        let parts: u64 = parts.parse().ok()?;
        (is_md5(md5) && parts > 0).then(|| Self::Multipart { md5: md5.to_lowercase(), parts })
    }
}

impl std::fmt::Display for RemoteDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Md5(md5) => write!(f, "{md5}"),
            Self::Multipart { md5, parts } => write!(f, "{md5}-{parts}"),
        }
    }
}

/// The part sizes that cut `size` bytes into exactly `parts` parts: the
/// common ones, plus the even split rounded up to a whole MiB.
pub fn part_sizes(size: u64, parts: u64) -> Vec<u64> {
    if size == 0 || parts == 0 {
        return Vec::new();
    }
    let even = size.div_ceil(parts).div_ceil(MIB) * MIB;
    let mut sizes: Vec<u64> =
        PART_SIZE_CANDIDATES.iter().copied().chain([even]).filter(|ps| size.div_ceil(*ps) == parts).collect();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

/// What checking a file against a [`RemoteDigest`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Match,
    /// The digest computed locally (for a multipart ETag, under the first
    /// part size tried).
    Mismatch { got: String },
    /// No part size reproduces the ETag's part count, so it can't be checked.
    Unverifiable,
}

/// Most threads hashing one file's parts at once.  Past this the disk, not
/// the CPU, sets the pace.
pub const MAX_HASH_THREADS: usize = 8;

/// Check `path` against `digest`, honouring `cancel` between reads.  A
/// multipart ETag's parts are hashed in parallel, since each part's MD5
/// stands alone; a single-part MD5 needs one sequential pass.
pub fn verify(path: &Path, digest: &RemoteDigest, cancel: Option<&CancelToken>) -> DownloadResult<Verdict> {
    let size = std::fs::metadata(path)?.len();
    let expected = digest.to_string();
    let first = match digest {
        RemoteDigest::Md5(_) => md5_of_file(path, size, cancel)?,
        RemoteDigest::Multipart { parts, .. } => {
            let mut first = None;
            for part_size in part_sizes(size, *parts) {
                let got = format!("{}-{parts}", multipart_md5(path, size, part_size, cancel)?);
                if got == expected {
                    return Ok(Verdict::Match);
                }
                first.get_or_insert(got);
            }
            match first {
                Some(got) => got,
                None => return Ok(Verdict::Unverifiable),
            }
        }
    };
    Ok(if first == expected { Verdict::Match } else { Verdict::Mismatch { got: first } })
}

/// Hex MD5 of the whole file, in one sequential read.
fn md5_of_file(path: &Path, size: u64, cancel: Option<&CancelToken>) -> DownloadResult<String> {
    let mut file = File::open(path)?;
    let mut md5 = Md5::new();
    hash_span(&mut file, 0, size, &mut md5, cancel)?;
    Ok(hex::encode(md5.finalize()))
}

/// Hex MD5 of the concatenated MD5s of `path`'s `part_size`-byte parts, the
/// parts hashed on up to [`MAX_HASH_THREADS`] threads.
fn multipart_md5(path: &Path, size: u64, part_size: u64, cancel: Option<&CancelToken>) -> DownloadResult<String> {
    let parts = size.div_ceil(part_size) as usize;
    let threads =
        std::thread::available_parallelism().map_or(4, |n| n.get()).min(MAX_HASH_THREADS).min(parts).max(1);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let digests = Mutex::new(vec![[0u8; 16]; parts]);
    let first_error: Mutex<Option<DownloadError>> = Mutex::new(None);

    let worker = || -> DownloadResult<()> {
        let mut file = File::open(path)?;
        while !stop.load(Ordering::Relaxed) {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= parts {
                break;
            }
            let start = index as u64 * part_size;
            let mut md5 = Md5::new();
            hash_span(&mut file, start, part_size.min(size - start), &mut md5, cancel)?;
            digests.lock()[index] = md5.finalize().into();
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                if let Err(e) = worker() {
                    stop.store(true, Ordering::Relaxed);
                    first_error.lock().get_or_insert(e);
                }
            });
        }
    });

    if let Some(e) = first_error.into_inner() {
        return Err(e);
    }
    let mut outer = Md5::new();
    for digest in digests.into_inner() {
        outer.update(digest);
    }
    Ok(hex::encode(outer.finalize()))
}

/// Feed `len` bytes of `file` from `start` into `md5`.
fn hash_span(file: &mut File, start: u64, len: u64, md5: &mut Md5, cancel: Option<&CancelToken>) -> DownloadResult<()> {
    file.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; CHUNK_SIZE.min(len.max(1) as usize)];
    let mut left = len;
    while left > 0 {
        let want = (buf.len() as u64).min(left) as usize;
        let n = match file.read(&mut buf[..want]) {
            Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into()),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        if let Some(cancel) = cancel {
            cancel.check("verification")?;
        }
        md5.update(&buf[..n]);
        left -= n as u64;
    }
    Ok(())
}
