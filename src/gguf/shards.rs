//! Physical shard ownership, split-set validation, and retained-FD CPU access.
use super::*;
use std::{
    fs::File,
    io::{self, BufReader},
    ops::Range,
    os::unix::fs::FileExt,
    path::PathBuf,
};

/// Structural split-set failures, kept distinct from payload and wire-43 errors.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum GgufShardError {
    #[error("GGUF split set requires a validated -00001-of-NNNNN.gguf path: {path:?}")]
    InvalidPath { path: PathBuf },
    #[error("GGUF split set must be opened from shard 1, not {entry}")]
    NonFirstEntry { entry: usize },
    #[error(
        "GGUF shard {shard} has invalid or missing {key}; expected {expected}, got {actual:?}"
    )]
    InvalidSplit {
        shard: usize,
        key: &'static str,
        expected: u64,
        actual: Option<u64>,
    },
    #[error("missing GGUF shard {shard}: {path:?}")]
    MissingShard { shard: usize, path: PathBuf },
    #[error("extra GGUF shard: {path:?}")]
    ExtraShard { path: PathBuf },
    #[error("duplicate tensor name '{name}' in GGUF directory or shard set")]
    DuplicateTensor { name: String },
    #[error("GGUF split.tensors.count is {expected}, but the set contains {actual} tensors")]
    TensorCount { expected: u64, actual: u64 },
}

/// Descriptive source path is never reopened for tensor I/O. Local paths carry
/// no Hub authentication; digest verification belongs to the managed store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufShardInfo {
    pub index: usize,
    pub path: Option<PathBuf>,
    pub tensor_data_offset: u64,
    pub file_len: u64,
    pub alignment: u64,
}

pub(super) struct Source {
    pub info: GgufShardInfo,
    pub file: File,
}

/// Borrowed CPU source for an already-classified tensor. The retained descriptor
/// survives pathname replacement/unlink; this borrow keeps its owner alive.
/// Reads are absolute, bounded to the logical payload, and use pread, not mmap.
/// Mutating the same inode remains unsupported, as with no-copy Metal mappings.
pub struct GgufTensorSource<'a> {
    file: &'a File,
    info: &'a TensorInfo,
    range: Range<u64>,
}
impl GgufTensorSource<'_> {
    pub fn tensor_info(&self) -> &TensorInfo {
        self.info
    }
    pub fn shard_index(&self) -> usize {
        self.info.shard_index
    }
    pub fn range(&self) -> Range<u64> {
        self.range.clone()
    }
    /// Clone the retained descriptor, not its mutable pathname. Useful for a
    /// dedicated L3 pread descriptor and caller-owned F_NOCACHE configuration.
    pub fn try_clone_file(&self) -> io::Result<File> {
        self.file.try_clone()
    }
    /// Suitable directly for GgufRowDecoder::read_at_bf16's callback.
    pub fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        if offset
            .checked_add(out.len() as u64)
            .filter(|end| offset >= self.range.start && *end <= self.range.end)
            .is_none()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read outside GGUF tensor payload",
            ));
        }
        self.file.read_exact_at(out, offset)
    }
    /// Reuses the parser's resolved type; never guesses wire 43 from row size.
    pub fn row_decoder(&self) -> Result<GgufRowDecoder> {
        if self.info.shape.len() != 2 || self.info.shape[1] != ENGRAM_ROW_WIDTH {
            return Err(MlxError::InvalidArgument(
                "Engram row source must have shape [rows, 256]".into(),
            ));
        }
        GgufRowDecoder::new(
            self.info.ggml_type,
            self.info.shape[0] as u64,
            self.range.start,
            self.range.end - self.range.start,
        )
    }
}

struct SplitName<'a> {
    prefix: &'a str,
    entry: usize,
    count: usize,
}
fn split_name(name: &str) -> Option<SplitName<'_>> {
    let stem = name.strip_suffix(".gguf")?;
    let (left, count) = stem.rsplit_once("-of-")?;
    let (prefix, entry) = left.rsplit_once('-')?;
    if prefix.is_empty()
        || entry.len() != 5
        || count.len() != 5
        || !entry.bytes().all(|c| c.is_ascii_digit())
        || !count.bytes().all(|c| c.is_ascii_digit())
        // "-00001-of-00001" is one whole file, with or without split keys.
        || (entry == "00001" && count == "00001")
    {
        return None;
    }
    Some(SplitName {
        prefix,
        entry: entry.parse().ok()?,
        count: count.parse().ok()?,
    })
}
fn integer(value: Option<&MetadataValue>) -> Option<u64> {
    match value? {
        MetadataValue::Uint8(v) => Some(*v as u64),
        MetadataValue::Uint16(v) => Some(*v as u64),
        MetadataValue::Uint32(v) => Some(*v as u64),
        MetadataValue::Uint64(v) => Some(*v),
        MetadataValue::Int8(v) if *v >= 0 => Some(*v as u64),
        MetadataValue::Int16(v) if *v >= 0 => Some(*v as u64),
        MetadataValue::Int32(v) if *v >= 0 => Some(*v as u64),
        MetadataValue::Int64(v) if *v >= 0 => Some(*v as u64),
        _ => None,
    }
}
fn expect(
    metadata: &HashMap<String, MetadataValue>,
    shard: usize,
    key: &'static str,
    expected: u64,
) -> Result<()> {
    let actual = integer(metadata.get(key));
    if actual != Some(expected) {
        return Err(GgufShardError::InvalidSplit {
            shard,
            key,
            expected,
            actual,
        }
        .into());
    }
    Ok(())
}

pub(super) fn from_parsed(
    parsed: header::Parsed<File>,
    path: Option<PathBuf>,
    bounded: bool,
) -> GgufFile {
    GgufFile {
        metadata: parsed.metadata,
        tensors: parsed.tensors,
        sources: vec![Source {
            info: GgufShardInfo {
                index: 0,
                path,
                tensor_data_offset: parsed.tensor_data_offset,
                file_len: parsed.file_len,
                alignment: parsed.alignment,
            },
            file: parsed.reader,
        }],
        bounded_header_usage: bounded.then_some(parsed.usage),
        excluded_tensors: Default::default(),
    }
}

pub(super) fn from_buffered(
    parsed: header::Parsed<BufReader<File>>,
    path: Option<PathBuf>,
) -> GgufFile {
    from_parsed(
        header::Parsed {
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            tensor_data_offset: parsed.tensor_data_offset,
            file_len: parsed.file_len,
            alignment: parsed.alignment,
            reader: parsed.reader.into_inner(),
            usage: parsed.usage,
        },
        path,
        false,
    )
}

pub(super) fn open(path: &Path) -> Result<GgufFile> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(split_name);
    if let Some(name) = &name {
        if name.entry != 1 {
            return Err(GgufShardError::NonFirstEntry { entry: name.entry }.into());
        }
        if name.count == 0 {
            return Err(GgufShardError::InvalidPath { path: path.into() }.into());
        }
    }
    let file = File::open(path).map_err(|e| {
        MlxError::IoError(format!("cannot open GGUF file '{}': {e}", path.display()))
    })?;
    // The shared parser reads only headers and classifies each physical EOF.
    let mut gguf = from_buffered(
        header::parse(BufReader::new(file), None)?,
        Some(path.into()),
    );
    let split = gguf.metadata.contains_key("split.count")
        || gguf.metadata.contains_key("split.no")
        || gguf.metadata.contains_key("split.tensors.count");
    if name.is_none() && !split {
        return Ok(gguf);
    }
    // Merge tools leave a split count of 0 or 1 behind. The directory shows
    // whether such a file is whole; its name does not.
    let states = |key, expected| {
        !gguf.metadata.contains_key(key) || integer(gguf.metadata.get(key)) == Some(expected)
    };
    if name.is_none()
        && matches!(integer(gguf.metadata.get("split.count")), Some(0 | 1))
        && states("split.no", 0)
        && states("split.tensors.count", gguf.tensors.len() as u64)
    {
        return Ok(gguf);
    }
    let name = name.ok_or_else(|| GgufShardError::InvalidPath { path: path.into() })?;
    expect(&gguf.metadata, 0, "split.no", 0)?;
    expect(&gguf.metadata, 0, "split.count", name.count as u64)?;
    let total = integer(gguf.metadata.get("split.tensors.count")).ok_or_else(|| {
        GgufShardError::InvalidSplit {
            shard: 0,
            key: "split.tensors.count",
            expected: gguf.tensors.len() as u64,
            actual: None,
        }
    })?;
    // Preserve the existing directory safety bound over the whole logical set.
    if total > 100_000 {
        return Err(MlxError::GgufParseError(
            "split tensor total exceeds 100k safety limit".into(),
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    for entry in std::fs::read_dir(parent)
        .map_err(|e| MlxError::IoError(format!("read GGUF shard directory: {e}")))?
    {
        let entry = entry.map_err(|e| MlxError::IoError(format!("read GGUF shard entry: {e}")))?;
        if let Some(other) = entry.file_name().to_str().and_then(split_name) {
            if other.prefix == name.prefix
                && (other.count != name.count || other.entry == 0 || other.entry > name.count)
            {
                return Err(GgufShardError::ExtraShard { path: entry.path() }.into());
            }
        }
    }
    for index in 1..name.count {
        let member = parent.join(format!(
            "{}-{:05}-of-{:05}.gguf",
            name.prefix,
            index + 1,
            name.count
        ));
        let file = File::open(&member).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                GgufShardError::MissingShard {
                    shard: index,
                    path: member.clone(),
                }
                .into()
            } else {
                MlxError::IoError(format!("open GGUF shard '{}': {error}", member.display()))
            }
        })?;
        let mut parsed = header::parse_with_encoding(
            BufReader::new(file),
            None,
            gguf.metadata.get(ENGRAM_ENCODING_KEY),
        )?;
        expect(&parsed.metadata, index, "split.no", index as u64)?;
        expect(&parsed.metadata, index, "split.count", name.count as u64)?;
        expect(&parsed.metadata, index, "split.tensors.count", total)?;
        let count = gguf
            .tensors
            .len()
            .checked_add(parsed.tensors.len())
            .ok_or_else(|| MlxError::GgufParseError("split tensor count overflow".into()))?;
        if count > 100_000 {
            return Err(MlxError::GgufParseError(
                "split tensor total exceeds 100k safety limit".into(),
            ));
        }
        for (name, mut info) in parsed.tensors.drain() {
            if gguf.tensors.contains_key(&name) {
                return Err(GgufShardError::DuplicateTensor { name }.into());
            }
            info.shard_index = index;
            gguf.tensors.insert(name, info);
        }
        gguf.sources.push(Source {
            info: GgufShardInfo {
                index,
                path: Some(member),
                tensor_data_offset: parsed.tensor_data_offset,
                file_len: parsed.file_len,
                alignment: parsed.alignment,
            },
            file: parsed.reader.into_inner(),
        });
    }
    if gguf.tensors.len() as u64 != total {
        return Err(GgufShardError::TensorCount {
            expected: total,
            actual: gguf.tensors.len() as u64,
        }
        .into());
    }
    for info in gguf.tensors.values() {
        let source = &gguf.sources[info.shard_index].info;
        if source
            .tensor_data_offset
            .checked_add(info.offset)
            .and_then(|start| start.checked_add(info.byte_len as u64))
            .map_or(true, |end| end > source.file_len)
        {
            return Err(MlxError::GgufParseError(format!(
                "tensor '{}' exceeds owning shard {}",
                info.name, info.shard_index
            )));
        }
    }
    Ok(gguf)
}

impl GgufFile {
    pub fn shard_count(&self) -> usize {
        self.sources.len()
    }
    pub fn shard_info(&self, index: usize) -> Option<&GgufShardInfo> {
        self.sources.get(index).map(|s| &s.info)
    }
    /// Clone the exact retained physical source, including metadata-only shards.
    ///
    /// Never reopens the descriptive pathname. The handle preserves the source's
    /// access rights, survives replacement/unlink, and outlives this parser.
    /// Like File::try_clone, it shares the seek position; use positioned reads
    /// for concurrent access.
    pub fn try_clone_shard_file(&self, index: usize) -> Result<File> {
        let source = self.sources.get(index).ok_or_else(|| {
            MlxError::InvalidArgument(format!("GGUF shard index {index} is out of range"))
        })?;
        source.file.try_clone().map_err(|error| {
            MlxError::IoError(format!("clone retained GGUF shard {index}: {error}"))
        })
    }
    /// Add one tensor that a publisher ships as its own file beside a model.
    ///
    /// The file must hold exactly that tensor and the model must not have it.
    /// Split keys in the file are ignored: they number it within a set that
    /// was never published under one name. The caller chooses the path; the
    /// new source is the last shard, and payload reads use its retained FD.
    pub fn with_detached_tensor(mut self, path: &Path, name: &str) -> Result<Self> {
        if self.tensors.contains_key(name) {
            return Err(GgufShardError::DuplicateTensor { name: name.into() }.into());
        }
        if inkling::marked(&self.metadata, false)? {
            // Its packed tensors obey rules checked over the whole directory.
            return Err(MlxError::InvalidArgument(
                "a packed Inkling model takes no detached tensor".into(),
            ));
        }
        let file = File::open(path)
            .map_err(|e| MlxError::IoError(format!("open GGUF '{}': {e}", path.display())))?;
        let mut parsed = header::parse_with_encoding(
            BufReader::new(file),
            None,
            self.metadata.get(ENGRAM_ENCODING_KEY),
        )?;
        let mut info = match parsed.tensors.remove(name) {
            Some(info) if parsed.tensors.is_empty() => info,
            _ => {
                return Err(MlxError::GgufParseError(format!(
                    "'{}' must contain only the tensor '{name}'",
                    path.display()
                )))
            }
        };
        let index = self.sources.len();
        info.shard_index = index;
        self.tensors.insert(name.into(), info);
        self.sources.push(Source {
            info: GgufShardInfo {
                index,
                path: Some(path.into()),
                tensor_data_offset: parsed.tensor_data_offset,
                file_len: parsed.file_len,
                alignment: parsed.alignment,
            },
            file: parsed.reader.into_inner(),
        });
        // Bounds are the same check every other payload gets.
        self.tensor_source(name)?;
        Ok(self)
    }
    /// Describe one tensor's rows with other outer dimensions: writers pad with
    /// ones, or keep `[groups, rows, width]` for what is `[groups * rows, width]`.
    /// The row width and the element count must not change, so neither the
    /// order, byte length nor storage of the elements does.
    pub fn with_tensor_shape(mut self, name: &str, shape: &[usize]) -> Result<Self> {
        let packed = inkling::marked(&self.metadata, false)?;
        let info = self.tensors.get_mut(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;
        let elements =
            |shape: &[usize]| shape.iter().try_fold(1usize, |n, &dim| n.checked_mul(dim));
        // Packed experts keep their scales by [expert, row], so their rank is
        // part of the storage.
        if packed
            || info.ggml_type == GgmlType::NVFP4
            || shape.last() != info.shape.last()
            || elements(shape).is_none()
            || elements(shape) != elements(&info.shape)
        {
            return Err(MlxError::InvalidArgument(format!(
                "tensor '{name}' of shape {:?} cannot be described as {shape:?}",
                info.shape
            )));
        }
        info.shape = shape.to_vec();
        Ok(self)
    }
    /// Describe one matrix as consecutive row ranges with their own names:
    /// some writers store projections that share an input as one tensor. The
    /// ranges must cover every row, and no payload byte moves.
    pub fn with_split_rows(mut self, name: &str, parts: &[(&str, usize)]) -> Result<Self> {
        let packed = inkling::marked(&self.metadata, false)?;
        let info = self.tensors.get(name).cloned().ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;
        let covered = parts
            .iter()
            .try_fold(0usize, |sum, &(_, rows)| sum.checked_add(rows));
        if packed
            || info.ggml_type == GgmlType::NVFP4
            || info.shape.len() != 2
            || covered != Some(info.shape[0])
            || parts.iter().any(|&(_, rows)| rows == 0)
        {
            return Err(MlxError::InvalidArgument(format!(
                "tensor '{name}' of shape {:?} cannot be split into rows {parts:?}",
                info.shape
            )));
        }
        let row_bytes = info.byte_len / info.shape[0];
        let mut first_row = 0;
        for &(part, rows) in parts {
            if self.tensors.contains_key(part) {
                return Err(GgufShardError::DuplicateTensor { name: part.into() }.into());
            }
            let mut piece = info.clone();
            piece.name = part.into();
            piece.shape[0] = rows;
            piece.byte_len = rows * row_bytes;
            // Within the payload the header check already bounded.
            piece.offset += (first_row * row_bytes) as u64;
            first_row += rows;
            self.tensors.insert(part.into(), piece);
        }
        self.tensors.remove(name);
        Ok(self)
    }
    /// Add sticky named exclusions before creating device resources. This does
    /// not revoke buffers previously returned to a caller. Unknown names fail
    /// instead of silently admitting a misspelled table. Host reads remain valid.
    pub fn with_tensor_exclusions(mut self, names: &[&str]) -> Result<Self> {
        for name in names {
            if !self.tensors.contains_key(*name) {
                return Err(MlxError::GgufParseError(format!(
                    "tensor '{name}' not found in GGUF file"
                )));
            }
        }
        self.excluded_tensors
            .extend(names.iter().map(|name| (*name).to_owned()));
        Ok(self)
    }
    pub fn is_tensor_excluded(&self, name: &str) -> bool {
        self.excluded_tensors.contains(name)
    }
    pub(super) fn require_included(&self, name: &str) -> Result<()> {
        if self.is_tensor_excluded(name) {
            return Err(MlxError::InvalidArgument(format!(
                "tensor '{name}' is excluded from Metal mapping and residency"
            )));
        }
        if let Some(info) = self.tensors.get(name) {
            for excluded in self.excluded_tensors.iter().map(|name| &self.tensors[name]) {
                if info.shard_index != excluded.shard_index {
                    continue;
                }
                let end = info
                    .offset
                    .checked_add(info.byte_len as u64)
                    .ok_or_else(|| {
                        MlxError::InvalidArgument("tensor file range overflow".into())
                    })?;
                let excluded_end = excluded
                    .offset
                    .checked_add(excluded.byte_len as u64)
                    .ok_or_else(|| {
                        MlxError::InvalidArgument("excluded tensor file range overflow".into())
                    })?;
                if info.offset < excluded_end && excluded.offset < end {
                    return Err(MlxError::InvalidArgument(format!(
                        "tensor '{name}' overlaps excluded payload '{}'",
                        excluded.name
                    )));
                }
            }
        }
        Ok(())
    }
    /// Obtain a bounded source from its owning retained FD, including excluded
    /// tensors. No data is copied/mapped, and no pathname is reopened.
    pub fn tensor_source(&self, name: &str) -> Result<GgufTensorSource<'_>> {
        let info = self.tensors.get(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;
        let source = &self.sources[info.shard_index];
        let start = source
            .info
            .tensor_data_offset
            .checked_add(info.offset)
            .ok_or_else(|| {
                MlxError::GgufParseError("tensor absolute file offset overflow".into())
            })?;
        let end = start.checked_add(info.byte_len as u64).ok_or_else(|| {
            MlxError::GgufParseError("tensor absolute file range overflow".into())
        })?;
        let current_len = source
            .file
            .metadata()
            .map_err(|e| MlxError::IoError(format!("stat retained GGUF source: {e}")))?
            .len();
        if end > source.info.file_len || end > current_len {
            return Err(MlxError::GgufParseError(format!(
                "tensor '{name}' range [{start}, {end}) exceeds file length"
            )));
        }
        Ok(GgufTensorSource {
            file: &source.file,
            info,
            range: start..end,
        })
    }
    pub(super) fn storage_summary(
        &self,
        ranges: &[MappedTensorRange],
    ) -> Result<GgufMappedTensorStoragePlan> {
        let mut storage = GgufMappedTensorStoragePlan::from_ranges(ranges)?;
        for name in &self.excluded_tensors {
            storage.excluded_byte_len = storage
                .excluded_byte_len
                .checked_add(self.tensors[name].byte_len)
                .ok_or_else(|| {
                    MlxError::InvalidArgument("excluded GGUF byte total overflow".into())
                })?;
        }
        storage.excluded_tensor_count = self.excluded_tensors.len();
        Ok(storage)
    }
    // Apply exclusions BEFORE coalescing. In particular a large excluded table
    // between body tensors must not become an allegedly harmless mapping gap.
    pub(super) fn mapped_ranges(
        &self,
        page_size: usize,
        max_buffer_len: usize,
    ) -> Result<Vec<MappedTensorRange>> {
        if !page_size.is_power_of_two() {
            return Err(MlxError::InvalidArgument(
                "explicit page size must be a positive power of two".into(),
            ));
        }
        if page_size
            .checked_mul(2)
            .map_or(true, |minimum| max_buffer_len <= minimum)
        {
            return Err(MlxError::BufferAllocationError {
                bytes: max_buffer_len,
            });
        }
        let mut ranges = Vec::new();
        for source in &self.sources {
            let mut infos: Vec<_> = self
                .tensors
                .values()
                .filter(|i| i.shard_index == source.info.index)
                .collect();
            infos.sort_unstable_by_key(|i| i.offset);
            let mut run = Vec::new();
            for info in infos {
                if self.is_tensor_excluded(&info.name) {
                    if !run.is_empty() {
                        let mut planned = plan_mapped_tensor_ranges(
                            source.info.tensor_data_offset,
                            std::mem::take(&mut run),
                            page_size,
                            max_buffer_len,
                        )?;
                        for range in &mut planned {
                            range.shard_index = source.info.index;
                        }
                        ranges.extend(planned);
                    }
                } else {
                    self.require_included(&info.name)?;
                    run.push(info);
                }
            }
            if !run.is_empty() {
                let mut planned = plan_mapped_tensor_ranges(
                    source.info.tensor_data_offset,
                    run,
                    page_size,
                    max_buffer_len,
                )?;
                for range in &mut planned {
                    range.shard_index = source.info.index;
                }
                ranges.extend(planned);
            }
        }
        Ok(ranges)
    }
}
