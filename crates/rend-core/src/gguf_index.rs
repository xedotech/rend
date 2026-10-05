//! Bounded GGUF v3 tensor directory reader. This locates bytes; it does not decode tensors.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const MAX_METADATA_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ENTRIES: u64 = 100_000;
const MAX_ARRAY_ELEMENTS: u64 = 1_000_000;
const MAX_VALUE_STRING: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dimensions: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub encoded_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MetadataScalar {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
}

impl std::fmt::Display for MetadataScalar {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsigned(value) => write!(formatter, "{value}"),
            Self::Signed(value) => write!(formatter, "{value}"),
            Self::Float(value) => write!(formatter, "{value}"),
            Self::Bool(value) => write!(formatter, "{value}"),
        }
    }
}

#[derive(Debug)]
pub struct Index {
    pub architecture: String,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_bytes: u64,
    pub metadata_count: u64,
    pub metadata_scalars: BTreeMap<String, MetadataScalar>,
    pub tokenizer_model: Option<String>,
    pub tokenizer_pre: Option<String>,
    pub tokenizer_tokens: Option<TokenArrayInfo>,
    pub tokenizer_merges: Option<TokenArrayInfo>,
    /// `tokenizer.ggml.token_type` (i32 array): 1 normal, 3 control/special.
    pub tokenizer_types: Option<TokenArrayInfo>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

#[derive(Clone, Debug)]
pub struct TokenArrayInfo {
    pub first_offset: u64,
    pub count: u64,
}

pub fn read_index(path: &Path) -> Result<Index, String> {
    read_from(open_buffered(path)?)
}

/// The GGUF parsers read many 4- and 8-byte fields; straight from a `File`
/// each one is a system call (~800k per tokenizer load, seconds of start-up).
/// 64 KiB keeps that to a few hundred reads while adding little to the
/// committed memory an enforced Proof limit counts.
pub const READ_BUFFER: usize = 64 << 10;

/// Opens `path` behind a [`READ_BUFFER`]-sized read buffer.
pub fn open_buffered(path: &Path) -> Result<std::io::BufReader<File>, String> {
    let file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
    Ok(std::io::BufReader::with_capacity(READ_BUFFER, file))
}

pub fn read_token<R: Read + Seek>(
    mut source: R,
    index: &Index,
    token_id: u64,
) -> Result<String, String> {
    let tokens = index
        .tokenizer_tokens
        .as_ref()
        .ok_or("GGUF tokenizer.ggml.tokens is missing")?;
    if token_id >= tokens.count {
        return Err(format!(
            "token id {token_id} outside {} tokens",
            tokens.count
        ));
    }
    let actual_file_bytes = source.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    if actual_file_bytes != index.file_bytes {
        return Err("GGUF file length changed after index validation".into());
    }
    source
        .seek(SeekFrom::Start(tokens.first_offset))
        .map_err(|e| e.to_string())?;
    let mut reader = Reader {
        source,
        position: tokens.first_offset,
        file_bytes: index.file_bytes,
    };
    for _ in 0..token_id {
        let bytes = reader.u64()?;
        if bytes > MAX_VALUE_STRING {
            return Err("GGUF token string exceeds reader limit".into());
        }
        reader.skip(bytes)?;
    }
    reader.string(MAX_VALUE_STRING)
}

/// Visit tokenizer entries in GGUF order without retaining the vocabulary.
pub fn visit_tokens<R: Read + Seek>(
    source: R,
    index: &Index,
    visit: impl FnMut(u32, &str) -> Result<(), String>,
) -> Result<(), String> {
    let tokens = index
        .tokenizer_tokens
        .as_ref()
        .ok_or("GGUF tokenizer.ggml.tokens is missing")?;
    visit_string_array(source, index.file_bytes, tokens, visit)
}

/// Visit tokenizer merge strings (`"A B"`) in GGUF order without retaining them.
pub fn visit_merges<R: Read + Seek>(
    source: R,
    index: &Index,
    visit: impl FnMut(u32, &str) -> Result<(), String>,
) -> Result<(), String> {
    let merges = index
        .tokenizer_merges
        .as_ref()
        .ok_or("GGUF tokenizer.ggml.merges is missing")?;
    visit_string_array(source, index.file_bytes, merges, visit)
}

/// Read the i32 `tokenizer.ggml.token_type` array, if present.
pub fn read_token_types<R: Read + Seek>(mut source: R, index: &Index) -> Result<Vec<i32>, String> {
    let types = index
        .tokenizer_types
        .as_ref()
        .ok_or("GGUF tokenizer.ggml.token_type is missing")?;
    let actual = source.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    if actual != index.file_bytes {
        return Err("GGUF file length changed after index validation".into());
    }
    source
        .seek(SeekFrom::Start(types.first_offset))
        .map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(types.count as usize);
    for _ in 0..types.count {
        let mut b = [0_u8; 4];
        source.read_exact(&mut b).map_err(|e| e.to_string())?;
        out.push(i32::from_le_bytes(b));
    }
    Ok(out)
}

fn visit_string_array<R: Read + Seek>(
    mut source: R,
    file_bytes: u64,
    info: &TokenArrayInfo,
    mut visit: impl FnMut(u32, &str) -> Result<(), String>,
) -> Result<(), String> {
    let count = u32::try_from(info.count).map_err(|_| "GGUF array count exceeds u32")?;
    let actual_file_bytes = source.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    if actual_file_bytes != file_bytes {
        return Err("GGUF file length changed after index validation".into());
    }
    source
        .seek(SeekFrom::Start(info.first_offset))
        .map_err(|e| e.to_string())?;
    let mut reader = Reader {
        source,
        position: info.first_offset,
        file_bytes,
    };
    for id in 0..count {
        let token = reader.string(MAX_VALUE_STRING)?;
        visit(id, &token)?;
    }
    Ok(())
}

pub fn read_from<R: Read + Seek>(mut source: R) -> Result<Index, String> {
    let file_bytes = source.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    source.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut reader = Reader {
        source,
        position: 0,
        file_bytes,
    };
    if reader.read::<4>()? != *b"GGUF" {
        return Err("invalid GGUF magic".into());
    }
    if reader.u32()? != 3 {
        return Err("only GGUF version 3 is supported by the index reader".into());
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    if tensor_count == 0 || tensor_count > MAX_ENTRIES || metadata_count > MAX_ENTRIES {
        return Err("GGUF index entry count is invalid or too large".into());
    }
    let mut architecture = None;
    let mut alignment = 32_u64;
    let mut seen_alignment = false;
    let mut metadata_scalars = BTreeMap::new();
    let mut tokenizer_model = None;
    let mut tokenizer_pre = None;
    let mut tokenizer_tokens = None;
    let mut tokenizer_merges = None;
    let mut tokenizer_types = None;
    for _ in 0..metadata_count {
        let key = reader.string(65_535)?;
        let value_type = reader.u32()?;
        match key.as_str() {
            "general.architecture" => {
                if value_type != 8 || architecture.is_some() {
                    return Err("invalid or duplicate general.architecture".into());
                }
                architecture = Some(reader.string(64)?);
            }
            "general.alignment" => {
                if value_type != 4 || seen_alignment {
                    return Err("invalid or duplicate general.alignment".into());
                }
                alignment = u64::from(reader.u32()?);
                seen_alignment = true;
            }
            "tokenizer.ggml.tokens" => {
                if value_type != 9 || tokenizer_tokens.is_some() {
                    return Err("invalid or duplicate tokenizer.ggml.tokens".into());
                }
                let element_type = reader.u32()?;
                let count = reader.u64()?;
                if element_type != 8 || count > MAX_ARRAY_ELEMENTS {
                    return Err("unsupported GGUF tokenizer token array".into());
                }
                let first_offset = reader.position;
                for _ in 0..count {
                    reader.skip_value(8, 1)?;
                }
                tokenizer_tokens = Some(TokenArrayInfo {
                    first_offset,
                    count,
                });
            }
            "tokenizer.ggml.merges" => {
                if value_type != 9 || tokenizer_merges.is_some() {
                    return Err("invalid or duplicate tokenizer.ggml.merges".into());
                }
                let element_type = reader.u32()?;
                let count = reader.u64()?;
                if element_type != 8 || count > MAX_ARRAY_ELEMENTS {
                    return Err("unsupported GGUF tokenizer merges array".into());
                }
                let first_offset = reader.position;
                for _ in 0..count {
                    reader.skip_value(8, 1)?;
                }
                tokenizer_merges = Some(TokenArrayInfo {
                    first_offset,
                    count,
                });
            }
            "tokenizer.ggml.token_type" => {
                if value_type != 9 || tokenizer_types.is_some() {
                    return Err("invalid or duplicate tokenizer.ggml.token_type".into());
                }
                let element_type = reader.u32()?;
                let count = reader.u64()?;
                if element_type != 5 || count > MAX_ARRAY_ELEMENTS {
                    return Err("unsupported GGUF token_type array".into());
                }
                let first_offset = reader.position;
                let bytes = count
                    .checked_mul(4)
                    .ok_or("GGUF token_type size overflow")?;
                reader.skip(bytes)?;
                tokenizer_types = Some(TokenArrayInfo {
                    first_offset,
                    count,
                });
            }
            "tokenizer.ggml.model" | "tokenizer.ggml.pre" => {
                if value_type != 8 {
                    return Err(format!("invalid GGUF {key} metadata type"));
                }
                let value = reader.string(64)?;
                if key == "tokenizer.ggml.model" {
                    if tokenizer_model.is_some() {
                        return Err("duplicate tokenizer.ggml.model".into());
                    }
                    tokenizer_model = Some(value);
                } else {
                    if tokenizer_pre.is_some() {
                        return Err("duplicate tokenizer.ggml.pre".into());
                    }
                    tokenizer_pre = Some(value);
                }
            }
            _ if matches!(value_type, 0..=7 | 10..=12) => {
                let value = reader.scalar(value_type)?;
                if metadata_scalars.insert(key.clone(), value).is_some() {
                    return Err(format!("duplicate GGUF scalar metadata {key}"));
                }
            }
            _ => reader.skip_value(value_type, 0)?,
        }
        if reader.position > MAX_METADATA_BYTES {
            return Err("GGUF metadata exceeds 64 MiB reader limit".into());
        }
    }
    let architecture = architecture.ok_or("GGUF general.architecture is missing")?;
    if architecture.is_empty()
        || !architecture
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
    {
        return Err("GGUF architecture is invalid".into());
    }
    if !(8..=4096).contains(&alignment) || !alignment.is_power_of_two() {
        return Err("GGUF alignment is unsupported".into());
    }
    let mut tensors = BTreeMap::new();
    let mut relative = Vec::new();
    for _ in 0..tensor_count {
        let name = reader.string(64)?;
        if name.is_empty() {
            return Err("empty GGUF tensor name".into());
        }
        let dimensions_count = reader.u32()?;
        if !(1..=4).contains(&dimensions_count) {
            return Err(format!("{name}: unsupported tensor dimension count"));
        }
        let mut dimensions = Vec::with_capacity(dimensions_count as usize);
        let mut elements = 1_u64;
        for _ in 0..dimensions_count {
            let dimension = reader.u64()?;
            if dimension == 0 {
                return Err(format!("{name}: zero-sized dimension"));
            }
            elements = elements
                .checked_mul(dimension)
                .ok_or_else(|| format!("{name}: tensor element count overflow"))?;
            dimensions.push(dimension);
        }
        let ggml_type = reader.u32()?;
        let (block, type_bytes) = layout(ggml_type)
            .ok_or_else(|| format!("{name}: GGML type {ggml_type} has no checked layout"))?;
        if !dimensions[0].is_multiple_of(block) || !elements.is_multiple_of(block) {
            return Err(format!("{name}: dimensions do not match quant block size"));
        }
        let encoded_bytes = elements
            .checked_div(block)
            .and_then(|count| count.checked_mul(type_bytes))
            .ok_or_else(|| format!("{name}: encoded size overflow"))?;
        let offset = reader.u64()?;
        if offset % alignment != 0 {
            return Err(format!("{name}: tensor offset is not aligned"));
        }
        relative.push((name, dimensions, ggml_type, offset, encoded_bytes));
    }
    let data_offset = align(reader.position, alignment)?;
    if data_offset > file_bytes {
        return Err("GGUF tensor data begins past end of file".into());
    }
    let mut spans = Vec::with_capacity(relative.len());
    for (name, dimensions, ggml_type, relative_offset, encoded_bytes) in relative {
        let offset = data_offset
            .checked_add(relative_offset)
            .ok_or_else(|| format!("{name}: tensor offset overflow"))?;
        let end = offset
            .checked_add(encoded_bytes)
            .ok_or_else(|| format!("{name}: tensor end overflow"))?;
        if end > file_bytes {
            return Err(format!("{name}: tensor bytes exceed file length"));
        }
        spans.push((offset, end));
        if tensors
            .insert(
                name.clone(),
                TensorInfo {
                    dimensions,
                    ggml_type,
                    offset,
                    encoded_bytes,
                },
            )
            .is_some()
        {
            return Err(format!("duplicate GGUF tensor {name}"));
        }
    }
    spans.sort_unstable();
    if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err("GGUF tensor byte ranges overlap".into());
    }
    Ok(Index {
        architecture,
        alignment,
        data_offset,
        file_bytes,
        metadata_count,
        metadata_scalars,
        tokenizer_model,
        tokenizer_pre,
        tokenizer_tokens,
        tokenizer_merges,
        tokenizer_types,
        tensors,
    })
}

fn align(position: u64, alignment: u64) -> Result<u64, String> {
    position
        .checked_add(alignment - 1)
        .map(|sum| sum & !(alignment - 1))
        .ok_or_else(|| "GGUF data offset overflow".into())
}

// (elements per encoded block, bytes per encoded block). Only checked layouts are accepted.
// These layouts locate bytes; computation support is a separate capability.
fn layout(ggml_type: u32) -> Option<(u64, u64)> {
    match ggml_type {
        0 | 26 => Some((1, 4)),      // F32, I32
        1 | 25 | 30 => Some((1, 2)), // F16, I16, BF16
        2 | 20 => Some((32, 18)),    // Q4_0, IQ4_NL
        3 => Some((32, 20)),         // Q4_1
        6 => Some((32, 22)),         // Q5_0
        7 => Some((32, 24)),         // Q5_1
        8 => Some((32, 34)),         // Q8_0
        10 => Some((256, 84)),       // Q2_K
        11 => Some((256, 110)),      // Q3_K
        12 => Some((256, 144)),      // Q4_K
        13 => Some((256, 176)),      // Q5_K
        14 => Some((256, 210)),      // Q6_K
        15 => Some((256, 292)),      // Q8_K
        23 => Some((256, 136)),      // IQ4_XS
        24 => Some((1, 1)),          // I8
        27 | 28 => Some((1, 8)),     // I64, F64
        _ => None,
    }
}

struct Reader<R> {
    source: R,
    position: u64,
    file_bytes: u64,
}

impl<R: Read + Seek> Reader<R> {
    fn read<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let end = self
            .position
            .checked_add(N as u64)
            .ok_or("GGUF position overflow")?;
        if end > self.file_bytes {
            return Err("GGUF index is truncated".into());
        }
        let mut bytes = [0_u8; N];
        self.source
            .read_exact(&mut bytes)
            .map_err(|e| format!("GGUF read failed: {e}"))?;
        self.position = end;
        Ok(bytes)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read()?))
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read()?))
    }
    fn scalar(&mut self, value_type: u32) -> Result<MetadataScalar, String> {
        match value_type {
            0 => Ok(MetadataScalar::Unsigned(u64::from(self.u8()?))),
            1 => Ok(MetadataScalar::Signed(i64::from(self.u8()? as i8))),
            2 => Ok(MetadataScalar::Unsigned(u64::from(self.u16()?))),
            3 => Ok(MetadataScalar::Signed(i64::from(self.u16()? as i16))),
            4 => Ok(MetadataScalar::Unsigned(u64::from(self.u32()?))),
            5 => Ok(MetadataScalar::Signed(i64::from(self.u32()? as i32))),
            6 => Ok(MetadataScalar::Float(f64::from(f32::from_bits(
                self.u32()?,
            )))),
            7 => match self.u8()? {
                0 => Ok(MetadataScalar::Bool(false)),
                1 => Ok(MetadataScalar::Bool(true)),
                _ => Err("invalid GGUF boolean".into()),
            },
            10 => Ok(MetadataScalar::Unsigned(self.u64()?)),
            11 => Ok(MetadataScalar::Signed(self.u64()? as i64)),
            12 => Ok(MetadataScalar::Float(f64::from_bits(self.u64()?))),
            _ => Err("not a GGUF scalar type".into()),
        }
    }
    fn skip(&mut self, bytes: u64) -> Result<(), String> {
        let end = self
            .position
            .checked_add(bytes)
            .ok_or("GGUF position overflow")?;
        if end > self.file_bytes || end > MAX_METADATA_BYTES {
            return Err("GGUF metadata is truncated or exceeds reader limit".into());
        }
        // Relative, so a buffered reader moves within its buffer instead of
        // discarding it (the metadata skips ~300k strings per model).
        let step = i64::try_from(bytes).map_err(|_| "GGUF skip too large")?;
        self.source
            .seek_relative(step)
            .map_err(|e| format!("GGUF seek failed: {e}"))?;
        self.position = end;
        Ok(())
    }
    fn string(&mut self, max_bytes: u64) -> Result<String, String> {
        let bytes = self.u64()?;
        if bytes > max_bytes {
            return Err("GGUF string exceeds reader limit".into());
        }
        let mut value = vec![0_u8; bytes as usize];
        let end = self
            .position
            .checked_add(bytes)
            .ok_or("GGUF position overflow")?;
        if end > self.file_bytes || end > MAX_METADATA_BYTES {
            return Err("GGUF string is truncated or outside index limit".into());
        }
        self.source
            .read_exact(&mut value)
            .map_err(|e| format!("GGUF string read failed: {e}"))?;
        self.position = end;
        String::from_utf8(value).map_err(|_| "GGUF string is not UTF-8".into())
    }
    fn skip_value(&mut self, value_type: u32, depth: u8) -> Result<(), String> {
        if depth > 8 {
            return Err("GGUF metadata array nesting exceeds reader limit".into());
        }
        if value_type == 8 {
            let bytes = self.u64()?;
            if bytes > MAX_VALUE_STRING {
                return Err("GGUF metadata string exceeds reader limit".into());
            }
            return self.skip(bytes);
        }
        if value_type == 9 {
            let element_type = self.u32()?;
            let count = self.u64()?;
            if count > MAX_ARRAY_ELEMENTS {
                return Err("GGUF metadata array exceeds reader limit".into());
            }
            if let Some(width) = value_width(element_type) {
                return self.skip(count.checked_mul(width).ok_or("GGUF array size overflow")?);
            }
            if element_type != 8 && element_type != 9 {
                return Err("unsupported GGUF metadata array type".into());
            }
            for _ in 0..count {
                self.skip_value(element_type, depth + 1)?;
            }
            return Ok(());
        }
        if value_type == 7 {
            if self.u8()? > 1 {
                return Err("invalid GGUF boolean".into());
            }
            return Ok(());
        }
        self.skip(value_width(value_type).ok_or("unknown GGUF metadata type")?)
    }
}

fn value_width(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn word(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }
    fn wide(out: &mut Vec<u8>, value: u64) {
        out.extend_from_slice(&value.to_le_bytes());
    }
    fn string(out: &mut Vec<u8>, value: &str) {
        wide(out, value.len() as u64);
        out.extend_from_slice(value.as_bytes());
    }
    fn fixture(offset: u64, dimensions: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        word(&mut bytes, 3);
        wide(&mut bytes, 1);
        wide(&mut bytes, 2);
        string(&mut bytes, "general.architecture");
        word(&mut bytes, 8);
        string(&mut bytes, "qwen2");
        string(&mut bytes, "tokenizer.ggml.tokens");
        word(&mut bytes, 9);
        word(&mut bytes, 8);
        wide(&mut bytes, 2);
        string(&mut bytes, "a");
        string(&mut bytes, "b");
        string(&mut bytes, "blk.0.attn_q.weight");
        word(&mut bytes, 1);
        wide(&mut bytes, dimensions);
        word(&mut bytes, 20);
        wide(&mut bytes, offset);
        bytes.resize(align(bytes.len() as u64, 32).unwrap() as usize, 0);
        bytes.resize(bytes.len() + 18, 0);
        bytes
    }
    fn two_tensor_fixture(second_name: &str) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        word(&mut bytes, 3);
        wide(&mut bytes, 2);
        wide(&mut bytes, 1);
        string(&mut bytes, "general.architecture");
        word(&mut bytes, 8);
        string(&mut bytes, "qwen2");
        for name in ["first", second_name] {
            string(&mut bytes, name);
            word(&mut bytes, 1);
            wide(&mut bytes, 32);
            word(&mut bytes, 20);
            wide(&mut bytes, 0);
        }
        bytes.resize(align(bytes.len() as u64, 32).unwrap() as usize, 0);
        bytes.resize(bytes.len() + 36, 0);
        bytes
    }
    #[test]
    fn locates_iq4_nl_without_loading_weight_bytes() {
        let index = read_from(Cursor::new(fixture(0, 32))).unwrap();
        let tensor = &index.tensors["blk.0.attn_q.weight"];
        assert_eq!((tensor.ggml_type, tensor.encoded_bytes), (20, 18));
        assert_eq!(tensor.offset, index.data_offset);
        assert_eq!(index.architecture, "qwen2");
        assert_eq!(
            read_token(Cursor::new(fixture(0, 32)), &index, 1).unwrap(),
            "b"
        );
        assert!(read_token(Cursor::new(fixture(0, 32)), &index, 2)
            .unwrap_err()
            .contains("outside"));
        let mut seen = Vec::new();
        visit_tokens(Cursor::new(fixture(0, 32)), &index, |id, token| {
            seen.push((id, token.to_string()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(0, "a".to_string()), (1, "b".to_string())]);
    }
    #[test]
    fn rejects_out_of_bounds_and_bad_blocks() {
        assert!(read_from(Cursor::new(fixture(32, 32)))
            .unwrap_err()
            .contains("exceed file length"));
        assert!(read_from(Cursor::new(fixture(0, 31)))
            .unwrap_err()
            .contains("block size"));
    }
    #[test]
    fn rejects_overlapping_duplicate_and_truncated_directories() {
        assert!(read_from(Cursor::new(two_tensor_fixture("second")))
            .unwrap_err()
            .contains("overlap"));
        assert!(read_from(Cursor::new(two_tensor_fixture("first")))
            .unwrap_err()
            .contains("duplicate"));
        assert!(read_from(Cursor::new(&b"GGUF\x03\0\0\0"[..]))
            .unwrap_err()
            .contains("truncated"));
    }
}
