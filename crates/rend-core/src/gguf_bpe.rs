//! GGUF-embedded byte-level BPE tokenizer (`tokenizer.ggml.model = "gpt2"`,
//! `tokenizer.ggml.pre = "qwen2"`). Dependency-free replacement for the HF
//! `tokenizers` runtime, whose deserialized maps cost ~62 MB of process memory
//! in the text-path probe — the measured residency bottleneck.
//!
//! Supported scope is deliberately narrow: byte-level BPE encode/decode over
//! the GGUF `tokenizer.ggml.tokens` and `tokenizer.ggml.merges` arrays with the
//! Qwen2 pre-tokenization semantics. Added tokens such as `<|im_end|>` decode
//! as their literal names. `\p{L}` is approximated by `char::is_alphabetic`
//! (the Unicode `Alphabetic` property), which differs from `\p{L}` on some
//! mark/other-letter codepoints; divergence on exotic input is possible and
//! remains a documented limitation, not a silently-shipped equivalence.

use crate::gguf_index::{self, Index};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

const MAX_VOCAB: u64 = 2_000_000;
const MAX_MERGES: u64 = 4_000_000;
const MAX_TOKEN_CHARS: usize = 256;
const MAX_ENCODE_CHARS: usize = 8_000_000;

/// Byte-level tokenizer loaded entirely from GGUF metadata.
///
/// Retained state is deliberately compact: a single byte arena for all token
/// strings, a sorted merge table searched by binary search, and a 256-entry
/// byte-token map. The large vocab `HashMap` exists only during load.
pub struct GgufBpe {
    /// all decoded token bytes concatenated
    arena: Vec<u8>,
    /// token id -> (offset, len) into `arena`
    spans: Vec<(u32, u32)>,
    /// byte value -> token id of its byte-level char
    byte_token: [u32; 256],
    /// merges sorted by (left_id << 32 | right_id); each row (key, rank, merged)
    merges: Vec<(u64, u32, u32)>,
    /// control/special tokens (GGUF token_type 3): (id, literal string),
    /// sorted longest-first for prefix matching during encode
    specials: Vec<(u32, Box<str>)>,
}

fn build_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_char = ['\0'; 256];
    let mut char_byte = HashMap::with_capacity(256);
    let mut n = 0_u32;
    for byte in 0_u32..256 {
        let printable =
            (0x21..=0x7e).contains(&byte) || (0xa1..=0xac).contains(&byte) || byte >= 0xae;
        let ch = if printable {
            char::from_u32(byte).unwrap()
        } else {
            let c = char::from_u32(0x100 + n).unwrap();
            n += 1;
            c
        };
        byte_char[byte as usize] = ch;
        char_byte.insert(ch, byte as u8);
    }
    (byte_char, char_byte)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_digit(c: char) -> bool {
    c.is_numeric()
}
fn is_space(c: char) -> bool {
    c.is_whitespace()
}
/// `[^\s\p{L}\p{N}]`
fn is_symbol(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_digit(c)
}
/// `[^\r\n\p{L}\p{N}]` — the alt-2 optional leading char (may be a space or
/// symbol, but not CR/LF, letter or digit).
fn is_alt2_lead(c: char) -> bool {
    c != '\r' && c != '\n' && !is_letter(c) && !is_digit(c)
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — all ASCII; return length in bytes==chars.
fn match_contraction(text: &str) -> Option<usize> {
    let b = text.as_bytes();
    if b.first() != Some(&b'\'') {
        return None;
    }
    if b.len() >= 3
        && (b[1..3].eq_ignore_ascii_case(b"re")
            || b[1..3].eq_ignore_ascii_case(b"ve")
            || b[1..3].eq_ignore_ascii_case(b"ll"))
    {
        return Some(3);
    }
    if b.len() >= 2 && matches!(b[1].to_ascii_lowercase(), b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

/// The qwen2 pre-tokenizer:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// implemented as an ordered-alternative scanner over `chars` (byte offsets
/// in `offs`, length = chars.len()).
fn pretokenize<'a>(text: &'a str, chars: &[char], offs: &[usize]) -> Vec<&'a str> {
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let start = offs[i];
        let end_of = |j: usize| {
            if j >= n {
                text.len()
            } else {
                offs[j]
            }
        };
        // 1. contractions
        if let Some(len) = match_contraction(&text[start..]) {
            out.push(&text[start..start + len]);
            i += len; // contraction body is ASCII: bytes == chars
            continue;
        }
        let c = chars[i];
        if is_letter(c) {
            // `[^\r\n\p{L}\p{N}]?\p{L}+` with no optional lead
            let mut j = i + 1;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            out.push(&text[start..end_of(j)]);
            i = j;
            continue;
        }
        if is_alt2_lead(c) && i + 1 < n && is_letter(chars[i + 1]) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            out.push(&text[start..end_of(j)]);
            i = j;
            continue;
        }
        if is_digit(c) {
            // `\p{N}{1,3}`
            let mut j = i + 1;
            while j < n && j - i < 3 && is_digit(chars[j]) {
                j += 1;
            }
            out.push(&text[start..end_of(j)]);
            i = j;
            continue;
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        if c == ' ' && i + 1 < n && is_symbol(chars[i + 1]) {
            let mut j = i + 2;
            while j < n && is_symbol(chars[j]) {
                j += 1;
            }
            while j < n && (chars[j] == '\r' || chars[j] == '\n') {
                j += 1;
            }
            out.push(&text[start..end_of(j)]);
            i = j;
            continue;
        }
        if is_symbol(c) {
            let mut j = i + 1;
            while j < n && is_symbol(chars[j]) {
                j += 1;
            }
            while j < n && (chars[j] == '\r' || chars[j] == '\n') {
                j += 1;
            }
            out.push(&text[start..end_of(j)]);
            i = j;
            continue;
        }
        if is_space(c) {
            // maximal whitespace run
            let mut j = i + 1;
            while j < n && is_space(chars[j]) {
                j += 1;
            }
            let run = j - i;
            // `\s*[\r\n]+`: longest prefix of the run that ends in CR/LF
            let mut last_nl = 0usize;
            for (k, ch) in chars[i..j].iter().enumerate() {
                if *ch == '\r' || *ch == '\n' {
                    last_nl = k + 1;
                }
            }
            if last_nl > 0 {
                out.push(&text[start..end_of(i + last_nl)]);
                i += last_nl;
                continue;
            }
            // `\s+(?!\S)`: whole run at end of text, else run minus last char
            if j == n {
                out.push(&text[start..end_of(j)]);
                i = j;
                continue;
            }
            if run >= 2 {
                out.push(&text[start..end_of(j - 1)]);
                i = j - 1;
                continue;
            }
            // `\s+`
            out.push(&text[start..end_of(j)]);
            i = j;
            continue;
        }
        // Unclassified char (e.g. \r\n handled above; anything left): emit alone.
        out.push(&text[start..end_of(i + 1)]);
        i += 1;
    }
    out
}

impl GgufBpe {
    /// Load vocab + merges from GGUF metadata. Temporary structures
    /// (vocab map) are dropped after construction; the retained state is
    /// `id_bytes` + `merge` + `byte_token`.
    pub fn load(index: &Index, path: &Path) -> Result<Self, String> {
        match index.tokenizer_model.as_deref() {
            Some("gpt2") => {}
            other => {
                return Err(format!(
                    "unsupported tokenizer.ggml.model {other:?} (expected \"gpt2\")"
                ))
            }
        }
        match index.tokenizer_pre.as_deref() {
            Some("qwen2") => {}
            other => {
                return Err(format!(
                    "unsupported tokenizer.ggml.pre {other:?} (expected \"qwen2\")"
                ))
            }
        }
        let token_count = index
            .tokenizer_tokens
            .as_ref()
            .map(|t| t.count)
            .ok_or("GGUF tokenizer.ggml.tokens is missing")?;
        if token_count == 0 || token_count > MAX_VOCAB {
            return Err(format!("GGUF token count {token_count} is unsupported"));
        }
        let merge_count = index
            .tokenizer_merges
            .as_ref()
            .map(|t| t.count)
            .ok_or("GGUF tokenizer.ggml.merges is missing")?;
        if merge_count > MAX_MERGES {
            return Err(format!("GGUF merge count {merge_count} is unsupported"));
        }

        // Pass 1: vocab strings -> shared arena + sorted-by-bytes id index.
        // (No HashMap: peak commit stays low so the enforced ceiling can be
        // tight.)
        let file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
        let mut tok_arena: Vec<u8> = Vec::new();
        let mut tok_spans: Vec<(u32, u32)> = Vec::with_capacity(token_count as usize);
        gguf_index::visit_tokens(file, index, |id, token| {
            if token.chars().count() > MAX_TOKEN_CHARS {
                return Err(format!("GGUF token {id} exceeds length limit"));
            }
            let start = u32::try_from(tok_arena.len()).map_err(|_| "token arena overflow")?;
            tok_arena.extend_from_slice(token.as_bytes());
            let len = u32::try_from(tok_arena.len() - start as usize)
                .map_err(|_| "token arena entry overflow")?;
            tok_spans.push((start, len));
            Ok(())
        })?;
        let tok_bytes = |id: u32| -> &[u8] {
            let (s, l) = tok_spans[id as usize];
            &tok_arena[s as usize..(s + l) as usize]
        };
        let mut sorted_ids: Vec<u32> = (0..token_count as u32).collect();
        sorted_ids.sort_unstable_by_key(|&id| tok_bytes(id));
        if sorted_ids
            .windows(2)
            .any(|w| tok_bytes(w[0]) == tok_bytes(w[1]))
        {
            return Err("duplicate GGUF token string".into());
        }
        let token_to_id = |s: &[u8]| -> Option<u32> {
            sorted_ids
                .binary_search_by(|&id| tok_bytes(id).cmp(s))
                .ok()
                .map(|p| sorted_ids[p])
        };

        let (byte_char, char_byte) = build_byte_maps();
        let mut byte_token = [0_u32; 256];
        for (byte, ch) in byte_char.iter().enumerate() {
            let mut buf = [0_u8; 4];
            let s = ch.encode_utf8(&mut buf) as &str;
            byte_token[byte] = token_to_id(s.as_bytes())
                .ok_or_else(|| format!("GGUF vocab lacks byte token for {ch:?}"))?;
        }

        // Pass 2: merges -> sorted table.
        let file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
        let mut merge_rows: Vec<(u64, u32, u32)> = Vec::with_capacity(merge_count as usize);
        let mut merged_buf = Vec::with_capacity(2 * MAX_TOKEN_CHARS);
        gguf_index::visit_merges(file, index, |rank, entry| {
            let (left, right) = entry
                .split_once(' ')
                .ok_or_else(|| format!("GGUF merge {rank} is not \"A B\""))?;
            if right.contains(' ') {
                return Err(format!("GGUF merge {rank} has extra separators"));
            }
            let l = token_to_id(left.as_bytes())
                .ok_or_else(|| format!("GGUF merge {rank} left side is not a token"))?;
            let r = token_to_id(right.as_bytes())
                .ok_or_else(|| format!("GGUF merge {rank} right side is not a token"))?;
            merged_buf.clear();
            merged_buf.extend_from_slice(left.as_bytes());
            merged_buf.extend_from_slice(right.as_bytes());
            let merged_id = token_to_id(&merged_buf)
                .ok_or_else(|| format!("GGUF merge {rank} result is not a token"))?;
            merge_rows.push(((u64::from(l) << 32) | u64::from(r), rank, merged_id));
            Ok(())
        })?;
        merge_rows.sort_unstable_by_key(|row| row.0);
        if merge_rows.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err("duplicate GGUF merge pair".into());
        }
        drop(sorted_ids);

        // Pass 3: decode the arena strings into real bytes (char_byte inverse).
        let mut arena = Vec::with_capacity(tok_arena.len());
        let mut spans: Vec<(u32, u32)> = Vec::with_capacity(token_count as usize);
        for id in 0..token_count as u32 {
            let start = u32::try_from(arena.len()).map_err(|_| "token arena overflow")?;
            let raw = tok_bytes(id);
            for ch in std::str::from_utf8(raw)
                .map_err(|_| format!("GGUF token {id} is not valid UTF-8"))?
                .chars()
            {
                match char_byte.get(&ch) {
                    Some(b) => arena.push(*b),
                    None => {
                        let mut buf = [0_u8; 4];
                        arena.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            let len = u32::try_from(arena.len() - start as usize)
                .map_err(|_| "token arena entry overflow")?;
            spans.push((start, len));
        }

        // Special/control tokens: split atomically during encode, like HF's
        // added_tokens. GGUF marks them token_type 3 (CONTROL).
        let mut specials: Vec<(u32, Box<str>)> = Vec::new();
        if let Some(type_info) = index.tokenizer_types.as_ref() {
            if type_info.count == token_count {
                let file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
                for (id, t) in gguf_index::read_token_types(file, index)?
                    .into_iter()
                    .enumerate()
                {
                    if t == 3 {
                        let (s, l) = tok_spans[id];
                        let raw = &tok_arena[s as usize..(s + l) as usize];
                        let literal = std::str::from_utf8(raw)
                            .map_err(|_| format!("GGUF token {id} is not valid UTF-8"))?;
                        specials.push((id as u32, literal.into()));
                    }
                }
                specials.sort_by_key(|(_, s)| std::cmp::Reverse(s.len()));
            }
        }
        Ok(Self {
            arena,
            spans,
            byte_token,
            merges: merge_rows,
            specials,
        })
    }

    fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let (start, len) = self.spans.get(id as usize)?;
        Some(&self.arena[*start as usize..(*start + *len) as usize])
    }

    /// Merged token for an adjacent pair, by lowest merge rank.
    fn merged(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = (u64::from(left) << 32) | u64::from(right);
        let pos = self.merges.binary_search_by_key(&key, |r| r.0).ok()?;
        Some((self.merges[pos].1, self.merges[pos].2))
    }

    pub fn vocab_len(&self) -> usize {
        self.spans.len()
    }

    /// FNV-1a over the ordered token bytes — a stable identity check so a
    /// draft model's token IDs can only drive a target whose vocabulary
    /// decodes identically.
    pub fn vocab_fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&(self.spans.len() as u64).to_le_bytes());
        for &(off, len) in &self.spans {
            mix(&len.to_le_bytes());
            mix(&self.arena[off as usize..(off + len) as usize]);
        }
        hash
    }

    /// GGUF pad rows are stored as literal `[PAD{id}]` strings.
    pub fn is_padding(&self, id: u32) -> bool {
        match self.token_bytes(id) {
            Some(b) => b.starts_with(b"[PAD") && b.ends_with(b"]"),
            None => false,
        }
    }

    /// Byte-level BPE encode with qwen2 pre-tokenization.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        if text.is_empty() {
            return Err("prompt must not be empty".into());
        }
        if text.chars().count() > MAX_ENCODE_CHARS {
            return Err("prompt exceeds tokenizer encode limit".into());
        }
        let mut ids = Vec::new();
        // Split off special tokens atomically (HF added_tokens semantics).
        let mut rest = text;
        while !rest.is_empty() {
            if let Some(&(id, ref lit)) = self
                .specials
                .iter()
                .find(|(_, lit)| rest.starts_with(lit.as_ref()))
            {
                ids.push(id);
                rest = &rest[lit.len()..];
                continue;
            }
            // longest run with no special-prefix inside
            let mut end = rest.len();
            for (b, _) in rest.char_indices().skip(1) {
                if self
                    .specials
                    .iter()
                    .any(|(_, lit)| rest[b..].starts_with(lit.as_ref()))
                {
                    end = b;
                    break;
                }
            }
            self.encode_piece(rest[..end].to_string().as_str(), &mut ids);
            rest = &rest[end..];
        }
        if ids.is_empty() {
            return Err("prompt encoded to no tokens".into());
        }
        Ok(ids)
    }

    fn encode_piece(&self, text: &str, ids: &mut Vec<u32>) {
        let chars: Vec<char> = text.chars().collect();
        let offs: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
        for piece in pretokenize(text, &chars, &offs) {
            let mut word: Vec<u32> = piece
                .as_bytes()
                .iter()
                .map(|b| self.byte_token[*b as usize])
                .collect();
            loop {
                let mut best_rank = u32::MAX;
                let mut best_pair = (0_u32, 0_u32);
                let mut best_merged = 0_u32;
                for w in word.windows(2) {
                    if let Some((rank, merged)) = self.merged(w[0], w[1]) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pair = (w[0], w[1]);
                            best_merged = merged;
                        }
                    }
                }
                if best_rank == u32::MAX {
                    break;
                }
                let (l, r) = best_pair;
                let mut next = Vec::with_capacity(word.len());
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == l && word[i + 1] == r {
                        next.push(best_merged);
                        i += 2;
                    } else {
                        next.push(word[i]);
                        i += 1;
                    }
                }
                word = next;
            }
            ids.extend(word);
        }
    }

    /// Decode token ids into raw bytes (UTF-8 lossy on conversion to String).
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut bytes = Vec::new();
        for &id in ids {
            let piece = self
                .token_bytes(id)
                .ok_or_else(|| format!("token id {id} outside {} tokens", self.vocab_len()))?;
            bytes.extend_from_slice(piece);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Incremental decode: append one token's bytes, emit text when the pending
    /// buffer forms complete UTF-8 (mirroring decode_stream buffering).
    pub fn push_token(&self, pending: &mut Vec<u8>, id: u32) -> Result<Option<String>, String> {
        let piece = self
            .token_bytes(id)
            .ok_or_else(|| format!("token id {id} outside {} tokens", self.vocab_len()))?;
        pending.extend_from_slice(piece);
        match std::str::from_utf8(pending) {
            Ok(s) => {
                let out = s.to_string();
                pending.clear();
                Ok(Some(out))
            }
            Err(e) if e.error_len().is_none() => Ok(None),
            Err(e) => {
                let up_to = e.valid_up_to();
                let out = String::from_utf8_lossy(&pending[..up_to]).into_owned();
                pending.drain(..up_to + e.error_len().unwrap_or(0));
                Ok(Some(out))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let offs: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
        pretokenize(text, &chars, &offs)
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    #[test]
    fn byte_map_roundtrips() {
        let (byte_char, char_byte) = build_byte_maps();
        for b in 0..256usize {
            assert_eq!(char_byte[&byte_char[b]], b as u8);
        }
        assert_eq!(byte_char[b' ' as usize], '\u{120}'); // Ġ
        assert_eq!(byte_char[b'!' as usize], '!');
        assert_eq!(byte_char[b'\n' as usize], '\u{10a}'); // Ċ
    }

    #[test]
    fn pretokenize_ascii_prompts() {
        assert_eq!(pieces("Hello"), vec!["Hello"]);
        assert_eq!(pieces("!"), vec!["!"]);
        assert_eq!(pieces("1+1="), vec!["1", "+", "1", "="]);
        assert_eq!(pieces("The sky is"), vec!["The", " sky", " is"]);
        assert_eq!(
            pieces("The capital of France is"),
            vec!["The", " capital", " of", " France", " is"]
        );
    }

    #[test]
    fn pretokenize_whitespace_and_newlines() {
        assert_eq!(pieces("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pieces("a   b"), vec!["a", "  ", " b"]);
        assert_eq!(pieces("a\nb"), vec!["a", "\n", "b"]);
        assert_eq!(pieces("a  \n\n b"), vec!["a", "  \n\n", " b"]);
        assert_eq!(pieces("hi  "), vec!["hi", "  "]);
    }

    #[test]
    fn pretokenize_contractions_and_digits() {
        assert_eq!(pieces("it's"), vec!["it", "'s"]);
        assert_eq!(pieces("IT'LL"), vec!["IT", "'LL"]);
        assert_eq!(pieces("we're"), vec!["we", "'re"]);
        assert_eq!(pieces("12345"), vec!["123", "45"]);
    }

    #[test]
    fn pretokenize_symbols() {
        assert_eq!(pieces("a==b"), vec!["a", "==", "b"]);
        assert_eq!(pieces("a+-*/b"), vec!["a", "+-*/", "b"]);
        assert_eq!(pieces("a !"), vec!["a", " !"]);
    }
}
