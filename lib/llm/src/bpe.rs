//! Qwen's tokenizer: byte-level BPE (the GPT-2 family), read from GGUF.
//!
//! How text becomes tokens:
//!   1. Pre-split the text into "words" (letters, single digits, punctuation,
//!      spaces) — merges never cross these boundaries.
//!   2. Turn every byte into a printable stand-in character (a space becomes
//!      'Ġ', a newline 'Ċ'), so every token is a plain string.
//!   3. Start with one token per byte, then repeatedly apply the merge rule
//!      with the best (lowest) rank, e.g. "Ġ" + "t" → "Ġt".
//!
//! Special tokens like <|im_start|> are never produced by splitting text;
//! the chat code inserts them by id.

use crate::gguf::Gguf;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

pub struct BpeTokenizer<'a> {
    /// id → token text (in byte-level stand-in characters)
    tokens: Vec<&'a str>,
    /// token text → id
    ids: BTreeMap<&'a str, u32>,
    /// (left id, right id) → merge rank (lower = merged first)
    merges: BTreeMap<(u32, u32), u32>,
    /// byte → stand-in character, and back
    byte_to_char: [char; 256],
    char_to_byte: BTreeMap<char, u8>,
    pub im_start: u32,
    pub im_end: u32,
    pub end_of_text: u32,
}

impl<'a> BpeTokenizer<'a> {
    pub fn from_gguf(g: &Gguf<'a>) -> Result<BpeTokenizer<'a>, &'static str> {
        if g.str("tokenizer.ggml.model") != Some("gpt2") {
            return Err("not a byte-level BPE (gpt2) tokenizer");
        }
        let tokens = g.strings("tokenizer.ggml.tokens").ok_or("missing tokenizer.ggml.tokens")?;
        let ids: BTreeMap<&str, u32> = tokens.iter().enumerate().map(|(i, t)| (*t, i as u32)).collect();

        let mut merges = BTreeMap::new();
        for (rank, m) in g.strings("tokenizer.ggml.merges").ok_or("missing tokenizer.ggml.merges")?.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or("bad merge rule")?;
            if let (Some(&a), Some(&b)) = (ids.get(a), ids.get(b)) {
                merges.insert((a, b), rank as u32);
            }
        }

        let byte_to_char = byte_chars();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let special = |name: &str| ids.get(name).copied().ok_or("missing special token");

        Ok(BpeTokenizer {
            im_start: special("<|im_start|>")?,
            im_end: special("<|im_end|>")?,
            end_of_text: special("<|endoftext|>")?,
            tokens,
            ids,
            merges,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Text → token ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for word in pre_split(text) {
            self.encode_word(word, &mut out);
        }
        out
    }

    fn encode_word(&self, word: &str, out: &mut Vec<u32>) {
        // One token per byte, using the stand-in characters.
        let mut buf = [0u8; 4];
        let mut parts: Vec<u32> = word
            .bytes()
            .filter_map(|b| self.ids.get(self.byte_to_char[b as usize].encode_utf8(&mut buf) as &str).copied())
            .collect();

        // Merge the best-ranked neighboring pair until no rule applies.
        let mut joined = String::new();
        loop {
            let best = parts
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&rank| (rank, i)))
                .min();
            let Some((_, i)) = best else { break };
            joined.clear();
            joined.push_str(self.tokens[parts[i] as usize]);
            joined.push_str(self.tokens[parts[i + 1] as usize]);
            match self.ids.get(joined.as_str()) {
                Some(&id) => {
                    parts[i] = id;
                    parts.remove(i + 1);
                }
                None => break, // can't happen with a consistent vocabulary
            }
        }
        out.extend(parts);
    }

    /// Token id → raw bytes (may be part of a multi-byte character).
    pub fn decode(&self, id: u32, out: &mut Vec<u8>) {
        if let Some(text) = self.tokens.get(id as usize) {
            for c in text.chars() {
                if let Some(&b) = self.char_to_byte.get(&c) {
                    out.push(b);
                }
            }
        }
    }
}

/// GPT-2's byte → printable character table: printable bytes stay as they
/// are; the others (space, newline, control bytes...) get characters from 256 up.
fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    table
}

/// Split text into "words" the way Qwen's tokenizer does (its regex,
/// written out by hand):
///   's 't 're 've 'm 'll 'd   |  optional non-letter + letters  |  one digit
///   | optional space + punctuation + newlines  |  whitespace ending in newlines
///   | whitespace not followed by text  |  other whitespace
fn pre_split(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars.get(i).map(|c| c.1);
    let byte = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let is_letter = |c: char| c.is_alphabetic();
    let is_number = |c: char| c.is_numeric();
    let is_newline = |c: char| c == '\r' || c == '\n';

    let mut words = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i].1;
        let start = i;

        // 's 't 're 've 'm 'll 'd
        if c == '\'' {
            let rest: String = chars[i + 1..n.min(i + 3)].iter().map(|c| c.1.to_ascii_lowercase()).collect();
            let len = ["re", "ve", "ll"].iter().find(|s| rest.starts_with(**s)).map(|_| 2).or_else(|| {
                rest.chars().next().filter(|c| matches!(c, 's' | 't' | 'm' | 'd')).map(|_| 1)
            });
            if let Some(len) = len {
                i += 1 + len;
                words.push(&text[byte(start)..byte(i)]);
                continue;
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        let lead = !is_newline(c) && !is_letter(c) && !is_number(c);
        if is_letter(c) || (lead && at(i + 1).is_some_and(is_letter)) {
            i += 1;
            while at(i).is_some_and(is_letter) {
                i += 1;
            }
            words.push(&text[byte(start)..byte(i)]);
            continue;
        }

        // \p{N}  (Qwen splits numbers into single digits)
        if is_number(c) {
            i += 1;
            words.push(&text[byte(start)..byte(i)]);
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |c: char| !c.is_whitespace() && !is_letter(c) && !is_number(c);
        let p = if c == ' ' { i + 1 } else { i };
        if at(p).is_some_and(is_punct) {
            i = p;
            while at(i).is_some_and(is_punct) {
                i += 1;
            }
            while at(i).is_some_and(is_newline) {
                i += 1;
            }
            words.push(&text[byte(start)..byte(i)]);
            continue;
        }

        // Whitespace rules.
        let mut end = i;
        while at(end).is_some_and(|c| c.is_whitespace()) {
            end += 1;
        }
        // \s*[\r\n]+ : up to and including the last newline in the run
        if let Some(last_nl) = (i..end).rev().find(|&k| is_newline(chars[k].1)) {
            i = last_nl + 1;
        } else if end < n && end - i > 1 {
            // \s+(?!\S) : leave the last space to start the next word
            i = end - 1;
        } else {
            // \s+
            i = end.max(i + 1);
        }
        words.push(&text[byte(start)..byte(i)]);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::pre_split;

    #[test]
    fn splits_like_qwen() {
        assert_eq!(pre_split("Hello world"), ["Hello", " world"]);
        assert_eq!(pre_split("I'm 42!"), ["I", "'m", " ", "4", "2", "!"]);
        assert_eq!(pre_split("fn main() {\n    x\n}"), ["fn", " main", "()", " {\n", "   ", " x", "\n", "}"]);
    }
}
