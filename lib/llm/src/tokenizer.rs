//! The tokenizer: converts text to token numbers and back.
//!
//! File format (llama2.c "tokenizer.bin"): the longest piece length (i32),
//! then for each token: a score (f32), a byte length (i32), and the bytes.

use alloc::vec::Vec;

pub struct Tokenizer {
    /// The text of each token, e.g. vocab[931] = b" time".
    vocab: Vec<Vec<u8>>,
    /// Merge priority of each token: higher = merged first during encoding.
    scores: Vec<f32>,
    /// Token ids sorted by their text, for fast lookup by binary search.
    sorted: Vec<usize>,
    /// All 256 single bytes, so raw-byte tokens like "<0x0A>" can be returned as text.
    bytes: [u8; 256],
}

impl Tokenizer {
    pub fn from_bytes(data: &[u8], vocab_size: usize) -> Result<Tokenizer, &'static str> {
        let mut pos = 4; // skip "longest piece length"; we don't need it
        let read4 = |pos: &mut usize| -> Result<[u8; 4], &'static str> {
            let b = data.get(*pos..*pos + 4).ok_or("tokenizer file is truncated")?;
            *pos += 4;
            Ok([b[0], b[1], b[2], b[3]])
        };

        let mut vocab = Vec::with_capacity(vocab_size);
        let mut scores = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            scores.push(f32::from_le_bytes(read4(&mut pos)?));
            let len = i32::from_le_bytes(read4(&mut pos)?) as usize;
            let text = data.get(pos..pos + len).ok_or("tokenizer file is truncated")?;
            vocab.push(text.to_vec());
            pos += len;
        }

        let mut sorted: Vec<usize> = (0..vocab_size).collect();
        sorted.sort_by(|&a, &b| vocab[a].cmp(&vocab[b]));

        let mut bytes = [0u8; 256];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = i as u8;
        }

        Ok(Tokenizer { vocab, scores, sorted, bytes })
    }

    /// Find the token whose text is exactly `text`.
    fn lookup(&self, text: &[u8]) -> Option<usize> {
        self.sorted
            .binary_search_by(|&id| self.vocab[id].as_slice().cmp(text))
            .ok()
            .map(|i| self.sorted[i])
    }

    /// Text → tokens, using byte-pair encoding (BPE).
    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Vec<usize> {
        let mut tokens = Vec::new();
        if bos {
            tokens.push(1); // "beginning of text"
        }
        // Llama tokenizers expect a leading space before the first word.
        if !text.is_empty() {
            if let Some(space) = self.lookup(b" ") {
                tokens.push(space);
            }
        }

        // Start with one token per character.
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            let utf8 = ch.encode_utf8(&mut buf).as_bytes();
            match self.lookup(utf8) {
                Some(id) => tokens.push(id),
                // Unknown character: fall back to its raw bytes. Byte tokens
                // start at id 3 (ids 0-2 are special tokens).
                None => tokens.extend(utf8.iter().map(|&b| b as usize + 3)),
            }
        }

        // Repeatedly merge the neighboring pair with the best score.
        let mut merged = Vec::new();
        loop {
            let mut best: Option<(f32, usize, usize)> = None; // (score, position, new token)
            for i in 0..tokens.len().saturating_sub(1) {
                merged.clear();
                merged.extend_from_slice(&self.vocab[tokens[i]]);
                merged.extend_from_slice(&self.vocab[tokens[i + 1]]);
                if let Some(id) = self.lookup(&merged) {
                    if best.is_none_or(|(score, _, _)| self.scores[id] > score) {
                        best = Some((self.scores[id], i, id));
                    }
                }
            }
            match best {
                Some((_, i, id)) => {
                    tokens[i] = id;
                    tokens.remove(i + 1);
                }
                None => break,
            }
        }

        if eos {
            tokens.push(2); // "end of text"
        }
        tokens
    }

    /// Token → text. `prev` is the token before it (needed for one rule:
    /// the first word's leading space is dropped after "beginning of text").
    pub fn decode(&self, prev: usize, token: usize) -> &[u8] {
        let mut piece = self.vocab[token].as_slice();
        if prev == 1 && piece.first() == Some(&b' ') {
            piece = &piece[1..];
        }
        // Raw byte tokens look like "<0x0A>": return that single byte.
        if piece.len() == 6 && piece.starts_with(b"<0x") && piece[5] == b'>' {
            if let Some(byte) = parse_hex(&piece[3..5]) {
                return &self.bytes[byte as usize..byte as usize + 1];
            }
        }
        piece
    }
}

fn parse_hex(two: &[u8]) -> Option<u8> {
    let digit = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'A'..=b'F' => Some(c - b'A' + 10),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    Some(digit(two[0])? * 16 + digit(two[1])?)
}
