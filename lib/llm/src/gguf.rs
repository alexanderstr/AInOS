//! Reader for GGUF, the standard file format for local language models.
//!
//! Layout:
//!   "GGUF" | version | tensor count | metadata count
//!   metadata: key → value pairs (architecture, sizes, the whole tokenizer...)
//!   tensor table: name, shape, type, offset of each weight table
//!   (padding) | tensor data
//!
//! Zero copy: `Gguf` borrows the file's bytes. Weight tables are returned as
//! slices into the file, never copied.

use alloc::vec::Vec;

pub const TYPE_F32: u32 = 0;
pub const TYPE_F16: u32 = 1;
pub const TYPE_Q4_0: u32 = 2;
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_Q6_K: u32 = 14;

/// A metadata value.
#[derive(Debug)]
pub enum Value<'a> {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(&'a str),
    Array(Vec<Value<'a>>),
}

pub struct Tensor<'a> {
    pub name: &'a str,
    /// Shape, GGUF order: dims[0] = length of one row.
    pub dims: Vec<u64>,
    pub kind: u32,
    pub data: &'a [u8],
}

impl Tensor<'_> {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

pub struct Gguf<'a> {
    pub metadata: Vec<(&'a str, Value<'a>)>,
    pub tensors: Vec<Tensor<'a>>,
}

/// Reads numbers and strings from the file front to back.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

type R<T> = Result<T, &'static str>;

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> R<&'a [u8]> {
        let b = self.data.get(self.pos..self.pos + n).ok_or("GGUF file is truncated")?;
        self.pos += n;
        Ok(b)
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> R<&'a str> {
        let n = self.u64()? as usize;
        core::str::from_utf8(self.bytes(n)?).map_err(|_| "GGUF string is not UTF-8")
    }
    fn value(&mut self, kind: u32) -> R<Value<'a>> {
        let int = |b: &[u8]| -> i64 {
            match b.len() {
                1 => b[0] as i64,
                2 => u16::from_le_bytes([b[0], b[1]]) as i64,
                4 => u32::from_le_bytes(b.try_into().unwrap()) as i64,
                _ => u64::from_le_bytes(b.try_into().unwrap()) as i64,
            }
        };
        Ok(match kind {
            0 | 1 => Value::Int(int(self.bytes(1)?)), // u8, i8
            2 | 3 => Value::Int(int(self.bytes(2)?)), // u16, i16
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(self.bytes(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let item_kind = self.u32()?;
                let count = self.u64()? as usize;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.value(item_kind)?);
                }
                Value::Array(items)
            }
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_le_bytes(self.bytes(8)?.try_into().unwrap())),
            _ => return Err("unknown GGUF value type"),
        })
    }
}

impl<'a> Gguf<'a> {
    pub fn parse(data: &'a [u8]) -> R<Gguf<'a>> {
        let mut r = Reader { data, pos: 0 };
        if r.bytes(4)? != b"GGUF" {
            return Err("not a GGUF file");
        }
        if r.u32()? != 3 {
            return Err("unsupported GGUF version (need 3)");
        }
        let tensor_count = r.u64()? as usize;
        let meta_count = r.u64()? as usize;

        let mut metadata = Vec::with_capacity(meta_count);
        for _ in 0..meta_count {
            let key = r.str()?;
            let kind = r.u32()?;
            metadata.push((key, r.value(kind)?));
        }

        // Tensor table: remember shape, type and offset; size comes from the type.
        let mut infos = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.str()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let kind = r.u32()?;
            let offset = r.u64()? as usize;
            infos.push((name, dims, kind, offset));
        }

        // Tensor data starts at the next multiple of `general.alignment` (default 32).
        let gguf = Gguf { metadata, tensors: Vec::new() };
        let align = gguf.int("general.alignment").unwrap_or(32) as usize;
        let data_start = r.pos.next_multiple_of(align);

        let mut tensors = Vec::with_capacity(tensor_count);
        for (name, dims, kind, offset) in infos {
            let elements: u64 = dims.iter().product();
            let size = match kind {
                TYPE_F32 => elements * 4,
                TYPE_F16 => elements * 2,
                TYPE_Q8_0 => elements / 32 * 34,
                TYPE_Q4_0 => elements / 32 * 18,
                TYPE_Q6_K => elements / 256 * 210,
                _ => return Err("unsupported tensor type (only F32, F16, Q8_0, Q4_0, Q6_K)"),
            } as usize;
            let start = data_start + offset;
            let data = data.get(start..start + size).ok_or("tensor data outside the file")?;
            tensors.push(Tensor { name, dims, kind, data });
        }
        Ok(Gguf { metadata: gguf.metadata, tensors })
    }

    pub fn get(&self, key: &str) -> Option<&Value<'a>> {
        self.metadata.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
    }

    pub fn int(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn float(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn str(&self, key: &str) -> Option<&'a str> {
        match self.get(key)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// A metadata array of strings (e.g. the tokenizer's vocabulary).
    pub fn strings(&self, key: &str) -> Option<Vec<&'a str>> {
        match self.get(key)? {
            Value::Array(items) => items.iter().map(|v| if let Value::Str(s) = v { Some(*s) } else { None }).collect(),
            _ => None,
        }
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor<'a>> {
        self.tensors.iter().find(|t| t.name == name)
    }
}
