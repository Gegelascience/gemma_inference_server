use half::f16;
use ndarray::{Array1, ArrayD, IxDyn};
use rand::distr::{Distribution, weighted::WeightedIndex};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub struct ModelConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub scale: f32,
}

impl ModelConfig {
    pub fn new<P: AsRef<Path>>(config_file_path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let content = fs::read_to_string(config_file_path)?;
        let cfg: Value = serde_json::from_str(&content)?;

        let dim = cfg["hidden_size"].as_u64().ok_or("Missing hidden_size")? as usize;
        let n_layers = cfg["num_hidden_layers"]
            .as_u64()
            .ok_or("Missing num_hidden_layers")? as usize;
        let n_heads = cfg["num_attention_heads"]
            .as_u64()
            .ok_or("Missing num_attention_heads")? as usize;
        let n_kv_heads = cfg["num_key_value_heads"]
            .as_u64()
            .ok_or("Missing num_key_value_heads")? as usize;
        let head_dim = cfg["head_dim"].as_u64().ok_or("Missing head_dim")? as usize;
        let eps = cfg["rms_norm_eps"]
            .as_f64()
            .ok_or("Missing rms_norm_eps")? as f32;

        let query_pre_attn_scalar = cfg
            .get("query_pre_attn_scalar")
            .and_then(|v| v.as_f64())
            .unwrap_or(256.0) as f32;

        let scale = 1.0 / query_pre_attn_scalar.sqrt();

        Ok(Self {
            
            dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            eps,
            scale,
        })
    }
}

/// Lit un fichier .safetensors en pur Rust et convertit les tenseurs bfloat16/f16 en float32.
pub fn load_safetensors_bf16_to_fp32<P: AsRef<Path>>(
    filepath: P,
) -> Result<HashMap<String, ArrayD<f32>>, Box<dyn std::error::Error>> {
    let file = File::open(filepath)?;
    let mut reader = BufReader::new(file);

    // 1. Les 8 premiers octets donnent la taille de l'en-tête JSON (entier 64 bits little-endian)
    let mut header_size_bytes = [0u8; 8];
    reader.read_exact(&mut header_size_bytes)?;
    let header_size = u64::from_le_bytes(header_size_bytes);

    // 2. Lecture de l'en-tête JSON contenant les noms, formes et positions des tenseurs
    let mut header_bytes = vec![0u8; header_size as usize];
    reader.read_exact(&mut header_bytes)?;
    let header: Value = serde_json::from_slice(&header_bytes)?;

    // Le début des données brutes se situe juste après les 8 octets + l'en-tête
    let data_start = 8 + header_size;

    let mut weights = HashMap::new();
    let header_obj = header
        .as_object()
        .ok_or("En-tête safetensors invalide (objet JSON attendu)")?;

    for (name, info) in header_obj {
        if name == "__metadata__" {
            continue;
        }

        let dtype = info["dtype"].as_str().ok_or("dtype manquant")?;
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .ok_or("shape manquant")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();

        let offsets = info["data_offsets"]
            .as_array()
            .ok_or("data_offsets manquant")?;
        let start_offset = offsets[0].as_u64().ok_or("start_offset invalide")?;
        let end_offset = offsets[1].as_u64().ok_or("end_offset invalide")?;
        let num_bytes = (end_offset - start_offset) as usize;

        // 3. Positionnement et lecture des octets bruts du tenseur
        reader.seek(SeekFrom::Start(data_start + start_offset))?;
        let mut raw_bytes = vec![0u8; num_bytes];
        reader.read_exact(&mut raw_bytes)?;

        // 4. Conversion selon le type stocké
        let data_f32: Vec<f32> = match dtype {
            "BF16" => raw_bytes
                .chunks_exact(2)
                .map(|b| {
                    let u16_val = u16::from_le_bytes([b[0], b[1]]);
                    f32::from_bits((u16_val as u32) << 16)
                })
                .collect(),
            "F32" => raw_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            "F16" => raw_bytes
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            _ => continue,
        };

        let array = ArrayD::from_shape_vec(IxDyn(&shape), data_f32)?;
        weights.insert(name.clone(), array);
    }

    Ok(weights)
}

/// Sélectionne le prochain token à partir des logits bruts en appliquant :
/// repetition_penalty -> temperature -> top_k -> top_p -> tirage aléatoire.
pub fn sample_token(
    logits_in: &Array1<f32>,
    generated_ids: &[usize],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
) -> usize {
    // On travaille sur une copie en float32 pour ne pas modifier le tableau d'origine
    let mut logits = logits_in.to_vec();

    // 1. Pénalité de répétition sur les tokens déjà vus
    if !generated_ids.is_empty() && repetition_penalty != 1.0 {
        let unique_ids: HashSet<usize> = generated_ids.iter().copied().collect();
        for &id in &unique_ids {
            if id < logits.len() {
                if logits[id] > 0.0 {
                    logits[id] /= repetition_penalty;
                } else {
                    logits[id] *= repetition_penalty;
                }
            }
        }
    }

    // Si température <= 0, on retombe sur le choix glouton (déterministe)
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
    }

    // 2. Application de la température
    for val in &mut logits {
        *val /= temperature;
    }

    // 3. Filtrage Top-K (on ne garde que les K plus grands logits)
    if top_k > 0 && top_k < logits.len() {
        let mut sorted_vals = logits.clone();
        let kth_idx = sorted_vals.len() - top_k;
        // select_nth_unstable_by trouve le K-ième élément en temps linéaire O(N)
        let (_, &mut kth_val, _) =
            sorted_vals.select_nth_unstable_by(kth_idx, |a, b| a.total_cmp(b));
        for val in &mut logits {
            if *val < kth_val {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    // 4. Conversion en probabilités (Softmax numériquement stable)
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum_exp: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum_exp;
    }

    // 5. Filtrage Top-P (Nucleus Sampling)
    if top_p > 0.0 && top_p < 1.0 {
        let mut sorted_indices: Vec<usize> = (0..probs.len()).collect();
        sorted_indices.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));

        let mut cumulative_prob = 0.0;
        let mut cutoff_reached = false;

        for (rank, &idx) in sorted_indices.iter().enumerate() {
            if cutoff_reached && rank > 0 {
                probs[idx] = 0.0;
            } else {
                cumulative_prob += probs[idx];
                if cumulative_prob > top_p {
                    cutoff_reached = true;
                }
            }
        }

        // Renormalisation
        let sum_probs: f32 = probs.iter().sum();
        if sum_probs > 0.0 {
            for p in &mut probs {
                *p /= sum_probs;
            }
        }
    }

    // 6. Tirage pondéré aléatoire selon la distribution finale
    let mut rng = rand::rng();
    match WeightedIndex::new(&probs) {
        Ok(dist) => dist.sample(&mut rng),
        Err(_) => 0,
    }
}

/// Accumule les tokens en streaming jusqu'à former des caractères UTF-8 valides.


/// Trait permettant d'utiliser StreamDecoder avec UnifiedTokenizer (ou tout autre tokenizer compatible)
pub trait ByteTokenizer {
    fn token_to_bytes(&self, token_id: usize, skip_special_tokens: bool) -> Vec<u8>;
}

/// Décodeur incrémental UTF-8 (équivalent de codecs.getincrementaldecoder("utf-8"))
pub struct StreamDecoder<'a, T: ByteTokenizer> {
    tokenizer: &'a T,
    skip_special_tokens: bool,
    byte_buffer: Vec<u8>,
}

impl<'a, T: ByteTokenizer> StreamDecoder<'a, T> {
    pub fn new(tokenizer: &'a T, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            skip_special_tokens,
            byte_buffer: Vec::new(),
        }
    }

    /// Décode un token au fil de l'eau et affiche/retourne le texte prêt.
    pub fn push(&mut self, token_id: usize, flush_stdout: bool) -> String {
        let chunk_bytes = self.tokenizer.token_to_bytes(token_id, self.skip_special_tokens);
        self.byte_buffer.extend_from_slice(&chunk_bytes);
        let text = match std::str::from_utf8(&self.byte_buffer) {
            Ok(valid_str) => {
                let res = valid_str.to_string();
                self.byte_buffer.clear();
                res
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let res = std::str::from_utf8(&self.byte_buffer[..valid_up_to]).unwrap_or("").to_string();
                if e.error_len().is_some() {
                    // Séquence invalide avérée : remplacement par \u{FFFD} et avancement
                    self.byte_buffer.drain(..valid_up_to + e.error_len().unwrap());
                    format!("{}\u{FFFD}", res)
                } else {
                    // Fin du buffer au milieu d'un caractère multi-octets : on conserve le reste
                    self.byte_buffer.drain(..valid_up_to);
                    res
                }
            }
        };
        if !text.is_empty() && flush_stdout {
            print!("{}", text);
            let _ = io::stdout().flush();
        }
        text
    }
    /// Vide les éventuels octets résiduels en fin de génération.
    pub fn flush(&mut self, flush_stdout: bool) -> String {
        if self.byte_buffer.is_empty() {
            return String::new();
        }
        let text = String::from_utf8_lossy(&self.byte_buffer).into_owned();
        self.byte_buffer.clear();
        if !text.is_empty() && flush_stdout {
            print!("{}", text);
            let _ = io::stdout().flush();
        }
        text
    }
}

pub fn default_max_tokens() -> usize { 256 }
pub fn default_temp() -> f32 { 0.7 }
pub fn default_top_k() -> usize { 50 }
pub fn default_top_p() -> f32 { 0.9 }
pub fn default_rep_penalty() -> f32 { 1.1 }