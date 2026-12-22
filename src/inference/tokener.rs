use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use crate::inference::utils::ByteTokenizer;


/// Tokenizer BPE pur Rust lisant directement le fichier tokenizer.json de Gemma 3.
pub struct Gemma3Tokenizer {
    pub vocab: HashMap<String, usize>,
    pub id_to_token: HashMap<usize, String>,
    pub special_tokens: HashMap<String, usize>,
    special_pattern: Option<Regex>,
    bpe_ranks: HashMap<(String, String), usize>,
    cache: HashMap<String, Vec<String>>,
    pub eos_token_id: usize,
}

impl Gemma3Tokenizer {
    pub fn new<P: AsRef<Path>>(tokenizer_json_path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let content = fs::read_to_string(tokenizer_json_path)?;
        let data: Value = serde_json::from_str(&content)?;

        // 1. Vocabulaire : texte -> ID et ID -> texte
        let mut vocab = HashMap::new();
        let mut id_to_token = HashMap::new();

        if let Some(vocab_obj) = data["model"]["vocab"].as_object() {
            for (tok, idx_val) in vocab_obj {
                if let Some(idx) = idx_val.as_u64() {
                    let idx = idx as usize;
                    vocab.insert(tok.clone(), idx);
                    id_to_token.insert(idx, tok.clone());
                }
            }
        }

        // 2. Ajout des tokens spéciaux (added_tokens)
        let mut special_tokens = HashMap::new();
        if let Some(added_tokens) = data["added_tokens"].as_array() {
            for item in added_tokens {
                if let (Some(content), Some(idx)) = (item["content"].as_str(), item["id"].as_u64()) {
                    let idx = idx as usize;
                    let content_str = content.to_string();
                    vocab.insert(content_str.clone(), idx);
                    id_to_token.insert(idx, content_str.clone());
                    special_tokens.insert(content_str, idx);
                }
            }
        }

        // Expression régulière pour isoler les tokens spéciaux (triés du plus long au plus court)
        let special_pattern = if !special_tokens.is_empty() {
            let mut sorted_specials: Vec<&String> = special_tokens.keys().collect();
            sorted_specials.sort_by_key(|s| std::cmp::Reverse(s.len()));

            let pattern_str = sorted_specials
                .into_iter()
                .map(|s| regex::escape(s))
                .collect::<Vec<String>>()
                .join("|");
            Some(Regex::new(&pattern_str)?)
        } else {
            None
        };

        // 3. Règles de fusion BPE : (token_a, token_b) -> rang de priorité
        let mut bpe_ranks = HashMap::new();
        if let Some(merges) = data["model"]["merges"].as_array() {
            for (rank, merge) in merges.iter().enumerate() {
                if let Some(s) = merge.as_str() {
                    let parts: Vec<&str> = s.split(' ').collect();
                    if parts.len() == 2 {
                        bpe_ranks.insert((parts[0].to_string(), parts[1].to_string()), rank);
                    }
                } else if let Some(arr) = merge.as_array() {
                    if arr.len() == 2 {
                        if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                            bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let eos_token_id = *vocab.get("<eos>").unwrap_or(&1);

        Ok(Self {
            vocab,
            id_to_token,
            special_tokens,
            special_pattern,
            bpe_ranks,
            cache: HashMap::new(),
            eos_token_id,
        })
    }

    /// Applique l'algorithme Byte-Pair Encoding sur un morceau de texte.
    fn bpe(&mut self, word: &str) -> Vec<String> {
        if let Some(cached) = self.cache.get(word) {
            return cached.clone();
        }

        let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();

        while symbols.len() > 1 {
            // Trouver la paire adjacente avec le plus petit rang dans self.bpe_ranks
            let mut best_pair: Option<(String, String)> = None;
            let mut best_rank = usize::MAX;

            for i in 0..symbols.len() - 1 {
                let pair = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(pair);
                    }
                }
            }

            let Some((first, second)) = best_pair else {
                break; // Plus aucune fusion possible
            };

            // Fusionner toutes les occurrences de best_pair
            let mut new_symbols = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i < symbols.len() - 1 && symbols[i] == first && symbols[i + 1] == second {
                    new_symbols.push(format!("{}{}", first, second));
                    i += 2;
                } else {
                    new_symbols.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = new_symbols;
        }

        self.cache.insert(word.to_string(), symbols.clone());
        symbols
    }

    /// Convertit une chaîne de caractères en liste d'IDs.
    pub fn encode(&mut self, text: &str, add_bos: bool) -> Vec<usize> {
        let mut token_ids = Vec::new();
        if add_bos {
            if let Some(&bos_id) = self.vocab.get("<bos>") {
                token_ids.push(bos_id);
            }
        }

        // Reproduction exacte de re.split("(...)", text) pour conserver les délimiteurs
        let mut chunks = Vec::new();
        if let Some(ref re) = self.special_pattern {
            let mut last_end = 0;
            for mat in re.find_iter(text) {
                if mat.start() > last_end {
                    chunks.push(&text[last_end..mat.start()]);
                }
                chunks.push(mat.as_str());
                last_end = mat.end();
            }
            if last_end < text.len() {
                chunks.push(&text[last_end..]);
            }
        } else {
            chunks.push(text);
        }

        for chunk in chunks {
            if chunk.is_empty() {
                continue;
            }
            if let Some(&special_id) = self.special_tokens.get(chunk) {
                token_ids.push(special_id);
            } else {
                // Gemma remplace les espaces par '▁' (U+2581)
                let normalized = chunk.replace(' ', "▁");
                for sub_token in self.bpe(&normalized) {
                    if let Some(&id) = self.vocab.get(&sub_token) {
                        token_ids.push(id);
                    } else {
                        // Repli sur les octets bruts UTF-8 (<0xXX>) pour les caractères inconnus
                        for &byte in sub_token.as_bytes() {
                            let byte_tok = format!("<0x{:02X}>", byte);
                            if let Some(&id) = self.vocab.get(&byte_tok) {
                                token_ids.push(id);
                            }
                        }
                    }
                }
            }
        }

        token_ids
    }

    /// Reconstruit le texte à partir d'une liste d'IDs.
    pub fn decode(&self, token_ids: &[usize]) -> String {
        let mut pieces = Vec::new();
        let mut byte_buffer: Vec<u8> = Vec::new();

        for &idx in token_ids {
            let tok = match self.id_to_token.get(&idx) {
                Some(t) => t.as_str(),
                None => continue,
            };

            // Ignorer les balises de contrôle à l'affichage
            if matches!(
                tok,
                "<bos>" | "<eos>" | "<pad>" | "<start_of_turn>" | "<end_of_turn>"
            ) {
                continue;
            }

            // Gestion des tokens d'octets bruts (<0xXX>) pour reconstruire les accents/emojis
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(byte) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_buffer.push(byte);
                    continue;
                }
            }

            if !byte_buffer.is_empty() {
                pieces.push(String::from_utf8_lossy(&byte_buffer).into_owned());
                byte_buffer.clear();
            }
            pieces.push(tok.to_string());
        }

        if !byte_buffer.is_empty() {
            pieces.push(String::from_utf8_lossy(&byte_buffer).into_owned());
        }

        // Remplacement inverse de '▁' par un espace standard
        pieces.concat().replace('▁', " ")
    }
}

impl ByteTokenizer for Gemma3Tokenizer {
    fn token_to_bytes(&self, token_id: usize, skip_special_tokens: bool) -> Vec<u8> {
        let Some(tok) = self.id_to_token.get(&token_id) else {
            return Vec::new();
        };

        if skip_special_tokens
            && matches!(
                tok.as_str(),
                "<bos>" | "<eos>" | "<pad>" | "<start_of_turn>" | "<end_of_turn>"
            )
        {
            return Vec::new();
        }

        if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(byte) = u8::from_str_radix(&tok[3..5], 16) {
                return vec![byte];
            }
        }

        tok.replace('▁', " ").into_bytes()
    }
}