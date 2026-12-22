use crate::inference::cache_kv::KVCache;
use crate::inference::tokener::Gemma3Tokenizer;
use crate::inference::utils::{load_safetensors_bf16_to_fp32, sample_token, ModelConfig, StreamDecoder};
use ndarray::{s, Array1, Array2, Array3, ArrayD, ArrayView1, ArrayView2, ArrayView3, Axis, Ix1, Ix2};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

pub struct Gemma3RustFast {
    pub model_config: ModelConfig,
    pub tokenizer: Gemma3Tokenizer,
    pub weights: HashMap<String, ArrayD<f32>>,
    pub theta_cache: Vec<f32>,
}

pub struct ChatSession {
    pub cache: KVCache,
    pub all_tokens: Vec<usize>,
    pub is_first_turn: bool,
    pub max_context_len: usize,
}

impl Gemma3RustFast {
    pub fn new<P: AsRef<Path>>(model_dir: P) -> Result<Self, Box<dyn std::error::Error>> {
        let base_dir = model_dir.as_ref();
        let model_config = ModelConfig::new(base_dir.join("config.json"))?;
        let tokenizer = Gemma3Tokenizer::new(base_dir.join("tokenizer.json"))?;

        println!("Chargement des poids...");
        let mut weights = load_safetensors_bf16_to_fp32(base_dir.join("model.safetensors"))?;

        println!("Précalcul des transposées...");
        let proj_suffixes = [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];

        let keys: Vec<String> = weights.keys().cloned().collect();
        for key in keys {
            if proj_suffixes.iter().any(|&suffix| key.ends_with(suffix)) {
                let w_t = weights[&key]
                    .view()
                    .into_dimensionality::<Ix2>()?
                    .t()
                    .as_standard_layout()
                    .into_owned()
                    .into_dyn();
                weights.insert(format!("{}_T", key), w_t);
            }
        }

        let embed_t = weights["model.embed_tokens.weight"]
            .view()
            .into_dimensionality::<Ix2>()?
            .t()
            .as_standard_layout()
            .into_owned()
            .into_dyn();
        weights.insert("model.embed_tokens.weight_T".to_string(), embed_t);

        // Initialisation des thetas pour le RoPE
        let mut theta_cache = Vec::with_capacity(model_config.n_layers);
        for i in 0..model_config.n_layers {
            let theta = if (i + 1) % 6 == 0 {
                1_000_000.0
            } else {
                10_000.0
            };
            theta_cache.push(theta);
        }

        Ok(Self {
            model_config,
            tokenizer,
            weights,
            theta_cache,
        })
    }

    /// Crée une instance de KVCache dimensionnée pour ce modèle.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(
            self.model_config.n_layers,
            max_seq_len,
            self.model_config.n_kv_heads,
            self.model_config.head_dim,
        )
    }

    /// Helpers pour récupérer rapidement les vues 1D ou 2D des poids
    #[inline]
    fn w1(&self, name: &str) -> ArrayView1<'_, f32> {
        self.weights[name].view().into_dimensionality::<Ix1>().unwrap()
    }

    #[inline]
    fn w2(&self, name: &str) -> ArrayView2<'_, f32> {
        self.weights[name].view().into_dimensionality::<Ix2>().unwrap()
    }

    /// RMSNorm sur une matrice 2D [seq_len, dim]
    fn rms_norm_2d(&self, x: &Array2<f32>, weight: ArrayView1<f32>) -> Array2<f32> {
        let sq_mean = x.mapv(|v| v * v).mean_axis(Axis(1)).unwrap().insert_axis(Axis(1));
        let inv_norm = (sq_mean + self.model_config.eps).mapv(|v| 1.0 / v.sqrt());
        let scale = weight.mapv(|w| 1.0 + w);
        (x * &inv_norm) * &scale
    }

    /// RMSNorm sur un tenseur 3D [seq_len, n_heads, head_dim]
    fn rms_norm_3d(&self, x: &Array3<f32>, weight: ArrayView1<f32>) -> Array3<f32> {
        let sq_mean = x.mapv(|v| v * v).mean_axis(Axis(2)).unwrap().insert_axis(Axis(2));
        let inv_norm = (sq_mean + self.model_config.eps).mapv(|v| 1.0 / v.sqrt());
        let scale = weight.mapv(|w| 1.0 + w);
        (x * &inv_norm) * &scale
    }

    fn gelu(&self, x: &Array2<f32>) -> Array2<f32> {
        let c = (2.0 / PI).sqrt();
        x.mapv(|v| 0.5 * v * (1.0 + (c * (v + 0.044715 * v.powi(3))).tanh()))
    }

    fn softmax_3d(&self, x: &Array3<f32>) -> Array3<f32> {
        let mut out = x.clone();
        for mut row in out.lanes_mut(Axis(2)) {
            let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for v in row.iter_mut() {
                *v = (*v - max_val).exp();
                sum += *v;
            }
            for v in row.iter_mut() {
                *v /= sum;
            }
        }
        out
    }

    fn apply_rope(&self, x: &Array3<f32>, start_pos: usize, theta_base: f32) -> Array3<f32> {
        let (seq_len, n_heads, head_dim) = x.dim();
        let half_dim = head_dim / 2;

        let freqs: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / theta_base.powf(i as f32 / half_dim as f32))
            .collect();

        let mut out = Array3::<f32>::zeros((seq_len, n_heads, head_dim));
        for s in 0..seq_len {
            let pos = (start_pos + s) as f32;
            for d in 0..half_dim {
                let angle = pos * freqs[d];
                let (sin_a, cos_a) = angle.sin_cos();
                for h in 0..n_heads {
                    let x1 = x[[s, h, d]];
                    let x2 = x[[s, h, d + half_dim]];
                    out[[s, h, d]] = x1 * cos_a - x2 * sin_a;
                    out[[s, h, d + half_dim]] = x1 * sin_a + x2 * cos_a;
                }
            }
        }
        out
    }

    /// Répète chaque tête KV `n_rep` fois sur l'axe 1 (équivalent de np.repeat(..., axis=1))
    fn repeat_kv(&self, x: ArrayView3<f32>, n_rep: usize) -> Array3<f32> {
        if n_rep == 1 {
            return x.to_owned();
        }
        let (seq_len, n_kv_heads, head_dim) = x.dim();
        let mut out = Array3::<f32>::zeros((seq_len, n_kv_heads * n_rep, head_dim));
        for s in 0..seq_len {
            for h in 0..n_kv_heads {
                let slice = x.slice(s![s, h, ..]);
                for r in 0..n_rep {
                    out.slice_mut(s![s, h * n_rep + r, ..]).assign(&slice);
                }
            }
        }
        out
    }

    pub fn forward(&self, token_ids: &[usize], cache: &mut KVCache) -> Result<Array1<f32>, String> {
        let seq_len = token_ids.len();
        let start_pos = cache.seq_len;
        let total_seq_len = start_pos + seq_len;
        let dim = self.model_config.dim;

        // 1. Embeddings + mise à l'échelle sqrt(dim)
        let embed_table = self.w2("model.embed_tokens.weight");
        let scale_embed = (dim as f32).sqrt();
        let mut h = Array2::<f32>::zeros((seq_len, dim));
        for (idx, &tok_id) in token_ids.iter().enumerate() {
            let row = embed_table.row(tok_id);
            h.row_mut(idx).assign(&(&row * scale_embed));
        }

        let n_heads = self.model_config.n_heads;
        let n_kv_heads = self.model_config.n_kv_heads;
        let head_dim = self.model_config.head_dim;
        let n_rep = n_heads / n_kv_heads;

        // Optionnel : si votre ModelConfig expose sliding_window (ex. Some(512) ou Some(1024)),
        // adaptez cette valeur selon config.json.
        let sliding_window: Option<usize> = None;

        for i in 0..self.model_config.n_layers {
            let prefix = format!("model.layers.{}", i);
            let is_global_attn = (i + 1) % 6 == 0;

            // Masque causal + fenêtre glissante éventuelle sur l'historique complet [seq_len, total_seq_len]
            let mut mask = Array2::<f32>::zeros((seq_len, total_seq_len));
            for q_idx in 0..seq_len {
                let q_pos = start_pos + q_idx;
                for k_pos in 0..total_seq_len {
                    let future = k_pos > q_pos;
                    let outside_window = if !is_global_attn {
                        sliding_window
                            .map(|w| q_pos >= w && k_pos <= q_pos - w)
                            .unwrap_or(false)
                    } else {
                        false
                    };
                    if future || outside_window {
                        mask[[q_idx, k_pos]] = -1e9;
                    }
                }
            }

            // 2. Projections Q, K, V
            let h_norm = self.rms_norm_2d(&h, self.w1(&format!("{}.input_layernorm.weight", prefix)));

            let q = h_norm
                .dot(&self.w2(&format!("{}.self_attn.q_proj.weight_T", prefix)))
                .into_shape_with_order((seq_len, n_heads, head_dim))
                .map_err(|e| e.to_string())?;
            let k = h_norm
                .dot(&self.w2(&format!("{}.self_attn.k_proj.weight_T", prefix)))
                .into_shape_with_order((seq_len, n_kv_heads, head_dim))
                .map_err(|e| e.to_string())?;
            let v = h_norm
                .dot(&self.w2(&format!("{}.self_attn.v_proj.weight_T", prefix)))
                .into_shape_with_order((seq_len, n_kv_heads, head_dim))
                .map_err(|e| e.to_string())?;

            // 3. QK-Norm & RoPE
            let q = self.rms_norm_3d(&q, self.w1(&format!("{}.self_attn.q_norm.weight", prefix)));
            let k = self.rms_norm_3d(&k, self.w1(&format!("{}.self_attn.k_norm.weight", prefix)));

            let q = self.apply_rope(&q, start_pos, self.theta_cache[i]);
            let k = self.apply_rope(&k, start_pos, self.theta_cache[i]);

            // 4. Mise à jour du KVCache
            let (k_cached, v_cached) = cache.update(i, k.view(), v.view())?;
            let k_rep = self.repeat_kv(k_cached, n_rep);
            let v_rep = self.repeat_kv(v_cached, n_rep);

            // 5. Attention
            let mut scores = Array3::<f32>::zeros((n_heads, seq_len, total_seq_len));
            for head in 0..n_heads {
                let q_h = q.slice(s![.., head, ..]);
                let k_h = k_rep.slice(s![.., head, ..]);
                let head_scores = q_h.dot(&k_h.t()) * self.model_config.scale + &mask;
                scores.slice_mut(s![head, .., ..]).assign(&head_scores);
            }

            let probs = self.softmax_3d(&scores);

            let mut attn_out = Array3::zeros((seq_len, n_heads, head_dim));
            for head in 0..n_heads {
                let p_h = probs.slice(s![head, .., ..]);
                let v_h = v_rep.slice(s![.., head, ..]);
                attn_out.slice_mut(s![.., head, ..]).assign(&p_h.dot(&v_h));
            }
            let attn_out_2d = attn_out
                .into_shape_with_order((seq_len, n_heads * head_dim))
                .map_err(|e| e.to_string())?;
            let attn_proj = attn_out_2d.dot(&self.w2(&format!("{}.self_attn.o_proj.weight_T", prefix)));
            h = &h + &self.rms_norm_2d(
                &attn_proj,
                self.w1(&format!("{}.post_attention_layernorm.weight", prefix)),
            );

            // 6. MLP (GeGLU)
            let mlp_in = self.rms_norm_2d(
                &h,
                self.w1(&format!("{}.pre_feedforward_layernorm.weight", prefix)),
            );
            let gate = self.gelu(&mlp_in.dot(&self.w2(&format!("{}.mlp.gate_proj.weight_T", prefix))));
            let up = mlp_in.dot(&self.w2(&format!("{}.mlp.up_proj.weight_T", prefix)));
            let mlp_out = (&gate * &up).dot(&self.w2(&format!("{}.mlp.down_proj.weight_T", prefix)));
            h = &h + &self.rms_norm_2d(
                &mlp_out,
                self.w1(&format!("{}.post_feedforward_layernorm.weight", prefix)),
            );
        }

        cache.advance(seq_len)?;
        let h_final = self.rms_norm_2d(&h, self.w1("model.norm.weight"));
        let last_hidden = h_final.row(seq_len - 1);

        let logits = if self.weights.contains_key("lm_head.weight_T") {
            last_hidden.dot(&self.w2("lm_head.weight_T"))
        } else {
            last_hidden.dot(&self.w2("model.embed_tokens.weight_T"))
        };
        Ok(logits)
    }
    
    pub fn generate(
        &mut self,
        prompt: &str,
        system_prompt: Option<&str>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
    ) -> Result<String, String> {
        let formatted = match system_prompt {
            Some(sys) if !sys.trim().is_empty() => format!(
                "<start_of_turn>user\n{}\n\n{}<end_of_turn>\n<start_of_turn>model\n",
                sys.trim(),
                prompt
            ),
            _ => format!(
                "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
                prompt
            ),
        };
        let tokens = self.tokenizer.encode(&formatted, true);
        let mut all_tokens = tokens.clone();
        let mut cache = self.create_cache(tokens.len() + max_new_tokens);
        // Prefill
        let t0 = Instant::now();
        let mut logits = self.forward(&tokens, &mut cache)?;
        println!(
            "[Prefill : {} tokens en {:.2}s]",
            cache.seq_len,
            t0.elapsed().as_secs_f32()
        );
        // Decode
        let mut stream = StreamDecoder::new(&self.tokenizer, true);
        let mut final_output = String::new();
        print!("Gemma : ");
        let _ = io::stdout().flush();
        for _ in 0..max_new_tokens {
            let next_token = sample_token(
                &logits,
                &all_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
            );
            if next_token == self.tokenizer.eos_token_id || next_token == 106 {
                break;
            }
            all_tokens.push(next_token);
            let chunk = stream.push(next_token, false);
            if !chunk.is_empty() {
                final_output.push_str(&chunk);
                print!("{}", chunk);
                let _ = io::stdout().flush();
            }
            logits = self.forward(&[next_token], &mut cache)?;
        }
        let end_chunk = stream.flush(false);
        println!("{}", end_chunk);
        final_output.push_str(&end_chunk);
        Ok(final_output)
    }

    pub fn new_chat_session(&self, max_context_len: usize) -> ChatSession {
        ChatSession {
            cache: self.create_cache(max_context_len),
            all_tokens: Vec::new(),
            is_first_turn: true,
            max_context_len,
        }
    }

    /// Exécute un seul tour de chat en réutilisant le KVCache de la session.
    /// `on_token` retourne `false` pour interrompre la génération (ex. client déconnecté).
    pub fn chat_turn<F>(
        &mut self,
        session: &mut ChatSession,
        user_input: &str,
        system_prompt: Option<&str>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        mut on_token: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str) -> bool,
    {
        let user_input = user_input.trim();
        if user_input.is_empty() {
            return Ok(String::new());
        }

        // Formatage du tour (system_prompt uniquement au 1er tour si présent)
        let formatted = if session.is_first_turn {
            session.is_first_turn = false;
            match system_prompt {
                Some(sys) if !sys.trim().is_empty() => format!(
                    "<start_of_turn>user\n{}\n\n{}<end_of_turn>\n<start_of_turn>model\n",
                    sys.trim(),
                    user_input
                ),
                _ => format!(
                    "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
                    user_input
                ),
            }
        } else {
            format!(
                "<end_of_turn>\n<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
                user_input
            )
        };

        // BOS uniquement au tout premier tour (quand all_tokens est vide)
        let add_bos = session.all_tokens.is_empty();
        let turn_tokens = self.tokenizer.encode(&formatted, add_bos);

        if turn_tokens.is_empty() {
            return Ok(String::new());
        }

        // Garde-fou capacité cache avant le prefill du tour
        if session.cache.seq_len + turn_tokens.len() >= session.max_context_len {
            return Err("Limite de contexte atteinte avant le prefill du tour".to_string());
        }

        session.all_tokens.extend_from_slice(&turn_tokens);
        let mut logits = self.forward(&turn_tokens, &mut session.cache)?;

        let mut stream = StreamDecoder::new(&self.tokenizer, true);
        let mut full_response = String::new();
        let mut hit_eos = false;

        for _ in 0..max_new_tokens {
            if session.cache.seq_len >= session.max_context_len {
                break;
            }

            let next_token = sample_token(
                &logits,
                &session.all_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
            );

            // 106 = <end_of_turn> chez Gemma (à vérifier selon tokenizer si besoin)
            if next_token == self.tokenizer.eos_token_id || next_token == 106 {
                hit_eos = true;
                if session.cache.seq_len < session.max_context_len {
                    let _ = self.forward(&[next_token], &mut session.cache);
                    session.all_tokens.push(next_token);
                }
                break;
            }

            session.all_tokens.push(next_token);
            let chunk = stream.push(next_token, false);
            if !chunk.is_empty() {
                full_response.push_str(&chunk);
                if !on_token(&chunk) {
                    return Ok(full_response);
                }
            }

            logits = self.forward(&[next_token], &mut session.cache)?;
        }

        let end_chunk = stream.flush(false);
        if !end_chunk.is_empty() {
            full_response.push_str(&end_chunk);
            let _ = on_token(&end_chunk);
        }

        // Si on a atteint max_new_tokens sans EOS, on enregistre un <end_of_turn> logique
        // dans all_tokens pour garder la cohérence de la pénalité de répétition
        if !hit_eos {
            session.all_tokens.push(106);
        }

        Ok(full_response)
    }

    /// Surcouche CLI conservant ton comportement interactif.
    pub fn chat(
        &mut self,
        system_prompt: Option<&str>,
        max_context_len: usize,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
    ) -> Result<(), String> {
        let mut session = self.new_chat_session(max_context_len);
        println!("Mode chat démarré ('exit' pour quitter, 'reset' pour vider le cache).");

        loop {
            print!("\nVous : ");
            let _ = io::stdout().flush();
            let mut user_input = String::new();
            if io::stdin().read_line(&mut user_input).is_err() {
                break;
            }
            let input = user_input.trim();
            if input.is_empty() {
                continue;
            }
            if input.eq_ignore_ascii_case("exit") || input.eq_ignore_ascii_case("quit") {
                break;
            }
            if input.eq_ignore_ascii_case("reset") {
                session.cache.reset();
                session.all_tokens.clear();
                session.is_first_turn = true;
                println!("[Cache réinitialisé]");
                continue;
            }

            print!("Gemma : ");
            let _ = io::stdout().flush();

            match self.chat_turn(
                &mut session,
                input,
                system_prompt,
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                |chunk| {
                    print!("{}", chunk);
                    let _ = io::stdout().flush();
                    true
                },
            ) {
                Ok(_) => println!(),
                Err(e) => println!("\n[Erreur : {}]", e),
            }
        }

        Ok(())
    }
}