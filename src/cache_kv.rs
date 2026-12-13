use ndarray::{s, Array4, ArrayView3};

/// Gère le stockage et la mise à jour des clés (K) et valeurs (V)
/// pour toutes les couches du Transformer.
pub struct KVCache {
    pub max_seq_len: usize,
    pub seq_len: usize, // Nombre de tokens actuellement stockés dans le cache
    k_cache: Array4<f32>,
    v_cache: Array4<f32>,
}

impl KVCache {
    pub fn new(n_layers: usize, max_seq_len: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        // Pré-allocation de la mémoire : (n_layers, max_seq_len, n_kv_heads, head_dim)
        let shape = (n_layers, max_seq_len, n_kv_heads, head_dim);
        Self {
            max_seq_len,
            seq_len: 0,
            k_cache: Array4::<f32>::zeros(shape),
            v_cache: Array4::<f32>::zeros(shape),
        }
    }

    /// Enregistre les nouveaux vecteurs k et v (shape: [num_new_tokens, n_kv_heads, head_dim])
    /// et renvoie l'intégralité de l'historique (de 0 à seq_len + num_new_tokens) sous forme de vues sans copie.
    pub fn update(
        &mut self,
        layer_idx: usize,
        k: ArrayView3<f32>,
        v: ArrayView3<f32>,
    ) -> Result<(ArrayView3<'_, f32>, ArrayView3<'_, f32>), String> {
        let num_new = k.shape()[0];
        let end_pos = self.seq_len + num_new;

        if end_pos > self.max_seq_len {
            return Err(format!(
                "Capacité maximale du KV Cache atteinte ({} tokens).",
                self.max_seq_len
            ));
        }

        // Écriture directe dans la tranche pré-allouée (sans réallocation)
        self.k_cache
            .slice_mut(s![layer_idx, self.seq_len..end_pos, .., ..])
            .assign(&k);
        self.v_cache
            .slice_mut(s![layer_idx, self.seq_len..end_pos, .., ..])
            .assign(&v);

        // Renvoie des vues (slices) sur tous les tokens valides jusqu'à end_pos
        let k_view = self.k_cache.slice(s![layer_idx, ..end_pos, .., ..]);
        let v_view = self.v_cache.slice(s![layer_idx, ..end_pos, .., ..]);

        Ok((k_view, v_view))
    }

    /// Avance le curseur de position une fois que toutes les couches ont été calculées.
    pub fn advance(&mut self, num_tokens: usize) -> Result<(), String> {
        if self.seq_len + num_tokens > self.max_seq_len {
            return Err(format!(
                "Dépassement de la capacité du KV Cache ({} tokens).",
                self.max_seq_len
            ));
        }
        self.seq_len += num_tokens;
        Ok(())
    }

    /// Réinitialise le cache pour une nouvelle conversation sans réallouer la RAM.
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}