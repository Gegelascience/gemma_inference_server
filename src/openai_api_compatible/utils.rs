use std::time::{SystemTime, UNIX_EPOCH};

pub fn default_max_tokens() -> usize { 256 }
pub fn default_temp() -> f32 { 0.7 }
pub fn default_top_k() -> usize { 50 }
pub fn default_top_p() -> f32 { 0.9 }
pub fn default_rep_penalty() -> f32 { 1.1 }

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}