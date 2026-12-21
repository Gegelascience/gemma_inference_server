mod cache_kv;
mod gemma_model;
mod tokener;
mod utils;

use std::sync::Arc;

use axum::{
    extract::State,
    http::StatusCode,
    routing::post,
    Json, Router,
};

use gemma_model::Gemma3RustFast;

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};


struct InferRequest {
    prompt: String,
    system_prompt: Option<String>,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    respond_to: oneshot::Sender<Result<String, String>>,
}

#[derive(Clone)]
struct AppState {
    tx: mpsc::Sender<InferRequest>,
}

#[derive(Deserialize)]
struct GenerateRequest {
    prompt: String,
    system_prompt: Option<String>,
    #[serde(default = "default_max_new_tokens")]
    max_new_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_repetition_penalty")]
    repetition_penalty: f32,
}

fn default_max_new_tokens() -> usize { 60 }
fn default_temperature() -> f32 { 0.7 }
fn default_top_k() -> usize { 50 }
fn default_top_p() -> f32 { 0.9 }
fn default_repetition_penalty() -> f32 { 1.1 }

#[derive(Serialize)]
struct GenerateResponse {
    result: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

fn spawn_inference_worker(
    model_path: String,
    mut rx: mpsc::Receiver<InferRequest>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Chargement synchrone avant de démarrer le serveur HTTP
    let mut model = Gemma3RustFast::new(&model_path)?;
    println!("Modèle Gemma 3 chargé avec succès !");

    std::thread::spawn(move || {
        while let Some(req) = rx.blocking_recv() {
            let out = model
                .generate(
                    &req.prompt,
                    req.system_prompt.as_deref(),
                    req.max_new_tokens,
                    req.temperature,
                    req.top_k,
                    req.top_p,
                    req.repetition_penalty,
                )
                .map_err(|e| e.to_string());

            let _ = req.respond_to.send(out);
        }
    });

    Ok(())
}

async fn generate_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, (StatusCode, Json<ErrorResponse>)> {
    let (resp_tx, resp_rx) = oneshot::channel();

    let job = InferRequest {
        prompt: payload.prompt,
        system_prompt: payload.system_prompt,
        max_new_tokens: payload.max_new_tokens,
        temperature: payload.temperature,
        top_k: payload.top_k,
        top_p: payload.top_p,
        repetition_penalty: payload.repetition_penalty,
        respond_to: resp_tx,
    };

    state.tx.try_send(job).map_err(|_| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: "File d'inférence saturée, réessayez plus tard".into(),
            }),
        )
    })?;

    let result = resp_rx
        .await
        .map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: "Le worker d'inférence s'est arrêté".into(),
                }),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse { error: e }),
            )
        })?;

    Ok(Json(GenerateResponse { result }))
}

/*fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --- Exécution ---
    // Remplacez par le chemin local de votre modèle (ex: "../../../modelsIA/gemma3_1b")
    let model_path = "../../modelsIA/gemma3_1b";

    let mut model = Gemma3RustFast::new(model_path)?;
    println!("Modèle Gemma 3 chargé avec succès !");

    let result = model.generate(
        "Quelle est la capitale de la France ?",
        Some("Sois bref et précis."), // system_prompt
        60,   // max_new_tokens
        0.7,  // temperature
        50,   // top_k
        0.9,  // top_p
        1.1,  // repetition_penalty
    )?;

    println!("Résultat de la génération : {}", result);

    Ok(())
}*/

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = std::env::var("MODEL_PATH")
        .unwrap_or_else(|_| "../../modelsIA/gemma3_1b".to_string());

    // Capacité bornée pour éviter l'OOM sous pic de charge
    let (tx, rx) = mpsc::channel::<InferRequest>(32);
    spawn_inference_worker(model_path, rx)?;

    let state = Arc::new(AppState { tx });

    let app = Router::new()
        .route("/generate", post(generate_handler))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await?;
    println!("Serveur Axum en écoute sur http://0.0.0.0:3000");
    axum::serve(listener, app).await?;

    Ok(())
}