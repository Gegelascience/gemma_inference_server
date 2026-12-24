use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration};

use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use gemma_inference_server::{Gemma3RustFast};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use gemma_inference_server::openai_api_compatible::openai_dto::{
    OpenAiModelsResponse, OpenAiModelCard,
    OpenAiChatRequest,OpenAiCmd
};

use gemma_inference_server::openai_api_compatible::utils::{
    now_unix_secs
};

use gemma_inference_server::inference::utils::{
    default_max_tokens, default_temp, default_top_k, default_top_p, default_rep_penalty, 

};

use gemma_inference_server::openai_api_compatible::openai_api_parser::{
    handle_openai_job
};

// ============================================================================
// Commandes & canaux vers le worker unique
// ============================================================================


enum LegacyCmd {
    GenerateComplete {
        prompt: String,
        system_prompt: Option<String>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        resp_tx: oneshot::Sender<Result<String, String>>,
    }
}



#[derive(Clone)]
struct AppState {
    tx_legacy: mpsc::Sender<LegacyCmd>,
    tx_openai: mpsc::Sender<OpenAiCmd>,
    model_id: String,
}

// ============================================================================
// DTOs /generate (existant)
// ============================================================================

#[derive(Deserialize)]
struct GenerateRequest {
    prompt: String,
    system_prompt: Option<String>,
    #[serde(default = "default_max_tokens")]
    max_new_tokens: usize,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_rep_penalty")]
    repetition_penalty: f32,
}

#[derive(Serialize)]
struct GenerateResponse {
    model: String,
    response: String,
}





// ============================================================================
// Worker unique : 1 chargement modèle, 2 APIs
// ============================================================================

fn handle_legacy_job(model:&mut Gemma3RustFast, job: LegacyCmd) {
    match job {
        LegacyCmd::GenerateComplete {
            prompt,
            system_prompt,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            resp_tx,
        } => {
            let res = model.generate(
                &prompt,
                system_prompt.as_deref(),
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
            );
            let _ = resp_tx.send(res);
        }
    }
}




fn spawn_inference_worker(
    model_path: String,
    mut rx_legacy: mpsc::Receiver<LegacyCmd>,
    mut rx_openai: mpsc::Receiver<OpenAiCmd>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut model = Gemma3RustFast::new(&model_path)?;
    println!("Modèle chargé une seule fois (partagé /generate & /v1/chat/completions).");

    let handle = tokio::runtime::Handle::current();

    std::thread::spawn(move || {

        handle.block_on(async move {
            loop {
                let mut worked = false;
                
                // 1. Vérifie d'abord la file OpenAI
                if let Ok(job) = rx_openai.try_recv() {
                    handle_openai_job(&mut model, job);
                    worked = true;
                }

                // 2. Vérifie ensuite la file Legacy (/generate)
                if let Ok(job) = rx_legacy.try_recv() {
                    handle_legacy_job(&mut model, job);
                    worked = true;
                }

                // 3. Arrêt propre si le serveur Axum s'éteint (les deux Sender sont droppés)
                if rx_openai.is_closed() && rx_legacy.is_closed() {
                    break;
                }

                // 4. Évite de brûler 100 % d'un cœur CPU quand aucune requête n'arrive
                if !worked {
                    std::thread::sleep(Duration::from_millis(2));
                }
                
            }
        });

        
    });

    Ok(())
}



// ============================================================================
// Handlers Axum
// ============================================================================

async fn list_models(State(state): State<Arc<AppState>>) -> Json<OpenAiModelsResponse> {
    Json(OpenAiModelsResponse {
        object: "list",
        data: vec![OpenAiModelCard {
            id: state.model_id.clone(),
            object: "model",
            owned_by: "local",
        }],
    })
}

async fn generate_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateRequest>,
) -> Result<Response, StatusCode> {
    
    let (resp_tx, resp_rx) = oneshot::channel();
    state
        .tx_legacy
        .try_send(LegacyCmd::GenerateComplete {
            prompt: req.prompt,
            system_prompt: req.system_prompt,
            max_new_tokens: req.max_new_tokens,
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            repetition_penalty: req.repetition_penalty,
            resp_tx,
        })
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;

    let text = resp_rx
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    Ok(Json(GenerateResponse {
        model: state.model_id.clone(),
        response: text,
    })
    .into_response())
}

async fn openai_chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<OpenAiChatRequest>,
) -> Result<Response, StatusCode> {
    let id = format!("chatcmpl-{}", now_unix_secs());
    let created = now_unix_secs();
    let model_name = req.model.unwrap_or_else(|| state.model_id.clone());

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<String>(64);
        state
            .tx_openai
            .try_send(OpenAiCmd::OpenAiStream {
                id,
                created,
                model: model_name,
                messages: req.messages,
                tools: req.tools,
                tool_choice: req.tool_choice,
                max_tokens: req.max_tokens,
                temperature: req.temperature,
                top_k: req.top_k,
                top_p: req.top_p,
                repetition_penalty: req.repetition_penalty,
                sse_tx,
            })
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;

        let stream = ReceiverStream::new(sse_rx)
            .map(|line| Ok::<Event, Infallible>(Event::default().data(line)));

        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response());
    }

    let (resp_tx, resp_rx) = oneshot::channel();
    state
        .tx_openai
        .try_send(OpenAiCmd::OpenAiComplete {
            id,
            created,
            model: model_name,
            messages: req.messages,
            tools: req.tools,
            tool_choice: req.tool_choice,
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            repetition_penalty: req.repetition_penalty,
            resp_tx,
        })
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;

    let result = resp_rx.await.map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    match result {
        Ok(resp) => Ok(Json(resp).into_response()),
        Err(_) => Err(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ = dotenvy::dotenv();
    let model_path = std::env::var("MODEL_PATH")
        .unwrap_or_else(|_| "../../modelsIA/gemma3_1b".to_string());
    let model_id = std::env::var("MODEL_ID").unwrap_or_else(|_| "gemma3-1b".to_string());

    let (tx_legacy, rx_legacy) = mpsc::channel::<LegacyCmd>(32);
    let (tx_openai, rx_openai) = mpsc::channel::<OpenAiCmd>(32);
    spawn_inference_worker(model_path, rx_legacy,rx_openai)?;

    let state = Arc::new(AppState { tx_legacy, model_id, tx_openai});
    let app = Router::new()
        .route("/generate", post(generate_handler))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:4000").await?;
    println!("Serveur Axum prêt sur http://0.0.0.0:4000");
    axum::serve(listener, app).await?;
    Ok(())
}