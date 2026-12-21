use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
use gemma_inference_server::{ChatSession, Gemma3RustFast};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

// ============================================================================
// Commandes & canaux vers le worker unique
// ============================================================================

enum LegacyStreamMsg {
    Status(&'static str),
    Token(String),
    Error(String),
    Done,
}

enum WorkerCmd {
     GenerateStream {
        prompt: String,
        system_prompt: Option<String>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        tx: mpsc::Sender<LegacyStreamMsg>,
    },
    GenerateComplete {
        prompt: String,
        system_prompt: Option<String>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        resp_tx: oneshot::Sender<Result<String, String>>,
    },
    OpenAiStream {
        id: String,
        created: u64,
        model: String,
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        sse_tx: mpsc::Sender<String>,
    },
    OpenAiComplete {
        id: String,
        created: u64,
        model: String,
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        resp_tx: oneshot::Sender<Result<OpenAiChatResponse, String>>,
    },
}

#[derive(Clone)]
struct AppState {
    tx: mpsc::Sender<WorkerCmd>,
    model_id: String,
}

// ============================================================================
// DTOs /generate (existant)
// ============================================================================

#[derive(Deserialize)]
struct GenerateRequest {
    prompt: String,
    system_prompt: Option<String>,
    #[serde(default)]
    stream: bool,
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
// DTOs OpenAI /v1/chat/completions
// ============================================================================

#[derive(Deserialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct OpenAiChatRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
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
struct OpenAiChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

#[derive(Serialize)]
struct OpenAiChunkChoice {
    index: usize,
    delta: OpenAiChunkDelta,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct OpenAiChatChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<OpenAiChunkChoice>,
}

#[derive(Serialize)]
struct OpenAiMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct OpenAiChoice {
    index: usize,
    message: OpenAiMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct OpenAiUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct OpenAiChatResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<OpenAiChoice>,
    usage: OpenAiUsage,
}

#[derive(Serialize)]
struct OpenAiModelCard {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct OpenAiModelsResponse {
    object: &'static str,
    data: Vec<OpenAiModelCard>,
}

fn default_max_tokens() -> usize { 256 }
fn default_temp() -> f32 { 0.7 }
fn default_top_k() -> usize { 50 }
fn default_top_p() -> f32 { 0.9 }
fn default_rep_penalty() -> f32 { 1.1 }

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// ============================================================================
// Formatage Gemma pour /v1/chat/completions
// ============================================================================

fn format_messages_gemma(messages: &[ChatMessage]) -> (Option<String>, String) {
    let mut system_parts: Vec<String> = Vec::new();
    let mut turns: Vec<&ChatMessage> = Vec::new();

    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {
                if !m.content.trim().is_empty() {
                    system_parts.push(m.content.trim().to_string());
                }
            }
            _ => turns.push(m),
        }
    }

    let system_prompt = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    let mut prompt = String::new();
    let mut system_injected = false;

    for m in turns {
        match m.role.as_str() {
            "user" => {
                if !system_injected {
                    system_injected = true;
                    if let Some(sys) = &system_prompt {
                        prompt.push_str(&format!(
                            "<start_of_turn>user\n{}\n\n{}<end_of_turn>\n",
                            sys,
                            m.content.trim()
                        ));
                        continue;
                    }
                }
                prompt.push_str(&format!(
                    "<start_of_turn>user\n{}<end_of_turn>\n",
                    m.content.trim()
                ));
            }
            "assistant" => {
                prompt.push_str(&format!(
                    "<start_of_turn>model\n{}<end_of_turn>\n",
                    m.content.trim()
                ));
            }
            _ => {}
        }
    }

    prompt.push_str("<start_of_turn>model\n");
    (system_prompt, prompt)
}

// ============================================================================
// Worker unique : 1 chargement modèle, 2 APIs
// ============================================================================

fn spawn_inference_worker(
    model_path: String,
    mut rx: mpsc::Receiver<WorkerCmd>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut model = Gemma3RustFast::new(&model_path)?;
    println!("Modèle chargé une seule fois (partagé /generate & /v1/chat/completions).");

    std::thread::spawn(move || {
        // Optionnel : cache de sessions par clé de préfixe si tu veux éviter un re-prefill complet
        let mut _prefix_sessions: HashMap<u64, ChatSession> = HashMap::new();

        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                WorkerCmd::GenerateStream {
                    prompt,
                    system_prompt,
                    max_new_tokens,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                    tx,
                } => {
                    let _ = tx.blocking_send(LegacyStreamMsg::Status("generating"));
                    match model.generate(
                        &prompt,
                        system_prompt.as_deref(),
                        max_new_tokens,
                        temperature,
                        top_k,
                        top_p,
                        repetition_penalty,
                    ) {
                        Ok(text) => {
                            let _ = tx.blocking_send(LegacyStreamMsg::Token(text));
                            let _ = tx.blocking_send(LegacyStreamMsg::Done);
                        }
                        Err(e) => {
                            let _ = tx.blocking_send(LegacyStreamMsg::Error(e));
                        }
                    }
                }

                WorkerCmd::GenerateComplete {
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

                WorkerCmd::OpenAiStream {
                    id,
                    created,
                    model: model_name,
                    messages,
                    max_tokens,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                    sse_tx,
                } => {
                    let (system_prompt, formatted) = format_messages_gemma(&messages);

                    // Premier chunk : annonce du rôle assistant
                    let first = OpenAiChatChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiChunkDelta {
                                role: Some("assistant"),
                                content: None,
                            },
                            finish_reason: None,
                        }],
                    };
                    if let Ok(json) = serde_json::to_string(&first) {
                        if sse_tx.blocking_send(json).is_err() {
                            continue;
                        }
                    }

                    // À adapter selon ton API interne (ici on utilise une session éphémère sur le prompt formaté)
                    let mut session = model.new_chat_session(4096);
                    let res = model.chat_turn(
                        &mut session,
                        &formatted,
                        system_prompt.as_deref(),
                        max_tokens,
                        temperature,
                        top_k,
                        top_p,
                        repetition_penalty,
                        |chunk| {
                            let payload = OpenAiChatChunk {
                                id: id.clone(),
                                object: "chat.completion.chunk",
                                created,
                                model: model_name.clone(),
                                choices: vec![OpenAiChunkChoice {
                                    index: 0,
                                    delta: OpenAiChunkDelta {
                                        role: None,
                                        content: Some(chunk.to_string()),
                                    },
                                    finish_reason: None,
                                }],
                            };
                            match serde_json::to_string(&payload) {
                                Ok(json) => sse_tx.blocking_send(json).is_ok(),
                                Err(_) => false,
                            }
                        },
                    );

                    let finish_reason = match res {
                        Ok(_) => "stop",
                        Err(_) => "length",
                    };

                    let final_chunk = OpenAiChatChunk {
                        id,
                        object: "chat.completion.chunk",
                        created,
                        model: model_name,
                        choices: vec![OpenAiChunkChoice {
                            index: 0,
                            delta: OpenAiChunkDelta {
                                role: None,
                                content: None,
                            },
                            finish_reason: Some(finish_reason),
                        }],
                    };
                    if let Ok(json) = serde_json::to_string(&final_chunk) {
                        let _ = sse_tx.blocking_send(json);
                    }
                    let _ = sse_tx.blocking_send("[DONE]".to_string());
                }

                WorkerCmd::OpenAiComplete {
                    id,
                    created,
                    model: model_name,
                    messages,
                    max_tokens,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                    resp_tx,
                } => {
                    let (system_prompt, formatted) = format_messages_gemma(&messages);
                    let mut session = model.new_chat_session(4096);

                    let res = model.chat_turn(
                        &mut session,
                        &formatted,
                        system_prompt.as_deref(),
                        max_tokens,
                        temperature,
                        top_k,
                        top_p,
                        repetition_penalty,
                        |_| true,
                    );

                    let out = match res {
                        Ok(content) => Ok(OpenAiChatResponse {
                            id,
                            object: "chat.completion",
                            created,
                            model: model_name,
                            choices: vec![OpenAiChoice {
                                index: 0,
                                message: OpenAiMessage {
                                    role: "assistant",
                                    content,
                                },
                                finish_reason: "stop",
                            }],
                            usage: OpenAiUsage {
                                prompt_tokens: session.all_tokens.len(),
                                completion_tokens: 0, // à renseigner si chat_turn retourne le compte
                                total_tokens: session.all_tokens.len(),
                            },
                        }),
                        Err(e) => Err(e),
                    };

                    let _ = resp_tx.send(out);
                }
            }
        }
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
    if req.stream {
        let (tx, rx) = mpsc::channel(64);
        let _ = tx.try_send(LegacyStreamMsg::Status("queued"));

        state
            .tx
            .try_send(WorkerCmd::GenerateStream {
                prompt: req.prompt,
                system_prompt: req.system_prompt,
                max_new_tokens: req.max_new_tokens,
                temperature: req.temperature,
                top_k: req.top_k,
                top_p: req.top_p,
                repetition_penalty: req.repetition_penalty,
                tx,
            })
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;

        let stream = ReceiverStream::new(rx).map(|msg| match msg {
            LegacyStreamMsg::Status(s) => Ok::<Event, Infallible>(Event::default().event("status").data(s)),
            LegacyStreamMsg::Token(t) => Ok(Event::default().event("token").data(t)),
            LegacyStreamMsg::Error(e) => Ok(Event::default().event("error").data(e)),
            LegacyStreamMsg::Done => Ok(Event::default().event("done").data("[DONE]")),
        });

        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response());
    }

    let (resp_tx, resp_rx) = oneshot::channel();
    state
        .tx
        .try_send(WorkerCmd::GenerateComplete {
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
            .tx
            .try_send(WorkerCmd::OpenAiStream {
                id,
                created,
                model: model_name,
                messages: req.messages,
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
        .tx
        .try_send(WorkerCmd::OpenAiComplete {
            id,
            created,
            model: model_name,
            messages: req.messages,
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
    let model_path = std::env::var("MODEL_PATH")
        .unwrap_or_else(|_| "../../modelsIA/gemma3_1b".to_string());
    let model_id = std::env::var("MODEL_ID").unwrap_or_else(|_| "gemma3-1b".to_string());

    let (tx, rx) = mpsc::channel::<WorkerCmd>(32);
    spawn_inference_worker(model_path, rx)?;

    let state = Arc::new(AppState { tx, model_id });
    let app = Router::new()
        .route("/generate", post(generate_handler))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await?;
    println!("Serveur Axum prêt sur http://0.0.0.0:3000");
    axum::serve(listener, app).await?;
    Ok(())
}