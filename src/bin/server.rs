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
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use gemma_inference_server::openai_api_compatible::openai_dto::{
    ChatMessage, OpenAiChatChunk, OpenAiChunkChoice, OpenAiChunkDelta, OpenAiChatResponse,
    OpenAiChoice, OpenAiMessage, OpenAiModelsResponse, OpenAiModelCard, OpenAiUsage,
    ToolDef,OpenAiChatRequest
};

use gemma_inference_server::openai_api_compatible::utils::{
    default_max_tokens, default_temp, default_top_k, default_top_p, default_rep_penalty, now_unix_secs,
};

use gemma_inference_server::openai_api_compatible::openai_api_parser::{
    format_messages_gemma, parse_tool_calls, emit_openai_final_chunk
};

// ============================================================================
// Commandes & canaux vers le worker unique
// ============================================================================

enum LegacyStreamMsg {
    Status(&'static str),
    Token(String),
    Error(String),
    Done,
}

enum LegacyCmd {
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
    }
}

enum OpenAiCmd {
    OpenAiStream {
        id: String,
        created: u64,
        model: String,
        messages: Vec<ChatMessage>,
        tools:Vec<ToolDef>,
        tool_choice:Option<Value>,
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
        tools:Vec<ToolDef>,
        tool_choice:Option<Value>,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        resp_tx: oneshot::Sender<Result<OpenAiChatResponse, String>>,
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
// Worker unique : 1 chargement modèle, 2 APIs
// ============================================================================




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
                tokio::select! {
                    Some(job) = rx_legacy.recv() => {
                        match job {
                            LegacyCmd::GenerateStream {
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
                    Some(job) = rx_openai.recv() => {
                        match job {
                            OpenAiCmd::OpenAiStream {
                                id,
                                created,
                                model: model_name,
                                messages,
                                tools,
                                tool_choice,
                                max_tokens,
                                temperature,
                                top_k,
                                top_p,
                                repetition_penalty,
                                sse_tx,
                            } => {
                                let tools_disabled = matches!(
                                    tool_choice.as_ref().and_then(|v| v.as_str()),
                                    Some("none")
                                );
                                let effective_tools: &[ToolDef] = if tools_disabled { &[] } else { &tools };

                                let (system_prompt, formatted) =
                                    format_messages_gemma(&messages, effective_tools);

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
                                            tool_calls: None,
                                        },
                                        finish_reason: None,
                                    }],
                                };
                                if let Ok(json) = serde_json::to_string(&first) {
                                    if sse_tx.blocking_send(json).is_err() {
                                        continue;
                                    }
                                }

                                let mut session = model.new_chat_session(4096);

                                if !effective_tools.is_empty() {
                                    // Avec tools : on bufferise pour vérifier si le 1B a émis un tool_call JSON
                                    let mut full_text = String::new();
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
                                            full_text.push_str(chunk);
                                            true
                                        },
                                    );

                                    match res {
                                        Ok(_) => {
                                            if let Some(calls) = parse_tool_calls(&full_text, effective_tools) {
                                                let tool_chunk = OpenAiChatChunk {
                                                    id: id.clone(),
                                                    object: "chat.completion.chunk",
                                                    created,
                                                    model: model_name.clone(),
                                                    choices: vec![OpenAiChunkChoice {
                                                        index: 0,
                                                        delta: OpenAiChunkDelta {
                                                            role: None,
                                                            content: None,
                                                            tool_calls: Some(calls),
                                                        },
                                                        finish_reason: None,
                                                    }],
                                                };
                                                if let Ok(json) = serde_json::to_string(&tool_chunk) {
                                                    let _ = sse_tx.blocking_send(json);
                                                }
                                                emit_openai_final_chunk(&sse_tx, id, created, model_name, "tool_calls");
                                                return;
                                            }

                                            // Pas de tool_call valide : on émet le texte en un chunk (ou par morceaux)
                                            if !full_text.is_empty() {
                                                let text_chunk = OpenAiChatChunk {
                                                    id: id.clone(),
                                                    object: "chat.completion.chunk",
                                                    created,
                                                    model: model_name.clone(),
                                                    choices: vec![OpenAiChunkChoice {
                                                        index: 0,
                                                        delta: OpenAiChunkDelta {
                                                            role: None,
                                                            content: Some(full_text),
                                                            tool_calls: None,
                                                        },
                                                        finish_reason: None,
                                                    }],
                                                };
                                                if let Ok(json) = serde_json::to_string(&text_chunk) {
                                                    let _ = sse_tx.blocking_send(json);
                                                }
                                            }
                                            emit_openai_final_chunk(&sse_tx, id, created, model_name, "stop");
                                        }
                                        Err(_) => {
                                            emit_openai_final_chunk(&sse_tx, id, created, model_name, "length");
                                        }
                                    }
                                    continue;
                                }

                                // Sans tools : streaming direct token par token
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
                                                    tool_calls: None,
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

                                let finish_reason = if res.is_ok() { "stop" } else { "length" };
                                emit_openai_final_chunk(&sse_tx, id, created, model_name, finish_reason);
                            }

                            OpenAiCmd::OpenAiComplete {
                                id,
                                created,
                                model: model_name,
                                messages,
                                tools,
                                tool_choice,
                                max_tokens,
                                temperature,
                                top_k,
                                top_p,
                                repetition_penalty,
                                resp_tx,
                            } => {
                                let tools_disabled = matches!(
                                    tool_choice.as_ref().and_then(|v| v.as_str()),
                                    Some("none")
                                );
                                let effective_tools: &[ToolDef] = if tools_disabled { &[] } else { &tools };

                                let (system_prompt, formatted) =
                                    format_messages_gemma(&messages, effective_tools);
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
                                    Ok(raw_content) => {
                                        let prompt_tokens = session.all_tokens.len();
                                        let detected_calls = if effective_tools.is_empty() {
                                            None
                                        } else {
                                            parse_tool_calls(&raw_content, effective_tools)
                                        };

                                        let (content, tool_calls, finish_reason) =
                                            if let Some(calls) = detected_calls {
                                                (None, Some(calls), "tool_calls")
                                            } else {
                                                (Some(raw_content), None, "stop")
                                            };

                                        Ok(OpenAiChatResponse {
                                            id,
                                            object: "chat.completion",
                                            created,
                                            model: model_name,
                                            choices: vec![OpenAiChoice {
                                                index: 0,
                                                message: OpenAiMessage {
                                                    role: "assistant",
                                                    content,
                                                    tool_calls,
                                                },
                                                finish_reason,
                                            }],
                                            usage: OpenAiUsage {
                                                prompt_tokens,
                                                completion_tokens: 0,
                                                total_tokens: prompt_tokens,
                                            },
                                        })
                                    }
                                    Err(e) => Err(e),
                                };

                                let _ = resp_tx.send(out);
                            }
                            
                        }
                    }
                    else => break, // Les deux canaux sont fermés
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
    if req.stream {
        let (tx, rx) = mpsc::channel(64);
        let _ = tx.try_send(LegacyStreamMsg::Status("queued"));

        state
            .tx_legacy
            .try_send(LegacyCmd::GenerateStream {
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