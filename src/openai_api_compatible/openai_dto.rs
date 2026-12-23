use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::openai_api_compatible::utils::{default_max_tokens, default_temp, default_top_k, default_top_p, default_rep_penalty};

use tokio::sync::{mpsc, oneshot};
// ============================================================================
// DTOs OpenAI /v1/chat/completions
// ============================================================================



#[derive(Serialize, Deserialize, Clone)]
pub struct FunctionDef {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameters: Option<Value>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ToolDef {
    #[serde(rename = "type")]
    kind: String, // "function"
    pub function: FunctionDef,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String, // JSON sérialisé en string (format OpenAI)
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: String, // "function"
    pub function: ToolCallFunction,
}


#[derive(Deserialize, Clone)]
pub struct ChatMessage {
    pub role: String, // "system" | "user" | "assistant" | "tool"
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
}


#[derive(Deserialize)]
pub struct OpenAiChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<ToolDef>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
}

#[derive(Serialize)]
pub struct OpenAiChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Serialize)]
pub struct OpenAiChunkChoice {
    pub index: usize,
    pub delta: OpenAiChunkDelta,
    pub finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub struct OpenAiChatChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiChunkChoice>,
}

#[derive(Serialize)]
pub struct OpenAiMessage {
    pub role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Serialize)]
pub struct OpenAiChoice {
    pub index: usize,
    pub message: OpenAiMessage,
    pub finish_reason: &'static str,
}

#[derive(Serialize)]
pub struct OpenAiUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Serialize)]
pub struct OpenAiChatResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiChoice>,
    pub usage: OpenAiUsage,
}

#[derive(Serialize)]
pub struct OpenAiModelCard {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
}

#[derive(Serialize)]
pub struct OpenAiModelsResponse {
    pub object: &'static str,
    pub data: Vec<OpenAiModelCard>,
}


pub enum OpenAiCmd {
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
