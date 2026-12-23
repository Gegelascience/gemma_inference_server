


// ============================================================================
// Formatage Gemma pour /v1/chat/completions
// ============================================================================

use serde::Deserialize;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::openai_api_compatible::openai_dto::{ChatMessage, OpenAiChatChunk, OpenAiChunkChoice, OpenAiChunkDelta, ToolCall, ToolDef};
use crate::openai_api_compatible::utils::send_sync;
    
#[derive(Deserialize)]
struct RawToolCallsEnvelope {
    tool_calls: Vec<ToolCall>,
}

fn extract_json_object(raw: &str) -> &str {
    let trimmed = raw.trim();
    let without_fence = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_start())
        .unwrap_or(trimmed);
    let without_end = without_fence
        .strip_suffix("```")
        .map(|s| s.trim_end())
        .unwrap_or(without_fence);

    if let (Some(start), Some(end)) = (without_end.find('{'), without_end.rfind('}')) {
        if start <= end {
            return &without_end[start..=end];
        }
    }
    without_end
}

pub fn parse_tool_calls(raw: &str, allowed_tools: &[ToolDef]) -> Option<Vec<ToolCall>> {
    let candidate = extract_json_object(raw);
    let env: RawToolCallsEnvelope = serde_json::from_str(candidate).ok()?;

    let valid: Vec<ToolCall> = env
        .tool_calls
        .into_iter()
        .filter(|tc| allowed_tools.iter().any(|t| t.function.name == tc.function.name))
        .filter(|tc| serde_json::from_str::<Value>(&tc.function.arguments).is_ok())
        .collect();

    if valid.is_empty() {
        None
    } else {
        Some(valid)
    }
}

pub fn format_messages_gemma(
    messages: &[ChatMessage],
    tools: &[ToolDef],
) -> (Option<String>, String) {
    let mut system_parts: Vec<String> = Vec::new();
    let mut history_blocks: Vec<String> = Vec::new();

    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {
                if let Some(c) = &m.content {
                    if !c.trim().is_empty() {
                        system_parts.push(c.trim().to_string());
                    }
                }
            }
            "user" => {
                let c = m.content.as_deref().unwrap_or("").trim();
                if !c.is_empty() {
                    history_blocks.push(format!("<start_of_turn>user\n{c}<end_of_turn>"));
                }
            }
            "assistant" => {
                if let Some(calls) = &m.tool_calls {
                    let raw = serde_json::to_string(calls).unwrap_or_default();
                    history_blocks.push(format!("<start_of_turn>model\n{raw}<end_of_turn>"));
                } else if let Some(c) = &m.content {
                    let c = c.trim();
                    if !c.is_empty() {
                        history_blocks.push(format!("<start_of_turn>model\n{c}<end_of_turn>"));
                    }
                }
            }
            "tool" => {
                let id = m.tool_call_id.as_deref().unwrap_or("call_1");
                let c = m.content.as_deref().unwrap_or("").trim();
                history_blocks.push(format!(
                    "<start_of_turn>user\n[TOOL_RESULT id={id}]\n{c}<end_of_turn>"
                ));
            }
            _ => {}
        }
    }

    if !tools.is_empty() {
        let tools_json = serde_json::to_string(tools).unwrap_or_else(|_| "[]".to_string());
        system_parts.push(format!(
            "Outils disponibles (JSON) : {tools_json}\n\
             Si tu dois appeler un outil, réponds UNIQUEMENT par ce JSON :\n\
             {{\"tool_calls\":[{{\"id\":\"call_1\",\"type\":\"function\",\"function\":{{\"name\":\"<nom>\",\"arguments\":\"<json_string>\"}}}}]}}\n\
             Sinon réponds normalement."
        ));
    }

    let system_prompt = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    // Si ta fonction d'inférence wrappe `prompt` dans un <start_of_turn>user ... <start_of_turn>model
    // on lui passe l'historique sérialisé comme contexte + le dernier message en clair
    let prompt = if history_blocks.is_empty() {
        String::new()
    } else {
        history_blocks.join("\n")
    };

    (system_prompt, prompt)
}





pub fn emit_openai_final_chunk(
    sse_tx: &mpsc::Sender<String>,
    id: String,
    created: u64,
    model_name: String,
    finish_reason: &'static str,
) {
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
                tool_calls: None,
            },
            finish_reason: Some(finish_reason),
        }],
    };
    if let Ok(json) = serde_json::to_string(&final_chunk) {
        let _ = send_sync(sse_tx,json);
    }
    let _ = send_sync(sse_tx,"[DONE]".to_string());
}